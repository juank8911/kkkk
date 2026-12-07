"""Monitor periódico de bandeja IMAP para respuestas de vendedores/agentes."""

from __future__ import annotations

import asyncio
import email
import imaplib
import logging
import re
from dataclasses import dataclass
from email.header import decode_header
from html import unescape
from typing import Any

from app.core.config import settings
from app.core.redis_client import redis_client
from app.orchestrator.nodes.telegram_alert import TelegramNotifierAdapter
from app.services.inbound_model_agent import procesar_mensaje_entrante_con_modelo
from app.services.negotiation_reporter import redactar_respuesta_contextual_ia

logger = logging.getLogger("OpenClaw.ImapMonitor")

IMAP_LAST_UID_KEY = "openclaw:imap:last_uid"
_HTML_TAG_RE = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class CorreoEntrante:
    uid: int
    fecha: str
    remitente: str
    asunto: str
    vista: str


def _decodificar_header(valor: str | None) -> str:
    if not valor:
        return ""
    partes: list[str] = []
    for texto, enc in decode_header(valor):
        if isinstance(texto, bytes):
            partes.append(texto.decode(enc or "utf-8", errors="replace"))
        else:
            partes.append(texto)
    return "".join(partes).strip()


def _extraer_cuerpo_texto(msg: email.message.Message) -> str:
    texto_plano = ""
    texto_html = ""
    if msg.is_multipart():
        for part in msg.walk():
            disp = str(part.get("Content-Disposition") or "").lower()
            if "attachment" in disp:
                continue
            ctype = part.get_content_type()
            payload = part.get_payload(decode=True)
            if not payload:
                continue
            decoded = payload.decode(part.get_content_charset() or "utf-8", errors="replace")
            if ctype == "text/plain" and not texto_plano:
                texto_plano = decoded
            elif ctype == "text/html" and not texto_html:
                texto_html = decoded
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            decoded = payload.decode(msg.get_content_charset() or "utf-8", errors="replace")
            if msg.get_content_type() == "text/html":
                texto_html = decoded
            else:
                texto_plano = decoded

    bruto = texto_plano or _HTML_TAG_RE.sub(" ", unescape(texto_html))
    return " ".join(bruto.split())[:350]


def leer_correos_desde_uid_sync(
    *,
    host: str,
    port: int,
    user: str,
    password: str,
    ultimo_uid: int | None,
) -> tuple[int, list[CorreoEntrante]]:
    """Consulta INBOX vía IMAP (solo lectura) y devuelve `(max_uid, nuevos_correos)`."""
    with imaplib.IMAP4_SSL(host, port) as imap:
        imap.login(user, password)
        imap.select("INBOX", readonly=True)
        _, data = imap.uid("search", None, "ALL")
        raw_uids = data[0].split() if data and data[0] else []
        uids = [int(u) for u in raw_uids]
        if not uids:
            return ultimo_uid or 0, []

        max_uid = max(uids)
        if ultimo_uid is None:
            # Primera ejecución: inicializa el puntero sin reenviar histórico
            return max_uid, []

        pendientes = [u for u in uids if u > ultimo_uid]
        nuevos: list[CorreoEntrante] = []
        for uid in pendientes[-10:]:
            _, fetched = imap.uid("fetch", str(uid), "(RFC822)")
            if not fetched or not isinstance(fetched[0], tuple):
                continue
            msg = email.message_from_bytes(fetched[0][1])
            nuevos.append(
                CorreoEntrante(
                    uid=uid,
                    fecha=_decodificar_header(msg.get("Date")),
                    remitente=_decodificar_header(msg.get("From")),
                    asunto=_decodificar_header(msg.get("Subject")),
                    vista=_extraer_cuerpo_texto(msg),
                )
            )
        return max_uid, nuevos


async def revisar_bandeja_y_notificar(
    *,
    redis_store: Any = redis_client,
    notifier: TelegramNotifierAdapter | None = None,
) -> int:
    """Revisa nuevos correos en Zoho IMAP y notifica a Telegram si hay novedades."""
    user = settings.SMTP_USER.strip()
    password = settings.SMTP_PASSWORD
    if not settings.IMAP_POLL_ENABLED or not user or not password.strip():
        return 0

    raw_last = await redis_store.get(IMAP_LAST_UID_KEY)
    ultimo_uid: int | None = None
    if raw_last is not None:
        try:
            ultimo_uid = int(raw_last.decode() if isinstance(raw_last, bytes) else str(raw_last))
        except ValueError:
            ultimo_uid = None

    max_uid, nuevos = await asyncio.to_thread(
        leer_correos_desde_uid_sync,
        host=settings.IMAP_HOST,
        port=settings.IMAP_PORT,
        user=user,
        password=password,
        ultimo_uid=ultimo_uid,
    )
    if max_uid > 0 and (ultimo_uid is None or max_uid > ultimo_uid):
        await redis_store.set(IMAP_LAST_UID_KEY, str(max_uid))

    if not nuevos:
        return 0

    chat_id = settings.TG_CHAT_ID.strip()
    tg = notifier or TelegramNotifierAdapter()
    enviados = 0
    for correo in nuevos:
        await procesar_mensaje_entrante_con_modelo(
            channel="email",
            sender=correo.remitente,
            subject=correo.asunto,
            message=correo.vista,
        )
        asunto_sug, cuerpo_sug = await redactar_respuesta_contextual_ia(
            remitente=correo.remitente,
            asunto=correo.asunto,
            mensaje_entrante=correo.vista,
        )
        texto = (
            "📩 NUEVO CORREO EN ACQUISITIONS\n"
            f"• De: {correo.remitente}\n"
            f"• Asunto: {correo.asunto}\n"
            f"• Fecha: {correo.fecha}\n"
            f"• Vista: {correo.vista}\n\n"
            f"🤖 Borrador sugerido por IA ({asunto_sug}):\n{cuerpo_sug[:1800]}"
        )
        if chat_id and settings.TG_TOKEN.strip():
            ok, _ = await tg.send_message(chat_id, texto)
            if ok:
                enviados += 1
        else:
            enviados += 1
    return enviados


async def consumir_imap_inbox() -> None:
    """Bucle periódico que revisa el correo corporativo cada 4 horas (por defecto)."""
    intervalo = settings.IMAP_POLL_INTERVAL_SEGUNDOS
    logger.info("imap_monitor_inicio", extra={"intervalo_segundos": intervalo})
    while True:
        try:
            notificados = await revisar_bandeja_y_notificar()
            logger.info("imap_monitor_ciclo", extra={"nuevos_notificados": notificados})
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - continúa al siguiente ciclo de 4 horas
            logger.exception("imap_monitor_error", extra={"error": str(exc)})
        await asyncio.sleep(intervalo)
