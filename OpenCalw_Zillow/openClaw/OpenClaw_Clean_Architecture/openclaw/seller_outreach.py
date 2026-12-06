"""Módulo omnicanal de contacto con vendedores para OpenClaw (`seller_outreach.py`).

Orquesta la comunicación saliente con vendedores y agentes inmobiliarios desde
el dominio corporativo (`jeikeisolutions.com` / `JeiKeiSolutions LLC`) a través
de 4 canales con flujo de aprobación 2FA antes de cualquier envío real:
1. Correo empresarial (SMTP / Resend / SendGrid con DKIM/SPF/DMARC y Reply-To).
2. WhatsApp Business Cloud API (plantillas aprobadas Meta + seguimiento).
3. Telegram Bot API (mensajes directos a agentes/vendedores con handle o chat_id).
4. Llamadas automatizadas de voz (Twilio Voice / Vapi / Retell AI con guion dinámico).

Reglas de seguridad:
- Modo `sandbox` por defecto (`OPENCLAW_OUTREACH_MODE=sandbox`): valida payload,
  genera vista previa y registra auditoría sin contactar vendedores reales.
- En modo `live`, exige aprobación previa vía token 2FA (`/approve_outreach <token>`)
  desde un `chat_id` autorizado en `OPENCLAW_TELEGRAM_ALLOWED_CHAT_IDS`.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import smtplib
import ssl
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from email.message import EmailMessage
from email.utils import make_msgid
from typing import Any, Awaitable, Callable

logger = logging.getLogger("OpenClaw.SellerOutreach")

CANALES_SOPORTADOS: tuple[str, ...] = ("email", "whatsapp", "telegram", "call")
E164_REGEX = re.compile(r"^\+[1-9]\d{7,14}$")
EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class SellerContact:
    nombre: str
    email: str | None = None
    telefono_e164: str | None = None  # Ej: +13135550199 (usado para WhatsApp y llamadas)
    whatsapp_e164: str | None = None  # Si difiere de telefono_e164
    telegram_target: str | None = None  # @username o chat_id numérico
    rol: str = "listing_agent"  # listing_agent | owner | wholesaler

    def whatsapp_destino(self) -> str | None:
        return self.whatsapp_e164 or self.telefono_e164


@dataclass
class PropertyOutreachBrief:
    propiedad_id: str
    direccion: str
    ciudad_estado: str
    precio_listado_usd: float
    oferta_objetivo_usd: float
    renta_hud_fmr_mensual: float
    estrategia: str = "seller_finance_or_cash"  # seller_finance_or_cash | section8_cash | subject_to
    notas_adicionales: str = ""


@dataclass
class OutreachDispatchRequest:
    canal: str  # "email" | "whatsapp" | "telegram" | "call"
    vendedor: SellerContact
    propiedad: PropertyOutreachBrief
    asunto: str
    mensaje_o_guion: str
    remitente_corporativo: str
    reply_to: str
    empresa: str
    solicitado_por_chat_id: str


@dataclass
class OutreachDispatchResult:
    outreach_id: str
    propiedad_id: str
    canal: str
    destino: str
    remitente: str
    modo: str  # "sandbox" | "live"
    estado: str  # "pending_2fa" | "simulated_sandbox" | "dispatched" | "rejected"
    contacted_external: bool
    asunto: str
    vista_previa: str
    creado_en: str = field(default_factory=_utcnow_iso)
    provider_message_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


TransportFn = Callable[[OutreachDispatchRequest], Awaitable[dict[str, Any]]]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _enviar_email_smtp_sync(req: OutreachDispatchRequest) -> str:
    """Envía un correo corporativo vía SMTP usando credenciales del entorno."""
    host = os.getenv("SMTP_HOST", "").strip()
    port = int(os.getenv("SMTP_PORT", "465").strip() or "465")
    user = os.getenv("SMTP_USER", "").strip() or os.getenv("OPENCLAW_CORP_EMAIL", "acquisitions@jeikeisolutions.com").strip()
    password = os.getenv("SMTP_PASSWORD", "")
    timeout_sec = float(os.getenv("SMTP_TIMEOUT_SEC", "20").strip() or "20")

    if not host:
        raise RuntimeError("Falta SMTP_HOST en las variables de entorno para enviar correos en modo live.")
    if not password.strip():
        raise RuntimeError("Falta SMTP_PASSWORD en las variables de entorno para enviar correos en modo live.")
    if not req.vendedor.email:
        raise ValueError("El vendedor no tiene correo electrónico de destino.")

    use_ssl = _env_bool("SMTP_USE_SSL", port == 465)
    use_tls = _env_bool("SMTP_USE_TLS", port == 587 and not use_ssl)

    domain = user.split("@", 1)[1] if "@" in user else "jeikeisolutions.com"
    msg_id = make_msgid(domain=domain)

    msg = EmailMessage()
    msg["From"] = req.remitente_corporativo
    msg["To"] = req.vendedor.email.strip()
    msg["Reply-To"] = req.reply_to
    msg["Subject"] = req.asunto
    msg["Message-ID"] = msg_id
    msg.set_content(req.mensaje_o_guion)

    context = ssl.create_default_context()
    if use_ssl:
        with smtplib.SMTP_SSL(host, port, timeout=timeout_sec, context=context) as server:
            server.login(user, password)
            server.send_message(msg)
    else:
        with smtplib.SMTP(host, port, timeout=timeout_sec) as server:
            if use_tls:
                server.starttls(context=context)
            server.login(user, password)
            server.send_message(msg)

    return msg_id


async def smtp_email_transport(req: OutreachDispatchRequest) -> dict[str, Any]:
    """Transporte asíncrono por defecto para envío de correos con SMTP."""
    msg_id = await asyncio.to_thread(_enviar_email_smtp_sync, req)
    return {"message_id": msg_id}


def _enviar_whatsapp_cloud_sync(req: OutreachDispatchRequest) -> str:
    """Envía un mensaje de texto vía Meta WhatsApp Business Cloud API."""
    phone_id = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "").strip()
    token = os.getenv("WHATSAPP_ACCESS_TOKEN", "").strip()
    if not phone_id or not token:
        raise RuntimeError(
            "Faltan WHATSAPP_PHONE_NUMBER_ID o WHATSAPP_ACCESS_TOKEN para enviar WhatsApp en modo live."
        )
    destino = req.vendedor.whatsapp_destino()
    if not destino:
        raise ValueError("El vendedor no tiene número de WhatsApp válido.")

    url = f"https://graph.facebook.com/v21.0/{phone_id}/messages"
    payload = json.dumps(
        {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": destino.lstrip("+"),
            "type": "text",
            "text": {"preview_url": False, "body": req.mensaje_o_guion},
        }
    ).encode("utf-8")
    http_req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(http_req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msgs = data.get("messages") or []
    return str(msgs[0].get("id") or "") if msgs else ""


async def whatsapp_cloud_transport(req: OutreachDispatchRequest) -> dict[str, Any]:
    """Transporte asíncrono por defecto para envío de WhatsApp Business Cloud API."""
    msg_id = await asyncio.to_thread(_enviar_whatsapp_cloud_sync, req)
    return {"message_id": msg_id}


class CorporateIdentityConfig:
    """Identidad corporativa configurable por variables de entorno."""

    def __init__(
        self,
        *,
        sender_name: str | None = None,
        sender_email: str | None = None,
        reply_to_email: str | None = None,
        company_name: str | None = None,
        company_phone_e164: str | None = None,
        whatsapp_phone_number_id: str | None = None,
    ) -> None:
        self.sender_name = sender_name or os.getenv("OPENCLAW_CORP_SENDER_NAME", "Juan Guzman | Acquisitions")
        self.sender_email = sender_email or os.getenv("OPENCLAW_CORP_EMAIL", "acquisitions@jeikeisolutions.com")
        self.reply_to_email = reply_to_email or os.getenv("OPENCLAW_CORP_REPLY_TO", self.sender_email)
        self.company_name = company_name or os.getenv("OPENCLAW_CORP_COMPANY", "JeiKeiSolutions LLC")
        self.company_phone_e164 = company_phone_e164 or os.getenv("OPENCLAW_CORP_PHONE_E164", "+13075550140")
        self.whatsapp_phone_number_id = whatsapp_phone_number_id or os.getenv("WHATSAPP_PHONE_NUMBER_ID", "")

    def validar(self) -> None:
        if not EMAIL_REGEX.match(self.sender_email):
            raise ValueError(f"Correo empresarial inválido: {self.sender_email}")
        if not EMAIL_REGEX.match(self.reply_to_email):
            raise ValueError(f"Correo Reply-To inválido: {self.reply_to_email}")


class SellerOutreachComposer:
    """Genera mensajes y guiones adaptados al canal (Email, WhatsApp, Telegram, Llamada)."""

    def __init__(self, identity: CorporateIdentityConfig) -> None:
        self._id = identity

    def construir_borrador(
        self,
        *,
        canal: str,
        vendedor: SellerContact,
        propiedad: PropertyOutreachBrief,
        etapa: int = 1,
        down_payment_estandar_usd: float | None = None,
        down_payment_propuesto_usd: float = 5000.0,
    ) -> tuple[str, str]:
        c = canal.strip().lower()
        if c not in CANALES_SOPORTADOS:
            raise ValueError(f"Canal no soportado: {canal}. Válidos: {list(CANALES_SOPORTADOS)}")

        descuento_pct = 0.0
        if propiedad.precio_listado_usd > 0:
            descuento_pct = round(
                max(0.0, (1.0 - (propiedad.oferta_objetivo_usd / propiedad.precio_listado_usd)) * 100.0),
                1,
            )

        if c == "email":
            if etapa not in (1, 2, 3, 4):
                raise ValueError(f"Etapa de correo inválida: {etapa}. Válidas: 1, 2, 3, 4.")

            firma = (
                f"Best regards,\n"
                f"{self._id.sender_name}\n"
                f"{self._id.company_name} | {self._id.sender_email}"
            )
            contacto_linea = (
                f"Please reply directly to {self._id.reply_to_email} or call {self._id.company_phone_e164}."
            )

            if etapa == 1:
                asunto = f"Question regarding {propiedad.direccion} ({propiedad.ciudad_estado})"
                cuerpo = (
                    f"Hi {vendedor.nombre},\n\n"
                    f"I came across your property at {propiedad.direccion}, {propiedad.ciudad_estado} "
                    f"and wanted to reach out on behalf of {self._id.company_name}.\n\n"
                    f"Before discussing any numbers, could you confirm if the property is still available "
                    f"and whether the seller is open to a brief conversation?\n\n"
                    f"{contacto_linea}\n\n"
                    f"{firma}"
                )
                return asunto, cuerpo

            if etapa == 2:
                asunto = f"Re: {propiedad.direccion} - Property condition & occupancy"
                cuerpo = (
                    f"Hi {vendedor.nombre},\n\n"
                    f"Thank you for your reply regarding {propiedad.direccion}, {propiedad.ciudad_estado}.\n\n"
                    f"To better understand the property before putting anything in writing, could you share:\n"
                    f"- The general physical condition of the home (roof, HVAC, plumbing, electrical)\n"
                    f"- Whether it is currently tenant-occupied (and current lease/rent) or vacant\n"
                    f"- Any timeline or reason for selling we should keep in mind\n\n"
                    f"{contacto_linea}\n\n"
                    f"{firma}"
                )
                return asunto, cuerpo

            if etapa == 3:
                asunto = f"Re: {propiedad.direccion} - Rent-ready timeline, Section 8 & payment flexibility"
                cuerpo = (
                    f"Hi {vendedor.nombre},\n\n"
                    f"Thanks for the details on {propiedad.direccion}.\n\n"
                    f"How long do you estimate it would take for the house to be habitable and rent-ready? "
                    f"If we reach an agreement, we can immediately enroll and submit the property into the "
                    f"Section 8 (Housing Choice Voucher) program right away so we save time on inspections "
                    f"and paperwork while moving toward closing.\n\n"
                    f"Also, before I prepare numbers, would the seller be open to selling on direct installment "
                    f"payments (Seller Financing / owner-financed note) instead of an all-cash bank purchase? "
                    f"If so, what is the maximum repayment term (in years) the seller would be comfortable offering?\n\n"
                    f"{contacto_linea}\n\n"
                    f"{firma}"
                )
                return asunto, cuerpo

            # etapa == 4: oferta formal con desglose numérico exacto
            precio_oferta = propiedad.oferta_objetivo_usd
            dp_calculado = min(round(precio_oferta * 0.15, 2), 20000.0) if precio_oferta > 0 else 15000.0
            dp_base = down_payment_estandar_usd if down_payment_estandar_usd is not None else dp_calculado
            dp_std = min(max(dp_base, down_payment_propuesto_usd), 20000.0)
            dp_low = min(down_payment_propuesto_usd, precio_oferta, dp_std)
            saldo_financiado = max(0.0, precio_oferta - dp_low)
            bono_extra = max(0.0, dp_std - dp_low)
            total_vendedor = dp_low + saldo_financiado + bono_extra

            asunto = (
                f"Acquisition Offer: {propiedad.direccion} ({propiedad.ciudad_estado}) - "
                f"{self._id.company_name}"
            )
            cuerpo = (
                f"Hi {vendedor.nombre},\n\n"
                f"Thank you for walking us through the condition and timeline for "
                f"{propiedad.direccion}, {propiedad.ciudad_estado} (listed at ${propiedad.precio_listado_usd:,.0f}).\n\n"
                f"Based on our underwriting (HUD FMR benchmark ~${propiedad.renta_hud_fmr_mensual:,.0f}/mo), "
                f"here is our concrete Seller Financing offer so the seller never loses:\n"
                f"- Agreed Purchase Price: ${precio_oferta:,.0f} USD ({descuento_pct}% below ask)\n"
                f"- Standard Down Payment: ${dp_std:,.0f} USD -> Lowered at Closing to: ${dp_low:,.0f} USD "
                f"(a ${bono_extra:,.0f} USD down-payment reduction)\n"
                f"- Financed Principal Balance: ${saldo_financiado:,.0f} USD (${precio_oferta:,.0f} - ${dp_low:,.0f})\n"
                f"- Post-Payoff Bonus: ${bono_extra:,.0f} USD paid in full after the ${saldo_financiado:,.0f} USD balance is completely paid off\n"
                f"- Total Received by Seller: ${total_vendedor:,.0f} USD in principal + bonus (${dp_low:,.0f} down + ${saldo_financiado:,.0f} financed + ${bono_extra:,.0f} bonus) PLUS all normal interest earned over the loan term\n"
                f"- Preferred Term: 15 to 20-year term with the flexibility to make additional principal payments and early payoff without penalty\n\n"
                f"In short, you receive the full value of the house, plus the extra bonus, plus the normal interest.\n\n"
                f"Note: How much you choose to lower the initial down payment is completely your decision "
                f"and directly determines the extra bonus you earn once the property is paid off.\n\n"
                f"{('Notes: ' + propiedad.notas_adicionales + chr(10) + chr(10)) if propiedad.notas_adicionales else ''}"
                f"{contacto_linea}\n\n"
                f"{firma}"
            )
            return asunto, cuerpo

        if c == "whatsapp":
            asunto = f"WhatsApp Outreach - {propiedad.propiedad_id}"
            cuerpo = (
                f"Hi {vendedor.nombre}, this is {self._id.sender_name} with {self._id.company_name}. "
                f"We reviewed {propiedad.direccion} (${propiedad.precio_listado_usd:,.0f}) and would love "
                f"to present a clean offer near ${propiedad.oferta_objetivo_usd:,.0f} "
                f"({propiedad.estrategia.replace('_', ' ')}). Are you available for a quick 3-min call today?"
            )
            return asunto, cuerpo

        if c == "telegram":
            asunto = f"Telegram Outreach - {propiedad.propiedad_id}"
            cuerpo = (
                f"Hola {vendedor.nombre}, soy {self._id.sender_name} ({self._id.company_name}). "
                f"Nos interesa {propiedad.direccion} ({propiedad.ciudad_estado}). "
                f"Manejamos oferta objetivo de ${propiedad.oferta_objetivo_usd:,.0f} USD "
                f"(lista: ${propiedad.precio_listado_usd:,.0f} USD). ¿Podemos revisar términos por aquí o correo "
                f"({self._id.sender_email})?"
            )
            return asunto, cuerpo

        # c == "call"
        asunto = f"Outbound Voice Call Script - {propiedad.propiedad_id}"
        guion = (
            f"[VOICE_SCRIPT | CALLER_ID={self._id.company_phone_e164}] "
            f"Hello {vendedor.nombre}, this is {self._id.sender_name} calling from {self._id.company_name}. "
            f"I am calling about your listing at {propiedad.direccion} in {propiedad.ciudad_estado}. "
            f"We are active buyers in the area and can close quickly around ${propiedad.oferta_objetivo_usd:,.0f} "
            f"or structure seller financing. Could you let me know if the seller is reviewing offers this week?"
        )
        return asunto, guion

    async def adaptar_mensaje_con_ia(
        self,
        *,
        canal: str,
        vendedor: SellerContact,
        propiedad: PropertyOutreachBrief,
        historial_conversacion: list[dict[str, str]],
        etapa_sugerida: int = 1,
        down_payment_estandar_usd: float | None = None,
        down_payment_propuesto_usd: float = 5000.0,
    ) -> tuple[str, str]:
        """Usa el modelo de IA para adaptar el mensaje al contexto real de la conversación.

        La plantilla de `construir_borrador` actúa únicamente como guía de estrategia y
        números; la IA evita repetir preguntas ya respondidas, responde dudas puntuales
        del vendedor y avanza la relación de forma natural. Si el LLM no está disponible,
        devuelve la guía base como respaldo seguro.
        """
        asunto_guia, cuerpo_guia = self.construir_borrador(
            canal=canal,
            vendedor=vendedor,
            propiedad=propiedad,
            etapa=etapa_sugerida,
            down_payment_estandar_usd=down_payment_estandar_usd,
            down_payment_propuesto_usd=down_payment_propuesto_usd,
        )

        ollama_url = os.getenv("OLLAMA_BASE_URL", "").strip().rstrip("/")
        ollama_key = os.getenv("OLLAMA_API_KEY", "").strip()
        ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5:3b").strip()
        if not ollama_url or not ollama_key:
            return asunto_guia, cuerpo_guia

        historial_txt = "\n".join(
            f"- {m.get('role', 'unknown')}: {m.get('content', '').strip()}"
            for m in historial_conversacion[-10:]
            if m.get("content", "").strip()
        )
        system_prompt = (
            "You are an acquisitions specialist at JeiKeiSolutions LLC communicating with a US property seller/agent. "
            "Use the provided stage guide ONLY as a strategic reference — DO NOT copy it robotically. "
            "Read the conversation history carefully: acknowledge what the seller already answered, "
            "do not repeat answered questions, answer any specific questions they asked, and keep a warm, respectful tone. "
            "Never invent property facts or numbers. If presenting an offer, keep exact numbers, target a "
            "15% down payment capped at $20,000 USD maximum (never exceed $20,000 USD), explain that "
            "down-payment reduction is the seller's choice and becomes a post-payoff bonus so the seller earns "
            "the full value of the house plus the extra bonus plus normal interest, "
            "and mention the 15-20 year term with extra principal / early payoff flexibility. "
            "Return ONLY valid JSON with keys \"subject\" and \"body\"."
        )
        user_prompt = (
            f"Channel: {canal}\n"
            f"Property: {propiedad.direccion}, {propiedad.ciudad_estado} (List: ${propiedad.precio_listado_usd:,.0f}, Target: ${propiedad.oferta_objetivo_usd:,.0f})\n"
            f"Seller: {vendedor.nombre} ({vendedor.rol})\n"
            f"Suggested Stage: {etapa_sugerida}\n\n"
            f"Conversation History:\n{historial_txt or '(No prior replies yet — initial outreach)'}\n\n"
            f"Reference Guide (adapt naturally to context):\nSubject: {asunto_guia}\nBody:\n{cuerpo_guia}"
        )

        def _call_ollama() -> tuple[str, str]:
            payload = json.dumps(
                {
                    "model": ollama_model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                    "format": "json",
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{ollama_url}/api/chat",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "X-API-Key": ollama_key,
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            content = raw.get("message", {}).get("content", "")
            parsed = json.loads(content)
            subj = str(parsed.get("subject") or "").strip() or asunto_guia
            body = str(parsed.get("body") or "").strip() or cuerpo_guia
            return subj, body

        try:
            return await asyncio.to_thread(_call_ollama)
        except Exception as exc:
            logger.warning("ia_contextual_fallback_a_guia: %s", exc)
            return asunto_guia, cuerpo_guia


class SellerOutreachGuard:
    """Controlador 2FA + Sandbox/Live para despachar contacto con vendedores."""

    def __init__(
        self,
        *,
        identity: CorporateIdentityConfig | None = None,
        transports: dict[str, TransportFn] | None = None,
        approval_ttl_sec: int = 300,
    ) -> None:
        self.identity = identity or CorporateIdentityConfig()
        self.identity.validar()
        self.composer = SellerOutreachComposer(self.identity)
        self._transports: dict[str, TransportFn] = (
            dict(transports)
            if transports is not None
            else {"email": smtp_email_transport, "whatsapp": whatsapp_cloud_transport}
        )
        self._pending: dict[str, tuple[OutreachDispatchRequest, str, float]] = {}
        self._audit_log: list[dict[str, Any]] = []
        self._approval_ttl_sec = approval_ttl_sec

    @property
    def mode(self) -> str:
        raw = os.getenv("OPENCLAW_OUTREACH_MODE", "sandbox").strip().lower()
        return "live" if raw == "live" else "sandbox"

    def _allowed_chat_ids(self) -> set[str]:
        raw = os.getenv("OPENCLAW_TELEGRAM_ALLOWED_CHAT_IDS", "")
        return {item.strip() for item in raw.split(",") if item.strip()}

    def _validar_chat_id(self, chat_id: str) -> None:
        allowed = self._allowed_chat_ids()
        if not allowed or str(chat_id).strip() not in allowed:
            raise PermissionError(f"chat_id '{chat_id}' no autorizado para aprobar contacto con vendedores.")

    def _resolver_destino(self, canal: str, vendedor: SellerContact) -> str:
        if canal == "email":
            if not vendedor.email or not EMAIL_REGEX.match(vendedor.email):
                raise ValueError("El vendedor no tiene un correo electrónico válido.")
            return vendedor.email.strip()
        if canal == "whatsapp":
            wa = vendedor.whatsapp_destino()
            if not wa or not E164_REGEX.match(wa):
                raise ValueError("Número WhatsApp del vendedor inválido (requiere formato E.164, ej: +13135550199).")
            return wa
        if canal == "telegram":
            if not vendedor.telegram_target or not vendedor.telegram_target.strip():
                raise ValueError("El vendedor no tiene @username o chat_id de Telegram.")
            return vendedor.telegram_target.strip()
        if canal == "call":
            if not vendedor.telefono_e164 or not E164_REGEX.match(vendedor.telefono_e164):
                raise ValueError("Teléfono para llamada inválido (requiere formato E.164, ej: +13135550199).")
            return vendedor.telefono_e164
        raise ValueError(f"Canal no soportado: {canal}")

    async def solicitar_contacto(
        self,
        *,
        canal: str,
        vendedor: SellerContact,
        propiedad: PropertyOutreachBrief,
        chat_id: str,
        etapa: int = 1,
        asunto_personalizado: str | None = None,
        mensaje_personalizado: str | None = None,
    ) -> dict[str, Any]:
        self._validar_chat_id(chat_id)
        c = canal.strip().lower()
        destino = self._resolver_destino(c, vendedor)
        asunto_auto, mensaje_auto = self.composer.construir_borrador(
            canal=c, vendedor=vendedor, propiedad=propiedad, etapa=etapa
        )
        asunto = asunto_personalizado or asunto_auto
        mensaje = mensaje_personalizado or mensaje_auto

        req = OutreachDispatchRequest(
            canal=c,
            vendedor=vendedor,
            propiedad=propiedad,
            asunto=asunto,
            mensaje_o_guion=mensaje,
            remitente_corporativo=f"{self.identity.sender_name} <{self.identity.sender_email}>",
            reply_to=self.identity.reply_to_email,
            empresa=self.identity.company_name,
            solicitado_por_chat_id=str(chat_id),
        )

        # En modo sandbox permite vista previa inmediata o 2FA; si modo == live exige 2FA obligatorio
        token = secrets.token_hex(4).upper()
        expires_at = datetime.now(timezone.utc).timestamp() + self._approval_ttl_sec
        self._pending[token] = (req, destino, expires_at)

        return {
            "status": "pending_2fa",
            "mode": self.mode,
            "canal": c,
            "destino": destino,
            "remitente_corporativo": req.remitente_corporativo,
            "asunto": asunto,
            "vista_previa": mensaje,
            "confirm_command": f"/approve_outreach {token}",
            "expires_in_sec": self._approval_ttl_sec,
        }

    async def confirmar_contacto(self, *, token: str, chat_id: str) -> OutreachDispatchResult:
        self._validar_chat_id(chat_id)
        clean_token = token.strip().upper()
        item = self._pending.pop(clean_token, None)
        if item is None:
            raise ValueError("Token de aprobación de contacto inválido o ya utilizado.")

        req, destino, expires_at = item
        if datetime.now(timezone.utc).timestamp() > expires_at:
            raise ValueError("El token de aprobación expiró. Genera una nueva solicitud.")
        if req.solicitado_por_chat_id != str(chat_id).strip():
            raise PermissionError("Solo el mismo chat_id que solicitó el contacto puede confirmarlo.")

        outreach_id = f"out-{secrets.token_hex(6)}"
        if self.mode == "sandbox":
            res = OutreachDispatchResult(
                outreach_id=outreach_id,
                propiedad_id=req.propiedad.propiedad_id,
                canal=req.canal,
                destino=destino,
                remitente=req.remitente_corporativo,
                modo="sandbox",
                estado="simulated_sandbox",
                contacted_external=False,
                asunto=req.asunto,
                vista_previa=req.mensaje_o_guion,
                provider_message_id=f"sbx_{req.canal}_{secrets.token_hex(4)}",
            )
            self._audit_log.insert(0, res.to_dict())
            return res

        transport = self._transports.get(req.canal)
        if transport is None:
            raise RuntimeError(f"No hay proveedor configurado para canal '{req.canal}' en modo live.")

        provider_resp = await transport(req)
        res = OutreachDispatchResult(
            outreach_id=outreach_id,
            propiedad_id=req.propiedad.propiedad_id,
            canal=req.canal,
            destino=destino,
            remitente=req.remitente_corporativo,
            modo="live",
            estado="dispatched",
            contacted_external=True,
            asunto=req.asunto,
            vista_previa=req.mensaje_o_guion,
            provider_message_id=str(provider_resp.get("message_id") or provider_resp.get("call_sid") or ""),
        )
        self._audit_log.insert(0, res.to_dict())
        return res

    def listar_auditoria(self, limit: int = 50) -> list[dict[str, Any]]:
        return list(self._audit_log[:limit])
