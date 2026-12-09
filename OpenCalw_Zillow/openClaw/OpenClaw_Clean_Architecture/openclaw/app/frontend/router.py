"""Router FastAPI ligero para servir el panel mínimo de jobs y telemetría (S5-04)."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import httpx
from fastapi import APIRouter, HTTPException, Query, Request, WebSocket, WebSocketDisconnect, status
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from sqlalchemy import text

from app.api.routes import ingestion
from app.core.config import settings
from app.core.redis_client import redis_client
from app.db.base import obtener_sessionmaker
from app.frontend.markets import MercadoAtractivo, listar_mercados_ordenados
from app.frontend.sweep_properties import (
    PropiedadesBarridoResponse,
    obtener_propiedades_por_barrido,
)
from app.models.contracts import BarridoRequest, JobResponse
from app.services.inbound_model_agent import procesar_mensaje_entrante_con_modelo
from app.services.market_data import fuentes_directas_mercado
from app.services.negotiation_reporter import construir_correo_etapa_vendedor
from app.services.whatsapp_provider import (
    enviar_whatsapp_texto,
    obtener_estado_y_qr_evolution,
    whatsapp_configurado,
)

logger = logging.getLogger("OpenClaw.Panel")

PANEL_HTML_PATH = Path(__file__).resolve().parent / "panel.html"
PANEL_STATIC_DIR = (Path(__file__).resolve().parent / "static").resolve()

router = APIRouter(tags=["panel"])


@router.get("/panel", response_class=HTMLResponse, summary="Panel mínimo de jobs y telemetría")
async def servir_panel_jobs(request: Request) -> HTMLResponse:
    """Devuelve el panel HTML modular para listar jobs, ver detalle y leer telemetría WS."""
    html = PANEL_HTML_PATH.read_text(encoding="utf-8")
    prefix = (request.headers.get("x-forwarded-prefix") or "").rstrip("/")
    if prefix:
        html = html.replace('"/panel/static/', f'"{prefix}/panel/static/')
    return HTMLResponse(content=html, status_code=200)


@router.get("/panel/static/{file_path:path}", summary="Archivos estáticos del panel (CSS/JS)")
async def servir_static_panel(file_path: str) -> FileResponse:
    """Sirve assets CSS/JS encapsulados del panel con validación anti-traversal."""
    target = (PANEL_STATIC_DIR / file_path).resolve()
    if not target.is_relative_to(PANEL_STATIC_DIR) or not target.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Archivo estático no encontrado")
    media_types = {
        ".js": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".svg": "image/svg+xml",
    }
    media_type = media_types.get(target.suffix.lower())
    return FileResponse(path=target, media_type=media_type, headers={"Cache-Control": "no-cache"})


@router.get(
    "/panel/api/mercados",
    response_model=list[MercadoAtractivo],
    summary="Lista los 30 mercados objetivo ordenados por porcentaje de atractivo",
)
async def listar_mercados_panel() -> list[MercadoAtractivo]:
    """Devuelve el ranking de mercados calculado por rendimiento, precio, renta y factores."""
    return listar_mercados_ordenados()


@router.get(
    "/panel/api/datos-mercado",
    summary="Fuentes directas y auditables de datos de mercado",
)
async def telemetria_datos_mercado_panel() -> dict[str, object]:
    """Expone solo catálogo/metadatos de fuentes, nunca credenciales ni secretos."""
    return {"fuentes": fuentes_directas_mercado(), "decisiones_automaticas": False}


@router.get(
    "/panel/api/barridos",
    response_model=list[JobResponse],
    summary="Lista los jobs recientes para el panel",
)
async def listar_barridos_panel(
    limit: int = Query(default=50, ge=1, le=100),
) -> list[JobResponse]:
    """Carga jobs automáticos y manuales desde Redis sin exponer secretos."""
    jobs: list[JobResponse] = []
    async for clave in redis_client.scan_iter(match="openclaw:job:*", count=100):
        crudo = await redis_client.get(clave)
        if crudo is None:
            continue
        if isinstance(crudo, bytes):
            crudo = crudo.decode("utf-8")
        try:
            jobs.append(JobResponse.model_validate_json(crudo))
        except ValueError:
            continue
    jobs.sort(key=lambda job: job.created_at, reverse=True)
    return jobs[:limit]


@router.post(
    "/panel/api/barridos",
    response_model=JobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Crea un barrido desde el panel sin exponer la API key",
)
async def crear_barrido_desde_panel(payload: BarridoRequest) -> JobResponse:
    """Encola un barrido usando internamente la misma lógica protegida de la API."""
    return await ingestion.crear_barrido(payload)


@router.get(
    "/panel/api/barridos/{job_id}",
    response_model=JobResponse,
    summary="Consulta un job desde el panel sin exponer la API key",
)
async def consultar_barrido_desde_panel(job_id: UUID) -> JobResponse:
    """Consulta el estado del job sin enviar la clave táctica al navegador."""
    return await ingestion.consultar_barrido(job_id)


@router.get(
    "/panel/api/barridos/{job_id}/propiedades",
    response_model=PropiedadesBarridoResponse,
    summary="Lista las propiedades de un barrido clasificadas por estado de análisis",
)
async def listar_propiedades_barrido_panel(job_id: UUID) -> PropiedadesBarridoResponse:
    """Devuelve las propiedades persistidas del barrido: enviadas a aprobación, rechazadas y pendientes."""
    try:
        return await obtener_propiedades_por_barrido(job_id)
    except Exception as exc:  # noqa: BLE001 - fallo de BD reportado como 503 controlado
        logger.warning(
            "panel_propiedades_barrido_error",
            extra={"job_id": str(job_id), "error": str(exc)},
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No se pudieron consultar las propiedades del barrido en PostgreSQL",
        ) from exc


WA_MESSAGES_KEY = "openclaw:wa:messages"
_BG_TASKS: set[asyncio.Task[object]] = set()
_E164_RE = re.compile(r"^\+[1-9]\d{7,14}$")


class WhatsAppEnviarRequest(BaseModel):
    to: str = Field(..., min_length=8, max_length=24)
    message: str = Field(..., min_length=1, max_length=4096)
    property_label: str = Field(default="", max_length=200)
    force_live: bool = False


class WhatsAppBorradorRequest(BaseModel):
    etapa: int = Field(default=1, ge=1, le=4)
    ubicacion: str = Field(default="2055 Burnham Ave, Memphis, TN 38127", max_length=240)
    contacto_vendedor: str = Field(default="", max_length=120)
    precio_usd: float = Field(default=65000.0, ge=0.0)


def _normalizar_telefono_us_e164(raw: str | None) -> str:
    digitos = re.sub(r"\D", "", raw or "")
    if len(digitos) == 10:
        return f"+1{digitos}"
    if len(digitos) == 11 and digitos.startswith("1"):
        return f"+{digitos}"
    return f"+{digitos}" if digitos else ""


@router.get("/panel/api/whatsapp/estado", summary="Estado e historial de WhatsApp Business")
async def whatsapp_estado_panel() -> dict[str, object]:
    """Devuelve estado seguro de WhatsApp Cloud API, contactos con teléfono e historial."""
    crudos = await redis_client.lrange(WA_MESSAGES_KEY, 0, 99)
    mensajes: list[dict[str, object]] = []
    enviados_por_prop: dict[str, str] = {}
    enviados_por_tel: dict[str, str] = {}
    conteo_por_tel: dict[str, int] = {}

    for item in crudos:
        texto = item.decode("utf-8") if isinstance(item, bytes) else str(item)
        try:
            msg = json.loads(texto)
        except ValueError:
            continue
        mensajes.append(msg)
        if msg.get("direction") == "inbound":
            tel_key = str(msg.get("from") or "").strip()
        else:
            tel_key = str(msg.get("to") or msg.get("from") or "").strip()
        if tel_key:
            conteo_por_tel[tel_key] = conteo_por_tel.get(tel_key, 0) + 1
        if msg.get("direction") == "outbound":
            st = str(msg.get("status") or "")
            lbl = str(msg.get("property_label") or "").strip()
            if lbl and lbl not in enviados_por_prop:
                enviados_por_prop[lbl] = st
            if tel_key and tel_key not in enviados_por_tel:
                enviados_por_tel[tel_key] = st

    contactos: list[dict[str, object]] = []
    try:
        async with obtener_sessionmaker()() as session:
            res = await session.execute(
                text(
                    """
                    SELECT
                        p.id::text,
                        p.ubicacion,
                        p.precio_usd::float,
                        p.datos_mercado->'seller_contact'->>'telefono' AS telefono,
                        p.datos_mercado->'seller_contact'->>'nombre_agente' AS agente
                    FROM propiedades p
                    JOIN decisiones d ON d.propiedad_id = p.id
                    WHERE d.veredicto = 'comprar'
                      AND p.datos_mercado->'seller_contact'->>'telefono' IS NOT NULL
                    ORDER BY d.created_at DESC, p.id ASC
                    """
                )
            )
            vistos_tel: set[str] = set()
            for pid, ubicacion, precio, tel_raw, agente in res.fetchall():
                tel_e164 = _normalizar_telefono_us_e164(tel_raw)
                vistos_tel.add(tel_e164)
                st_prop = enviados_por_prop.get(ubicacion) or enviados_por_tel.get(tel_e164)
                contactos.append(
                    {
                        "propiedad_id": pid,
                        "ubicacion": ubicacion,
                        "precio_usd": precio,
                        "telefono_raw": tel_raw,
                        "telefono_e164": tel_e164,
                        "agente": agente or "",
                        "enviado": st_prop == "sent",
                        "ultimo_estado": st_prop or "sin_enviar",
                        "total_mensajes": conteo_por_tel.get(tel_e164, 0),
                    }
                )
            for tel_extra, cnt in conteo_por_tel.items():
                if tel_extra and tel_extra not in vistos_tel:
                    st_extra = enviados_por_tel.get(tel_extra)
                    contactos.insert(
                        0,
                        {
                            "propiedad_id": "",
                            "ubicacion": "Chat directo / Prueba",
                            "precio_usd": 65000.0,
                            "telefono_raw": tel_extra,
                            "telefono_e164": tel_extra,
                            "agente": tel_extra,
                            "enviado": st_extra == "sent",
                            "ultimo_estado": st_extra or "received",
                            "total_mensajes": cnt,
                        },
                    )
    except Exception as exc:  # noqa: BLE001
        logger.warning("panel_wa_contactos_error", extra={"error": str(exc)})

    return {
        "configured": whatsapp_configurado(),
        "provider": "evolution" if (settings.WHATSAPP_PROVIDER == "evolution" or settings.EVOLUTION_API_URL.strip()) else "meta",
        "phone_number": settings.OPENCLAW_CORP_PHONE_E164,
        "evolution_instance": settings.EVOLUTION_INSTANCE,
        "phone_number_id": settings.WHATSAPP_PHONE_NUMBER_ID,
        "waba_id": settings.WHATSAPP_BUSINESS_ACCOUNT_ID,
        "mode": settings.OPENCLAW_OUTREACH_MODE,
        "contactos": contactos,
        "mensajes": mensajes,
    }


@router.get("/panel/api/whatsapp/evolution/qr", summary="Estado y código QR de Evolution API")
async def whatsapp_evolution_qr() -> dict[str, object]:
    """Devuelve el estado de conexión de la instancia Evolution y el QR si requiere escaneo."""
    return await obtener_estado_y_qr_evolution()


@router.post("/panel/api/whatsapp/borrador", summary="Genera borrador guía por etapa para WhatsApp")
async def whatsapp_borrador_panel(payload: WhatsAppBorradorRequest) -> dict[str, str]:
    """Genera el mensaje guía en inglés según etapa (1..4) y regla 15% máx $20,000."""
    asunto, cuerpo = construir_correo_etapa_vendedor(
        etapa=payload.etapa,
        ubicacion=payload.ubicacion.strip() or "the property",
        contacto_vendedor=payload.contacto_vendedor.strip() or None,
        precio_publicado_usd=payload.precio_usd,
        precio_oferta_usd=payload.precio_usd,
    )
    return {"asunto": asunto, "mensaje": cuerpo}


@router.post("/panel/api/whatsapp/enviar", summary="Envía o simula un mensaje por WhatsApp Cloud API")
async def whatsapp_enviar_panel(payload: WhatsAppEnviarRequest) -> dict[str, object]:
    """Despacha un mensaje de texto por WhatsApp Cloud API (o simula si está en modo sandbox)."""
    destino = payload.to.strip()
    if not _E164_RE.match(destino):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="El número destino debe estar en formato E.164 (ej: +19015550199).",
        )

    usar_live = payload.force_live or settings.OPENCLAW_OUTREACH_MODE == "live"

    registro: dict[str, object] = {
        "id": f"wa-{uuid4().hex[:10]}",
        "direction": "outbound",
        "to": destino,
        "from": settings.OPENCLAW_CORP_PHONE_E164,
        "property_label": payload.property_label.strip(),
        "message": payload.message.strip(),
        "timestamp": datetime.now(UTC).isoformat(),
        "mode": "live" if usar_live else "sandbox",
        "status": "simulated_sandbox",
        "provider_message_id": None,
        "error": None,
    }

    if usar_live:
        if not whatsapp_configurado():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Falta configurar Evolution API o WhatsApp Cloud API en el servidor.",
            )
        res_envio = await enviar_whatsapp_texto(
            to_e164=destino,
            message=payload.message.strip(),
            property_label=payload.property_label.strip(),
        )
        registro["status"] = res_envio["status"]
        registro["provider_message_id"] = res_envio["provider_message_id"]
        registro["error"] = res_envio["error"]

    await redis_client.lpush(WA_MESSAGES_KEY, json.dumps(registro))
    await redis_client.ltrim(WA_MESSAGES_KEY, 0, 99)
    return registro


@router.get("/panel/api/whatsapp/webhook", summary="Verificación de webhook de Meta WhatsApp")
async def whatsapp_webhook_verify(request: Request) -> PlainTextResponse:
    """Responde al challenge de suscripción de webhooks de Meta."""
    params = request.query_params
    mode = params.get("hub.mode")
    token = params.get("hub.verify_token")
    challenge = params.get("hub.challenge") or ""
    expected = settings.TG_WEBHOOK_SECRET.strip() or "openclaw-wa-verify"
    if mode == "subscribe" and token == expected:
        return PlainTextResponse(content=challenge, status_code=200)
    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Token de verificación inválido")


@router.post("/panel/api/whatsapp/webhook", summary="Recepción de mensajes entrantes de WhatsApp (Gateway / Evolution / Meta)")
async def whatsapp_webhook_inbound(request: Request) -> dict[str, str]:
    """Registra mensajes entrantes en Redis y despierta al modelo/agente para responder."""
    payload = await request.json()

    # 0. Formato normalizado de JeiKei WhatsApp Gateway (multi-servicio)
    if str(payload.get("source") or "") == "whatsapp_gateway":
        sender_e164 = str(payload.get("from_e164") or "").strip()
        texto = str(payload.get("message") or "").strip()
        if sender_e164 and texto:
            msg_id = str(payload.get("message_id") or f"gw-in-{uuid4().hex[:8]}")
            es_nuevo = True
            try:
                es_nuevo = bool(await redis_client.set(f"openclaw:wa:seen:{msg_id}", "1", ex=300, nx=True))
            except Exception:  # noqa: BLE001
                pass
            if es_nuevo:
                meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
                prop_label = str(meta.get("property_label") or "").strip()
                registro = {
                    "id": msg_id,
                    "direction": "inbound",
                    "to": settings.OPENCLAW_CORP_PHONE_E164,
                    "from": sender_e164,
                    "property_label": prop_label,
                    "message": texto,
                    "timestamp": str(payload.get("timestamp") or datetime.now(UTC).isoformat()),
                    "mode": "live",
                    "status": "received",
                    "provider_message_id": msg_id,
                    "error": None,
                }
                await redis_client.lpush(WA_MESSAGES_KEY, json.dumps(registro))
                await redis_client.ltrim(WA_MESSAGES_KEY, 0, 99)
                task = asyncio.create_task(
                    procesar_mensaje_entrante_con_modelo(
                        channel="whatsapp",
                        sender=sender_e164,
                        message=texto,
                        property_label=prop_label,
                    )
                )
                _BG_TASKS.add(task)
                task.add_done_callback(_BG_TASKS.discard)
        return {"status": "ok"}

    # 1. Formato Evolution API (solo messages.upsert + aprendizaje de mapeo @lid)
    evento = str(payload.get("event") or "").lower()
    data_ev = payload.get("data")
    items = data_ev if isinstance(data_ev, list) else ([data_ev] if isinstance(data_ev, dict) else [])
    for item in items:
        if not isinstance(item, dict):
            continue
        key_map = item.get("key") if isinstance(item.get("key"), dict) else item
        rjid = str(key_map.get("remoteJid") or "")
        ralt = str(key_map.get("remoteJidAlt") or key_map.get("senderPn") or "")
        if rjid.endswith("@lid") and "@" in ralt:
            alt_num = ralt.split("@", 1)[0].strip()
            if alt_num.isdigit() and len(alt_num) >= 8:
                await redis_client.hset("openclaw:wa:lid_map", rjid, f"+{alt_num}")

    if evento in ("messages.upsert", "messages_upsert"):
        for item in items:
            if not isinstance(item, dict):
                continue
            key = item.get("key") or {}
            if key.get("fromMe"):
                continue
            raw_jid = str(key.get("remoteJid") or "")
            alt_jid = str(key.get("remoteJidAlt") or key.get("senderPn") or "")
            if "@g.us" in raw_jid or "status@broadcast" in raw_jid:
                continue

            sender_e164 = ""
            if "@" in alt_jid and alt_jid.split("@", 1)[0].strip().isdigit():
                sender_e164 = f"+{alt_jid.split('@', 1)[0].strip()}"
            elif raw_jid.endswith("@lid"):
                mapped = await redis_client.hget("openclaw:wa:lid_map", raw_jid)
                if mapped:
                    sender_e164 = mapped.decode("utf-8") if isinstance(mapped, bytes) else str(mapped)
            if not sender_e164 and "@" in raw_jid:
                numero = raw_jid.split("@", 1)[0].strip()
                if numero.isdigit() and len(numero) >= 8:
                    sender_e164 = f"+{numero}"
            if not sender_e164:
                continue
            msg_obj = item.get("message") or {}
            texto = (
                msg_obj.get("conversation")
                or (msg_obj.get("extendedTextMessage") or {}).get("text")
                or (msg_obj.get("imageMessage") or {}).get("caption")
                or (msg_obj.get("videoMessage") or {}).get("caption")
                or ""
            ).strip()
            if not texto:
                continue
            msg_id = str(key.get("id") or f"evo-in-{uuid4().hex[:8]}")
            try:
                es_nuevo = await redis_client.set(f"openclaw:wa:seen:{msg_id}", "1", ex=300, nx=True)
                if not es_nuevo:
                    continue
            except Exception:  # noqa: BLE001
                pass
            registro = {
                "id": msg_id,
                "direction": "inbound",
                "to": settings.OPENCLAW_CORP_PHONE_E164,
                "from": sender_e164,
                "property_label": "",
                "message": texto,
                "timestamp": datetime.now(UTC).isoformat(),
                "mode": "live",
                "status": "received",
                "provider_message_id": msg_id,
                "error": None,
            }
            await redis_client.lpush(WA_MESSAGES_KEY, json.dumps(registro))
            await redis_client.ltrim(WA_MESSAGES_KEY, 0, 99)
            logger.info("wa_inbound_saved", extra={"sender": sender_e164, "msg_id": msg_id})
            task = asyncio.create_task(
                procesar_mensaje_entrante_con_modelo(
                    channel="whatsapp",
                    sender=str(registro["from"]),
                    message=str(registro["message"]),
                    property_label=str(registro["property_label"]),
                )
            )
            _BG_TASKS.add(task)
            task.add_done_callback(_BG_TASKS.discard)
        return {"status": "ok"}

    # 2. Formato Meta Cloud API (respaldo)
    for entry in payload.get("entry") or []:
        for change in entry.get("changes") or []:
            val = change.get("value") or {}
            for st in val.get("statuses") or []:
                st_rec = {
                    "id": str(st.get("id") or ""),
                    "status": str(st.get("status") or ""),
                    "recipient_id": str(st.get("recipient_id") or ""),
                    "errors": st.get("errors") or [],
                    "timestamp": datetime.now(UTC).isoformat(),
                }
                await redis_client.lpush("openclaw:wa:statuses", json.dumps(st_rec))
                await redis_client.ltrim("openclaw:wa:statuses", 0, 99)
                if st_rec["status"] == "failed" or st_rec["errors"]:
                    logger.warning("wa_delivery_failed", extra=st_rec)
            for msg in val.get("messages") or []:
                texto = ((msg.get("text") or {}).get("body") or "").strip()
                registro = {
                    "id": str(msg.get("id") or f"wa-in-{uuid4().hex[:8]}"),
                    "direction": "inbound",
                    "to": settings.OPENCLAW_CORP_PHONE_E164,
                    "from": f"+{str(msg.get('from') or '').lstrip('+')}",
                    "property_label": "",
                    "message": texto or f"[{msg.get('type', 'media')}]",
                    "timestamp": datetime.now(UTC).isoformat(),
                    "mode": "live",
                    "status": "received",
                    "provider_message_id": str(msg.get("id") or ""),
                    "error": None,
                }
                await redis_client.lpush(WA_MESSAGES_KEY, json.dumps(registro))
                await redis_client.ltrim(WA_MESSAGES_KEY, 0, 99)
                asyncio.create_task(
                    procesar_mensaje_entrante_con_modelo(
                        channel="whatsapp",
                        sender=str(registro["from"]),
                        message=str(registro["message"]),
                        property_label=str(registro["property_label"]),
                    )
                )
    return {"status": "ok"}


@router.post("/panel/api/telnyx/sms-webhook", summary="Recepción de SMS entrantes de Telnyx")
async def telnyx_sms_webhook(request: Request) -> dict[str, str]:
    """Guarda los SMS entrantes de Telnyx en Redis (útil para códigos OTP)."""
    payload = await request.json()
    data = payload.get("data") or {}
    ev_type = str(data.get("event_type") or "")
    p = data.get("payload") or {}
    if ev_type == "message.received" or p.get("direction") == "inbound":
        rec = {
            "id": str(p.get("id") or f"sms-{uuid4().hex[:8]}"),
            "from": str((p.get("from") or {}).get("phone_number") or ""),
            "to": str(((p.get("to") or [{}])[0]).get("phone_number") or ""),
            "text": str(p.get("text") or ""),
            "received_at": str(p.get("received_at") or datetime.now(UTC).isoformat()),
        }
        await redis_client.lpush("openclaw:telnyx:sms", json.dumps(rec))
        await redis_client.ltrim("openclaw:telnyx:sms", 0, 49)
    return {"status": "ok"}


@router.get("/panel/api/telnyx/sms", summary="Lista últimos SMS recibidos en Telnyx")
async def listar_telnyx_sms() -> dict[str, object]:
    """Devuelve los últimos SMS entrantes recibidos por Telnyx."""
    crudos = await redis_client.lrange("openclaw:telnyx:sms", 0, 19)
    mensajes: list[dict[str, object]] = []
    for item in crudos or []:
        txt = item.decode("utf-8") if isinstance(item, bytes) else str(item)
        try:
            mensajes.append(json.loads(txt))
        except ValueError:
            continue
    return {"mensajes": mensajes}


@router.websocket("/v1/openclaw/ws/scraping-feed")
async def websocket_scraping_feed(websocket: WebSocket) -> None:
    """Stream ligero de telemetría en vivo para el botón 'Conectar WS' del panel."""
    await websocket.accept()
    try:
        await websocket.send_text("Telemetría OpenClaw conectada.")
        while True:
            await asyncio.sleep(15)
            await websocket.send_text("heartbeat: api_ok")
    except WebSocketDisconnect:
        return
