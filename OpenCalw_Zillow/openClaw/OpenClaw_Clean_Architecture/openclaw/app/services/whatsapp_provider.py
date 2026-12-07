"""Proveedor unificado de mensajería WhatsApp (Evolution API / Meta Cloud API)."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from app.core.config import settings

logger = logging.getLogger("OpenClaw.WhatsAppProvider")


def whatsapp_configurado() -> bool:
    """Indica si el proveedor activo tiene credenciales mínimas configuradas."""
    if settings.WHATSAPP_PROVIDER == "evolution" or settings.EVOLUTION_API_URL.strip():
        return bool(settings.EVOLUTION_API_URL.strip() and settings.EVOLUTION_API_KEY.strip())
    return bool(settings.WHATSAPP_PHONE_NUMBER_ID.strip() and settings.WHATSAPP_ACCESS_TOKEN.strip())


async def enviar_whatsapp_texto(*, to_e164: str, message: str) -> dict[str, Any]:
    """Envía un mensaje de texto por Evolution API (prioritario) o Meta Cloud API."""
    destino_num = to_e164.strip().lstrip("+")
    cuerpo = message.strip()

    if settings.WHATSAPP_PROVIDER == "evolution" or settings.EVOLUTION_API_URL.strip():
        base = settings.EVOLUTION_API_URL.strip().rstrip("/")
        apikey = settings.EVOLUTION_API_KEY.strip()
        instancia = settings.EVOLUTION_INSTANCE.strip() or "jeikei_wa"
        if not base or not apikey:
            return {"status": "error", "provider_message_id": None, "error": "Falta EVOLUTION_API_URL o EVOLUTION_API_KEY"}
        url = f"{base}/message/sendText/{instancia}"
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(
                    url,
                    headers={"apikey": apikey, "Content-Type": "application/json"},
                    json={"number": destino_num, "text": cuerpo},
                )
            data = resp.json() if resp.content else {}
            if resp.status_code >= 400:
                err = str(data.get("message") or data.get("error") or data)
                return {"status": "error", "provider_message_id": None, "error": err}
            msg_id = str(((data.get("key") or {}).get("id")) or data.get("id") or "")
            return {"status": "sent", "provider_message_id": msg_id, "error": None}
        except Exception as exc:  # noqa: BLE001
            return {"status": "error", "provider_message_id": None, "error": str(exc)}

    # Respaldo Meta Cloud API si WHATSAPP_PROVIDER == "meta" y no hay EVOLUTION_API_URL
    phone_id = settings.WHATSAPP_PHONE_NUMBER_ID.strip()
    token = settings.WHATSAPP_ACCESS_TOKEN.strip()
    if not phone_id or not token:
        return {"status": "error", "provider_message_id": None, "error": "Faltan credenciales de Meta WhatsApp"}
    url = f"https://graph.facebook.com/v21.0/{phone_id}/messages"
    body = {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": destino_num,
        "type": "text",
        "text": {"preview_url": False, "body": cuerpo},
    }
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                url,
                headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                json=body,
            )
        data = resp.json()
        if resp.status_code >= 400:
            err = str((data.get("error") or {}).get("message") or data)
            return {"status": "error", "provider_message_id": None, "error": err}
        msgs = data.get("messages") or []
        msg_id = str(msgs[0].get("id") or "") if msgs else ""
        return {"status": "sent", "provider_message_id": msg_id, "error": None}
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "provider_message_id": None, "error": str(exc)}


async def obtener_estado_y_qr_evolution() -> dict[str, Any]:
    """Consulta el estado de conexión de la instancia en Evolution API y QR si está desconectada."""
    base = settings.EVOLUTION_API_URL.strip().rstrip("/")
    apikey = settings.EVOLUTION_API_KEY.strip()
    instancia = settings.EVOLUTION_INSTANCE.strip() or "jeikei_wa"
    if not base or not apikey:
        return {"configured": False, "state": "unconfigured"}
    headers = {"apikey": apikey}
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            st_resp = await client.get(f"{base}/instance/connectionState/{instancia}", headers=headers)
            st_data = st_resp.json() if st_resp.content else {}
            state = str(((st_data.get("instance") or {}).get("state")) or st_data.get("state") or "unknown")
            qr_base64 = ""
            pairing_code = ""
            if state != "open":
                qr_resp = await client.get(f"{base}/instance/connect/{instancia}", headers=headers)
                qr_data = qr_resp.json() if qr_resp.content else {}
                qr_base64 = str(qr_data.get("base64") or "")
                pairing_code = str(qr_data.get("pairingCode") or "")
            return {
                "configured": True,
                "instance": instancia,
                "state": state,
                "qr_base64": qr_base64,
                "pairing_code": pairing_code,
            }
    except Exception as exc:  # noqa: BLE001
        return {"configured": True, "instance": instancia, "state": "error", "error": str(exc)}
