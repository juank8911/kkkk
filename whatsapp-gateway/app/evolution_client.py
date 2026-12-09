"""Cliente HTTP para Evolution API."""

from __future__ import annotations

from typing import Any

import httpx

from app.config import settings


def _headers() -> dict[str, str]:
    return {
        "apikey": settings.EVOLUTION_API_KEY.strip(),
        "Content-Type": "application/json",
    }


def _base_and_instance() -> tuple[str, str]:
    return (
        settings.EVOLUTION_API_URL.strip().rstrip("/"),
        settings.EVOLUTION_INSTANCE.strip() or "jeikei_wa",
    )


async def check_whatsapp_numbers(numbers_e164: list[str]) -> dict[str, bool]:
    """Verifica en Evolution API cuáles números existen en WhatsApp."""
    base, inst = _base_and_instance()
    cleaned = [n.strip().lstrip("+") for n in numbers_e164 if n.strip()]
    if not base or not settings.EVOLUTION_API_KEY.strip() or not cleaned:
        return {}
    url = f"{base}/chat/whatsappNumbers/{inst}"
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(url, headers=_headers(), json={"numbers": cleaned})
        if resp.status_code >= 400:
            return {}
        data = resp.json() if resp.content else []
        out: dict[str, bool] = {}
        if isinstance(data, list):
            for row in data:
                if not isinstance(row, dict):
                    continue
                num = str(row.get("number") or "").strip().lstrip("+")
                if num:
                    out[f"+{num}"] = bool(row.get("exists"))
        return out
    except Exception:
        return {}


async def send_text(*, to_e164: str, message: str) -> dict[str, Any]:
    """Envía un mensaje de texto por Evolution API."""
    base, inst = _base_and_instance()
    if not base or not settings.EVOLUTION_API_KEY.strip():
        return {"status": "error", "provider_message_id": None, "error": "Falta EVOLUTION_API_URL o EVOLUTION_API_KEY"}
    url = f"{base}/message/sendText/{inst}"
    destino = to_e164.strip().lstrip("+")
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                url,
                headers=_headers(),
                json={"number": destino, "text": message.strip()},
            )
        data = resp.json() if resp.content else {}
        if resp.status_code >= 400:
            err = str(data.get("message") or data.get("error") or data)
            return {"status": "error", "provider_message_id": None, "error": err}
        msg_id = str(((data.get("key") or {}).get("id")) or data.get("id") or "")
        return {"status": "sent", "provider_message_id": msg_id, "error": None}
    except Exception as exc:
        return {"status": "error", "provider_message_id": None, "error": str(exc)}


async def send_poll(
    *,
    to_e164: str,
    title: str,
    options: list[str],
    selectable_count: int = 1,
) -> dict[str, Any]:
    """Envía una encuesta interactiva (opciones tocables) en WhatsApp vía Evolution API."""
    base, inst = _base_and_instance()
    if not base or not settings.EVOLUTION_API_KEY.strip():
        return {"status": "error", "provider_message_id": None, "error": "Falta EVOLUTION_API_URL o EVOLUTION_API_KEY"}
    url = f"{base}/message/sendPoll/{inst}"
    destino = to_e164.strip().lstrip("+")
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                url,
                headers=_headers(),
                json={
                    "number": destino,
                    "name": title.strip(),
                    "selectableCount": selectable_count,
                    "values": options,
                },
            )
        data = resp.json() if resp.content else {}
        if resp.status_code >= 400:
            err = str(data.get("message") or data.get("error") or data)
            return {"status": "error", "provider_message_id": None, "error": err}
        msg_id = str(((data.get("key") or {}).get("id")) or data.get("id") or "")
        return {"status": "sent", "provider_message_id": msg_id, "error": None}
    except Exception as exc:
        return {"status": "error", "provider_message_id": None, "error": str(exc)}


async def get_connection_state_and_qr() -> dict[str, Any]:
    """Consulta estado y código QR de la instancia en Evolution API."""
    base, inst = _base_and_instance()
    if not base or not settings.EVOLUTION_API_KEY.strip():
        return {"configured": False, "instance": inst, "state": "unconfigured", "qr_base64": ""}
    state = "unknown"
    qr_base64 = ""
    pairing_code = ""
    async with httpx.AsyncClient(timeout=15.0) as client:
        try:
            r_state = await client.get(f"{base}/instance/connectionState/{inst}", headers=_headers())
            if r_state.status_code < 400:
                state = str((r_state.json().get("instance") or {}).get("state") or "unknown")
        except Exception:
            pass
        if state != "open":
            try:
                r_qr = await client.get(f"{base}/instance/connect/{inst}", headers=_headers())
                if r_qr.status_code < 400:
                    qr_data = r_qr.json() or {}
                    qr_base64 = str(qr_data.get("base64") or "")
                    pairing_code = str(qr_data.get("pairingCode") or "")
            except Exception:
                pass
    return {
        "configured": True,
        "instance": inst,
        "state": state,
        "qr_base64": qr_base64,
        "pairing_code": pairing_code,
    }
