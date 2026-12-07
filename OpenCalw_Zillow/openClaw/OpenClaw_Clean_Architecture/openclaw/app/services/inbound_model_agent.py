"""Orquestador ligero basado en herramientas para que el modelo/agente decida al recibir mensajes.

El código únicamente:
1. Persiste y carga mensajes/contexto.
2. Expone herramientas concretas (WhatsApp, Email, registro de canal, borrador de oferta).
3. Invoca al modelo LLM con las instrucciones de AGENTS.md cuando llega un mensaje entrante.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx

from app.core.config import settings
from app.core.redis_client import redis_client

logger = logging.getLogger("OpenClaw.InboundModelAgent")

WA_MESSAGES_KEY = "openclaw:wa:messages"
WA_CONTACT_OVERRIDES_KEY = "openclaw:wa:contact_overrides"
PENDING_APPROVALS_KEY = "openclaw:agent:pending_approvals"
AGENT_RUNS_KEY = "openclaw:agent:runs"

_E164_RE = re.compile(r"^\+[1-9]\d{7,14}$")

_DEFAULT_AGENT_INSTRUCTIONS = (
    "Eres el agente de adquisiciones inmobiliarias de JeiKeiSolutions (OpenClaw).\n"
    "Orden obligatorio de comunicaciones:\n"
    "1. Si el contacto/propiedad tiene WhatsApp, inicia y mantén toda la comunicación por WhatsApp.\n"
    "2. Si no tiene WhatsApp, responde por correo y solicita un número de WhatsApp en el primer mensaje.\n"
    "3. Si el contacto entrega un número de WhatsApp por correo, regístralo con `register_whatsapp_contact` "
    "y continúa la conversación por WhatsApp con `send_whatsapp_message`.\n"
    "4. Las etapas (Apertura, Estado/Ocupación, Section 8 + Seller Financing, Oferta 15% máx $20k) "
    "son solo una guía: adapta el tono de forma natural a lo que respondió el vendedor.\n"
    "5. Nunca envíes ofertas económicas vinculantes sin aprobación del usuario; usa `save_pending_offer_for_approval`.\n"
)

AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "send_whatsapp_message",
            "description": "Envía un mensaje de WhatsApp al vendedor/agente y lo guarda en el historial del chat.",
            "parameters": {
                "type": "object",
                "properties": {
                    "to_e164": {"type": "string", "description": "Número destino en formato E.164 (ej: +19015550199)"},
                    "message": {"type": "string", "description": "Texto natural adaptado al contexto"},
                    "property_label": {"type": "string", "description": "Dirección o etiqueta de la propiedad"},
                },
                "required": ["to_e164", "message"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_email_reply",
            "description": "Envía una respuesta por correo electrónico cuando no existe WhatsApp disponible.",
            "parameters": {
                "type": "object",
                "properties": {
                    "to_email": {"type": "string", "description": "Correo electrónico destino"},
                    "subject": {"type": "string", "description": "Asunto del correo"},
                    "body": {"type": "string", "description": "Cuerpo del correo (solicitar WhatsApp en primer contacto)"},
                    "property_label": {"type": "string", "description": "Etiqueta de la propiedad"},
                },
                "required": ["to_email", "subject", "body"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "register_whatsapp_contact",
            "description": "Registra el número de WhatsApp entregado por correo para migrar el seguimiento a WhatsApp.",
            "parameters": {
                "type": "object",
                "properties": {
                    "property_label": {"type": "string", "description": "Propiedad o remitente"},
                    "whatsapp_e164": {"type": "string", "description": "Número de WhatsApp en formato E.164"},
                },
                "required": ["property_label", "whatsapp_e164"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_pending_offer_for_approval",
            "description": "Guarda una propuesta económica o contraoferta para aprobación expresa del usuario (sin enviarla).",
            "parameters": {
                "type": "object",
                "properties": {
                    "property_label": {"type": "string", "description": "Propiedad"},
                    "contact": {"type": "string", "description": "Teléfono o correo del contacto"},
                    "summary": {"type": "string", "description": "Resumen de la respuesta del vendedor"},
                    "proposed_terms": {"type": "string", "description": "Borrador de términos sugeridos"},
                },
                "required": ["property_label", "contact", "summary", "proposed_terms"],
            },
        },
    },
]


def cargar_instrucciones_agente() -> str:
    """Lee AGENTS.md desde la raíz del repositorio/app si existe, o usa las instrucciones base."""
    base = Path(__file__).resolve()
    candidatos = [
        base.parents[2] / "AGENTS.md",
        base.parents[5] / "AGENTS.md" if len(base.parents) > 5 else base.parents[-1] / "AGENTS.md",
    ]
    for path in candidatos:
        if path.is_file():
            try:
                return path.read_text(encoding="utf-8")[:6000]
            except OSError:
                continue
    return _DEFAULT_AGENT_INSTRUCTIONS


async def _cargar_historial_whatsapp(peer_e164: str, limit: int = 12) -> list[dict[str, Any]]:
    crudos = await redis_client.lrange(WA_MESSAGES_KEY, 0, 99)
    historial: list[dict[str, Any]] = []
    for item in crudos or []:
        texto = item.decode("utf-8") if isinstance(item, bytes) else str(item)
        try:
            reg = json.loads(texto)
        except ValueError:
            continue
        if peer_e164 and (reg.get("to") == peer_e164 or reg.get("from") == peer_e164):
            historial.append(reg)
        if len(historial) >= limit:
            break
    historial.reverse()
    return historial


async def _tool_send_whatsapp_message(args: dict[str, Any]) -> dict[str, Any]:
    destino = str(args.get("to_e164") or "").strip()
    mensaje = str(args.get("message") or "").strip()
    property_label = str(args.get("property_label") or "").strip()
    if not _E164_RE.match(destino) or not mensaje:
        return {"ok": False, "error": "Número E.164 o mensaje inválido"}

    usar_live = settings.OPENCLAW_OUTREACH_MODE == "live"
    registro: dict[str, Any] = {
        "id": f"wa-ai-{uuid4().hex[:10]}",
        "direction": "outbound",
        "to": destino,
        "from": settings.OPENCLAW_CORP_PHONE_E164,
        "property_label": property_label,
        "message": mensaje,
        "timestamp": datetime.now(UTC).isoformat(),
        "mode": "live" if usar_live else "sandbox",
        "status": "simulated_sandbox",
        "provider_message_id": None,
        "error": None,
        "generated_by": "model",
    }

    if usar_live:
        phone_id = settings.WHATSAPP_PHONE_NUMBER_ID.strip()
        token = settings.WHATSAPP_ACCESS_TOKEN.strip()
        if not phone_id or not token:
            registro["status"] = "error"
            registro["error"] = "Faltan credenciales de WhatsApp en servidor"
        else:
            url = f"https://graph.facebook.com/v21.0/{phone_id}/messages"
            body = {
                "messaging_product": "whatsapp",
                "recipient_type": "individual",
                "to": destino.lstrip("+"),
                "type": "text",
                "text": {"preview_url": False, "body": mensaje},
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
                    registro["status"] = "error"
                    registro["error"] = str((data.get("error") or {}).get("message") or data)
                else:
                    msgs = data.get("messages") or []
                    registro["status"] = "sent"
                    registro["provider_message_id"] = msgs[0].get("id") if msgs else ""
            except Exception as exc:  # noqa: BLE001
                registro["status"] = "error"
                registro["error"] = str(exc)

    await redis_client.lpush(WA_MESSAGES_KEY, json.dumps(registro))
    await redis_client.ltrim(WA_MESSAGES_KEY, 0, 99)
    return {"ok": registro["status"] != "error", "registro": registro}


async def _tool_send_email_reply(args: dict[str, Any]) -> dict[str, Any]:
    from seller_outreach import enviar_correo_smtp

    to_email = str(args.get("to_email") or "").strip()
    subject = str(args.get("subject") or "").strip()
    body = str(args.get("body") or "").strip()
    if not to_email or not subject or not body:
        return {"ok": False, "error": "Faltan to_email, subject o body"}
    if settings.OPENCLAW_OUTREACH_MODE != "live":
        return {"ok": True, "mode": "sandbox", "to_email": to_email, "subject": subject}
    ok, detail = await enviar_correo_smtp(destinatario=to_email, asunto=subject, cuerpo=body)
    return {"ok": ok, "detail": detail, "to_email": to_email}


async def _tool_register_whatsapp_contact(args: dict[str, Any]) -> dict[str, Any]:
    prop = str(args.get("property_label") or "").strip()
    wa = str(args.get("whatsapp_e164") or "").strip()
    if not wa:
        return {"ok": False, "error": "Falta whatsapp_e164"}
    await redis_client.hset(WA_CONTACT_OVERRIDES_KEY, prop or wa, wa)
    return {"ok": True, "property_label": prop, "whatsapp_e164": wa}


async def _tool_save_pending_offer_for_approval(args: dict[str, Any]) -> dict[str, Any]:
    item = {
        "id": f"apr-{uuid4().hex[:8]}",
        "property_label": str(args.get("property_label") or "").strip(),
        "contact": str(args.get("contact") or "").strip(),
        "summary": str(args.get("summary") or "").strip(),
        "proposed_terms": str(args.get("proposed_terms") or "").strip(),
        "timestamp": datetime.now(UTC).isoformat(),
        "status": "pending_user_approval",
    }
    await redis_client.lpush(PENDING_APPROVALS_KEY, json.dumps(item))
    await redis_client.ltrim(PENDING_APPROVALS_KEY, 0, 99)
    return {"ok": True, "approval_draft": item}


async def ejecutar_herramienta_modelo(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Despacha la herramienta seleccionada por el modelo."""
    dispatch = {
        "send_whatsapp_message": _tool_send_whatsapp_message,
        "send_email_reply": _tool_send_email_reply,
        "register_whatsapp_contact": _tool_register_whatsapp_contact,
        "save_pending_offer_for_approval": _tool_save_pending_offer_for_approval,
    }
    handler = dispatch.get(name)
    if handler is None:
        return {"ok": False, "error": f"Herramienta desconocida: {name}"}
    return await handler(args)


async def procesar_mensaje_entrante_con_modelo(
    *,
    channel: str,
    sender: str,
    message: str,
    subject: str = "",
    property_label: str = "",
) -> dict[str, Any]:
    """Al recibir un mensaje entrante, invoca al modelo con sus instrucciones y herramientas."""
    instrucciones = cargar_instrucciones_agente()
    historial = await _cargar_historial_whatsapp(sender) if channel == "whatsapp" else []
    contexto_usuario = {
        "evento": "inbound_message",
        "canal": channel,
        "remitente": sender,
        "asunto": subject,
        "propiedad": property_label,
        "mensaje_entrante": message,
        "historial_reciente": [
            {"dir": m.get("direction"), "msg": m.get("message"), "ts": m.get("timestamp")}
            for m in historial[-6:]
        ],
    }

    url = f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/chat"
    headers = {"Content-Type": "application/json"}
    if settings.OLLAMA_API_KEY.strip():
        headers["Authorization"] = f"Bearer {settings.OLLAMA_API_KEY.strip()}"

    payload = {
        "model": settings.OLLAMA_MODEL,
        "stream": False,
        "messages": [
            {"role": "system", "content": instrucciones},
            {
                "role": "user",
                "content": (
                    "Llegó un mensaje entrante. Decide qué herramienta(s) ejecutar según tus instrucciones:\n"
                    + json.dumps(contexto_usuario, ensure_ascii=False)
                ),
            },
        ],
        "tools": AGENT_TOOLS,
    }

    tool_results: list[dict[str, Any]] = []
    assistant_content = ""
    status_run = "completed"

    try:
        async with httpx.AsyncClient(timeout=min(float(settings.OLLAMA_TIMEOUT_SEGUNDOS), 45.0)) as client:
            resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        msg_out = data.get("message") or {}
        assistant_content = str(msg_out.get("content") or "").strip()
        for tc in msg_out.get("tool_calls") or []:
            fn = tc.get("function") or {}
            fn_name = str(fn.get("name") or "")
            raw_args = fn.get("arguments") or {}
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except ValueError:
                    raw_args = {}
            res = await ejecutar_herramienta_modelo(fn_name, raw_args if isinstance(raw_args, dict) else {})
            tool_results.append({"tool": fn_name, "result": res})
    except Exception as exc:  # noqa: BLE001
        status_run = "model_error"
        logger.warning("inbound_model_agent_error", extra={"error": str(exc), "sender": sender})

    run_record = {
        "id": f"run-{uuid4().hex[:8]}",
        "channel": channel,
        "sender": sender,
        "status": status_run,
        "tools_executed": tool_results,
        "assistant_content": assistant_content[:500],
        "timestamp": datetime.now(UTC).isoformat(),
    }
    try:
        await redis_client.lpush(AGENT_RUNS_KEY, json.dumps(run_record))
        await redis_client.ltrim(AGENT_RUNS_KEY, 0, 99)
    except Exception:  # noqa: BLE001
        pass
    return run_record
