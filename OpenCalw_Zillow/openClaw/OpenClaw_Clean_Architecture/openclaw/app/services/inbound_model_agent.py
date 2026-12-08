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
from app.services.whatsapp_provider import enviar_whatsapp_texto, whatsapp_configurado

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
    """Lee AGENTS.md y la skill embebida dentro de openclaw/app si existen."""
    base = Path(__file__).resolve()
    raices = [base.parents[2]]
    if len(base.parents) > 5:
        raices.append(base.parents[5])

    partes: list[str] = []
    for root in raices:
        agents_path = root / "AGENTS.md"
        if agents_path.is_file():
            try:
                partes.append(agents_path.read_text(encoding="utf-8")[:3000])
                break
            except OSError:
                pass

    for root in raices:
        playbook_path = root / ".agents" / "skills" / "section8-real-estate-negotiator" / "references" / "negotiation-playbook.md"
        if playbook_path.is_file():
            try:
                partes.append(playbook_path.read_text(encoding="utf-8")[:2500])
                break
            except OSError:
                pass

    for root in raices:
        humanizer_path = root / ".agents" / "skills" / "humanizer" / "SKILL.md"
        if humanizer_path.is_file():
            try:
                partes.append(humanizer_path.read_text(encoding="utf-8")[:1500])
                break
            except OSError:
                pass

    return "\n\n---\n\n".join(partes) if partes else _DEFAULT_AGENT_INSTRUCTIONS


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

    usar_live = whatsapp_configurado() and (
        settings.OPENCLAW_OUTREACH_MODE == "live" or bool(args.get("reply_to_inbound"))
    )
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
        res_envio = await enviar_whatsapp_texto(to_e164=destino, message=mensaje)
        registro["status"] = res_envio["status"]
        registro["provider_message_id"] = res_envio["provider_message_id"]
        registro["error"] = res_envio["error"]

    await redis_client.lpush(WA_MESSAGES_KEY, json.dumps(registro))
    await redis_client.ltrim(WA_MESSAGES_KEY, 0, 99)
    return {"ok": registro["status"] != "error", "registro": registro}


async def _tool_send_email_reply(args: dict[str, Any]) -> dict[str, Any]:
    from app.services.outreach import enviar_correo_smtp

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
    """Al recibir un mensaje entrante, invoca al modelo con el historial real de la charla."""
    instrucciones_base = cargar_instrucciones_agente()
    historial = await _cargar_historial_whatsapp(sender, limit=10) if channel == "whatsapp" else []

    url = f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/chat"
    headers = {"Content-Type": "application/json"}
    if settings.OLLAMA_API_KEY.strip():
        headers["Authorization"] = f"Bearer {settings.OLLAMA_API_KEY.strip()}"

    tool_results: list[dict[str, Any]] = []
    assistant_content = ""
    status_run = "completed"
    error_detail = ""

    try:
        if channel == "whatsapp":
            system_chat = (
                "Eres un asesor humano de JeiKeiSolutions chateando por WhatsApp.\n"
                "REGLAS ESTRICTAS DE CONVERSACIÓN:\n"
                "1. Mantén una charla natural, cálida y humana, NUNCA un interrogatorio ni una plantilla robótica.\n"
                "2. Responde directamente a lo que la persona acaba de decir (si saluda, saluda; si se presenta, respóndele acorde; si pregunta algo, contéstale primero).\n"
                "3. Máximo 1 a 3 líneas cortas por mensaje y como mucho UNA pregunta suave (o ninguna si no hace falta).\n"
                "4. Lee todo el historial previo y NUNCA repitas preguntas o saludos que ya enviaste.\n"
                "5. Usa el mismo idioma del contacto. Aplica empatía para bajar la guardia antes de hablar de términos.\n"
                "6. Nunca inventes cifras ni envíes ofertas económicas vinculantes.\n\n"
                f"Contexto de negocio:\n{instrucciones_base[:1800]}"
            )
            chat_messages: list[dict[str, str]] = [{"role": "system", "content": system_chat}]
            for h in historial:
                txt = str(h.get("message") or "").strip()
                if not txt:
                    continue
                role = "user" if h.get("direction") == "inbound" else "assistant"
                chat_messages.append({"role": role, "content": txt})
            if not chat_messages or chat_messages[-1].get("role") != "user" or chat_messages[-1].get("content") != message.strip():
                chat_messages.append({"role": "user", "content": message.strip()})

            chat_payload = {
                "model": settings.OLLAMA_MODEL,
                "stream": False,
                "messages": chat_messages,
            }
            async with httpx.AsyncClient(timeout=min(float(settings.OLLAMA_TIMEOUT_SEGUNDOS), 60.0)) as client:
                resp = await client.post(url, headers=headers, json=chat_payload)
            resp.raise_for_status()
            assistant_content = str(((resp.json().get("message") or {}).get("content")) or "").strip()
            if assistant_content and _E164_RE.match(sender.strip()):
                res = await ejecutar_herramienta_modelo(
                    "send_whatsapp_message",
                    {
                        "to_e164": sender.strip(),
                        "message": assistant_content,
                        "property_label": property_label,
                        "reply_to_inbound": True,
                    },
                )
                tool_results.append({"tool": "send_whatsapp_message", "result": res})
        else:
            contexto_usuario = {
                "evento": "inbound_message",
                "canal": channel,
                "remitente": sender,
                "asunto": subject,
                "propiedad": property_label,
                "mensaje_entrante": message,
            }
            payload = {
                "model": settings.OLLAMA_MODEL,
                "stream": False,
                "messages": [
                    {"role": "system", "content": instrucciones_base},
                    {
                        "role": "user",
                        "content": (
                            "Llegó un mensaje entrante por correo. Si incluye número de WhatsApp, usa "
                            "`register_whatsapp_contact` y `send_whatsapp_message`. Si no, responde de forma natural "
                            "solicitando WhatsApp.\n" + json.dumps(contexto_usuario, ensure_ascii=False)
                        ),
                    },
                ],
                "tools": AGENT_TOOLS,
            }
            async with httpx.AsyncClient(timeout=min(float(settings.OLLAMA_TIMEOUT_SEGUNDOS), 90.0)) as client:
                resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            msg_out = (resp.json().get("message") or {})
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
                parsed_args = raw_args if isinstance(raw_args, dict) else {}
                res = await ejecutar_herramienta_modelo(fn_name, parsed_args)
                tool_results.append({"tool": fn_name, "result": res})
    except Exception as exc:  # noqa: BLE001
        status_run = "model_error"
        error_detail = str(exc)
        logger.warning("inbound_model_agent_error", extra={"error": error_detail, "sender": sender})

    run_record = {
        "id": f"run-{uuid4().hex[:8]}",
        "channel": channel,
        "sender": sender,
        "status": status_run,
        "error": error_detail,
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


_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?:\+?1[\s.\-]?)?\(?([2-9]\d{2})\)?[\s.\-]?(\d{3})[\s.\-]?(\d{4})")


def extraer_canales_contacto(contacto: str | None, datos_crudos: dict[str, Any] | None = None) -> tuple[str | None, str | None]:
    """Extrae (whatsapp_e164, email) desde el contacto del vendedor o datos crudos."""
    blob_partes = [str(contacto or "")]
    if isinstance(datos_crudos, dict):
        for k in ("contacto_vendedor", "seller_phone", "agent_phone", "phone", "whatsapp", "email", "seller_email"):
            if datos_crudos.get(k):
                blob_partes.append(str(datos_crudos[k]))
    blob = " | ".join(blob_partes)

    wa_e164: str | None = None
    m_e164 = re.search(r"\+[1-9]\d{7,14}", blob)
    if m_e164:
        wa_e164 = m_e164.group(0)
    else:
        m_us = _PHONE_RE.search(blob)
        if m_us:
            wa_e164 = f"+1{m_us.group(1)}{m_us.group(2)}{m_us.group(3)}"

    m_mail = _EMAIL_RE.search(blob)
    email_addr = m_mail.group(0) if m_mail else None
    return wa_e164, email_addr


async def iniciar_comunicacion_aprobada(
    *,
    ubicacion: str,
    url_origen: str,
    precio_publicado_usd: float,
    precio_oferta_usd: float,
    contacto_vendedor: str | None,
    datos_crudos: dict[str, Any] | None,
    condiciones: str,
    borrador_guia: str,
) -> dict[str, Any]:
    """Al aprobar una propiedad en Telegram, invoca al modelo para iniciar la negociación por WhatsApp o correo."""
    wa_e164, email_addr = extraer_canales_contacto(contacto_vendedor, datos_crudos)
    if not wa_e164 and ubicacion:
        try:
            override = await redis_client.hget(WA_CONTACT_OVERRIDES_KEY, ubicacion)
            if override:
                wa_e164 = override.decode("utf-8") if isinstance(override, bytes) else str(override)
        except Exception:  # noqa: BLE001
            pass

    if not wa_e164 and not email_addr:
        return {"ok": False, "channel": "none", "detail": "Sin teléfono/WhatsApp ni correo del vendedor"}

    canal = "whatsapp" if wa_e164 else "email"
    instrucciones = cargar_instrucciones_agente()
    contexto = {
        "evento": "approved_property_outreach",
        "canal_obligatorio": canal,
        "whatsapp_e164": wa_e164,
        "email_destino": email_addr,
        "propiedad": ubicacion,
        "url": url_origen,
        "precio_publicado_usd": precio_publicado_usd,
        "precio_inicio_usd": precio_oferta_usd,
        "condiciones_usuario": condiciones,
        "guia_referencia": borrador_guia[:1200],
    }

    url = f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/chat"
    headers = {"Content-Type": "application/json"}
    if settings.OLLAMA_API_KEY.strip():
        headers["Authorization"] = f"Bearer {settings.OLLAMA_API_KEY.strip()}"

    tool_hint = (
        f"Usa `send_whatsapp_message` con `to_e164`: `{wa_e164}`."
        if canal == "whatsapp"
        else f"Usa `send_email_reply` con `to_email`: `{email_addr}` y solicita su número de WhatsApp en este primer correo."
    )
    payload = {
        "model": settings.OLLAMA_MODEL,
        "stream": False,
        "messages": [
            {"role": "system", "content": instrucciones},
            {
                "role": "user",
                "content": (
                    "El usuario aprobó iniciar negociación por esta propiedad. Redacta el primer mensaje "
                    "natural en inglés (usando la guía como referencia, sin hacer oferta económica salvo que "
                    f"se indique en condiciones_usuario). {tool_hint}\n"
                    + json.dumps(contexto, ensure_ascii=False)
                ),
            },
        ],
        "tools": AGENT_TOOLS,
    }

    tool_results: list[dict[str, Any]] = []
    assistant_content = ""
    try:
        async with httpx.AsyncClient(timeout=min(float(settings.OLLAMA_TIMEOUT_SEGUNDOS), 60.0)) as client:
            resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        msg_out = (resp.json().get("message") or {})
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
            parsed_args = raw_args if isinstance(raw_args, dict) else {}
            if fn_name == "send_whatsapp_message":
                parsed_args.setdefault("reply_to_inbound", True)
            res = await ejecutar_herramienta_modelo(fn_name, parsed_args)
            tool_results.append({"tool": fn_name, "result": res})
    except Exception as exc:  # noqa: BLE001
        logger.warning("approved_outreach_model_error", extra={"error": str(exc), "propiedad": ubicacion})

    if not tool_results:
        texto_envio = assistant_content or borrador_guia
        if canal == "whatsapp" and wa_e164:
            res = await ejecutar_herramienta_modelo(
                "send_whatsapp_message",
                {"to_e164": wa_e164, "message": texto_envio, "property_label": ubicacion, "reply_to_inbound": True},
            )
            tool_results.append({"tool": "send_whatsapp_message", "result": res})
        elif canal == "email" and email_addr:
            if "whatsapp" not in texto_envio.lower():
                texto_envio += "\n\nIf you prefer, feel free to share a WhatsApp number so we can coordinate more quickly."
            res = await ejecutar_herramienta_modelo(
                "send_email_reply",
                {
                    "to_email": email_addr,
                    "subject": f"Question about {ubicacion}",
                    "body": texto_envio,
                    "property_label": ubicacion,
                },
            )
            tool_results.append({"tool": "send_email_reply", "result": res})

    ok_any = any(bool((t.get("result") or {}).get("ok")) for t in tool_results)
    return {
        "ok": ok_any,
        "channel": canal,
        "target": wa_e164 or email_addr,
        "tools_executed": tool_results,
    }
