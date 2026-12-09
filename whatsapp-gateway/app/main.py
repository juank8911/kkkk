"""Microservicio independiente WhatsApp Gateway multi-servicio (JeiKeiSolutions)."""

from __future__ import annotations

import asyncio
import hmac
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from pydantic import BaseModel, Field

from app.config import settings
from app.email_client import send_email, smtp_configured
from app.evolution_client import check_whatsapp_numbers, get_connection_state_and_qr, send_poll, send_text
from app.storage import GatewayStore, normalize_e164

logger = logging.getLogger("WhatsAppGateway")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

store = GatewayStore()
_BG_TASKS: set[asyncio.Task[Any]] = set()


def _track_task(coro: Any) -> asyncio.Task[Any]:
    task = asyncio.create_task(coro)
    _BG_TASKS.add(task)
    task.add_done_callback(_BG_TASKS.discard)
    return task


def _extract_token(x_api_key: str | None, authorization: str | None) -> str:
    token = (x_api_key or "").strip()
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    return token


async def require_admin_key(
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> str:
    expected = settings.GATEWAY_API_KEY.strip()
    if not expected:
        return "admin"
    token = _extract_token(x_api_key, authorization)
    if not token or not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Se requiere API key de administrador")
    return "admin"


async def authenticate_caller(
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> str | None:
    """Devuelve None si es admin master key, o el service_id si es token propio del servicio."""
    token = _extract_token(x_api_key, authorization)
    expected = settings.GATEWAY_API_KEY.strip()
    if expected and token and hmac.compare_digest(token, expected):
        return None
    svc = await store.get_service_by_token(token)
    if svc and svc.get("active", True):
        return str(svc["service_id"])
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token de servicio o API key inválida")


@asynccontextmanager
async def lifespan(_: FastAPI):
    await store.ensure_default_services()
    yield


app = FastAPI(title=settings.APP_NAME, version="1.0.0", lifespan=lifespan)


class ServiceCreate(BaseModel):
    service_id: str = Field(..., min_length=2, max_length=60)
    name: str = Field(..., min_length=2, max_length=120)
    description: str = ""
    api_token: str = ""
    webhook_url: str = ""
    webhook_secret: str = ""
    webhook_auth_header: str = ""
    menu_option: str = ""
    keywords: list[str] = Field(default_factory=list)
    active: bool = True


class ServiceUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    api_token: str | None = None
    webhook_url: str | None = None
    webhook_secret: str | None = None
    webhook_auth_header: str | None = None
    menu_option: str | None = None
    keywords: list[str] | None = None
    active: bool | None = None


class SendMessageRequest(BaseModel):
    service_id: str = Field(..., min_length=2, max_length=60)
    to: str = Field(..., min_length=3, max_length=254)
    message: str = Field(..., min_length=1, max_length=10000)
    channel: str = Field(default="auto", description="auto | whatsapp | email")
    to_email: str = Field(default="", description="Correo alternativo o destino de respaldo")
    subject: str = Field(default="", description="Asunto del correo si se envía por email")
    metadata: dict[str, Any] = Field(default_factory=dict)
    check_whatsapp: bool = True


class EmailInboundRequest(BaseModel):
    from_email: str
    subject: str = ""
    message: str
    message_id: str = ""


class AssignChatRequest(BaseModel):
    service_id: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class CheckNumbersRequest(BaseModel):
    numbers: list[str] = Field(..., min_length=1, max_length=100)


def _build_menu_text(services: list[dict[str, Any]]) -> str:
    lines = [settings.MENU_HEADER.strip(), ""]
    for idx, svc in enumerate(services, start=1):
        opt = str(svc.get("menu_option") or idx).strip()
        name = str(svc.get("name") or svc.get("service_id"))
        desc = str(svc.get("description") or "").strip()
        lines.append(f"{opt}. {name}" + (f" — {desc}" if desc else ""))
    if settings.MENU_FOOTER.strip():
        lines.extend(["", settings.MENU_FOOTER.strip()])
    return "\n".join(lines)


def _build_menu_options(services: list[dict[str, Any]]) -> list[str]:
    opts: list[str] = []
    for idx, svc in enumerate(services, start=1):
        opt = str(svc.get("menu_option") or idx).strip()
        name = str(svc.get("name") or svc.get("service_id"))
        opts.append(f"{opt}. {name}")
    return opts


async def _send_welcome_menu(to_e164: str, services: list[dict[str, Any]]) -> dict[str, Any]:
    options = _build_menu_options(services)
    if options:
        res = await send_poll(
            to_e164=to_e164,
            title="¡Hola! ¿Con qué área de JeiKeiSolutions deseas hablar? (Escribe *menu* cuando quieras cambiar)",
            options=options,
            selectable_count=1,
        )
        if res.get("status") == "sent":
            return res
    return await send_text(to_e164=to_e164, message=_build_menu_text(services))


def _match_service_from_text(text: str, services: list[dict[str, Any]]) -> dict[str, Any] | None:
    clean = (text or "").strip().lower()
    if not clean:
        return None
    for idx, svc in enumerate(services, start=1):
        opt = str(svc.get("menu_option") or idx).strip().lower()
        name_l = str(svc.get("name") or "").strip().lower()
        if clean == opt or clean == f"{opt}." or clean.startswith(f"{opt}. ") or (name_l and clean == name_l):
            return svc
    for svc in services:
        if clean == str(svc.get("service_id") or "").lower():
            return svc
        for kw in svc.get("keywords") or []:
            kw_l = str(kw).strip().lower()
            if kw_l and (clean == kw_l or (len(kw_l) >= 3 and kw_l in clean)):
                return svc
    return None


async def _forward_to_service(
    service: dict[str, Any],
    *,
    event: str,
    from_e164: str,
    message: str,
    message_id: str,
    push_name: str,
    metadata: dict[str, Any],
    raw_lid: str | None = None,
) -> dict[str, Any]:
    webhook_url = str(service.get("webhook_url") or "").strip()
    if not webhook_url:
        return {"forwarded": False, "reason": "service_without_webhook"}

    payload = {
        "source": "whatsapp_gateway",
        "event": event,
        "service_id": service["service_id"],
        "from_e164": from_e164,
        "message": message,
        "message_id": message_id,
        "push_name": push_name,
        "metadata": metadata,
        "raw_lid": raw_lid,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    headers = {"Content-Type": "application/json"}
    secret = str(service.get("webhook_secret") or "").strip()
    if secret:
        headers["X-Service-Secret"] = secret
    auth_header = str(service.get("webhook_auth_header") or "").strip()
    if auth_header:
        headers["Authorization"] = auth_header

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(webhook_url, headers=headers, json=payload)
        return {"forwarded": resp.status_code < 400, "status_code": resp.status_code}
    except Exception as exc:
        logger.warning("forward_service_error service=%s error=%s", service["service_id"], exc)
        return {"forwarded": False, "error": str(exc)}


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": settings.APP_NAME}


def _mask_service(svc: dict[str, Any], *, reveal_tokens: bool = False) -> dict[str, Any]:
    copy = dict(svc)
    if not reveal_tokens:
        tok = str(copy.get("api_token") or "")
        copy["api_token"] = f"{tok[:10]}..." if len(tok) > 10 else "***"
        if copy.get("webhook_secret"):
            copy["webhook_secret"] = "***"
        if copy.get("webhook_auth_header"):
            copy["webhook_auth_header"] = "***"
    return copy


@app.get("/api/v1/services")
async def list_services(
    include_inactive: bool = False,
    reveal_tokens: bool = False,
    caller_service_id: str | None = Depends(authenticate_caller),
) -> dict[str, Any]:
    services = await store.list_services(include_inactive=include_inactive)
    if caller_service_id is not None:
        own = [s for s in services if s.get("service_id") == caller_service_id]
        return {"services": [_mask_service(s, reveal_tokens=False) for s in own]}
    return {
        "services": [_mask_service(s, reveal_tokens=reveal_tokens) for s in services],
        "menu_preview": _build_menu_text([s for s in services if s.get("active", True)]),
    }


@app.post("/api/v1/services", dependencies=[Depends(require_admin_key)])
async def create_or_replace_service(payload: ServiceCreate) -> dict[str, Any]:
    saved = await store.upsert_service(payload.model_dump())
    return {"ok": True, "service": saved}


@app.patch("/api/v1/services/{service_id}", dependencies=[Depends(require_admin_key)])
async def update_service(service_id: str, payload: ServiceUpdate) -> dict[str, Any]:
    existing = await store.get_service(service_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Servicio no encontrado")
    merged = {**existing, **{k: v for k, v in payload.model_dump().items() if v is not None}}
    saved = await store.upsert_service(merged)
    return {"ok": True, "service": _mask_service(saved, reveal_tokens=False)}


@app.delete("/api/v1/services/{service_id}", dependencies=[Depends(require_admin_key)])
async def delete_service(service_id: str) -> dict[str, Any]:
    removed = await store.delete_service(service_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Servicio no encontrado")
    return {"ok": True, "service_id": service_id}


@app.post("/api/v1/messages/send")
async def send_message(
    payload: SendMessageRequest,
    caller_service_id: str | None = Depends(authenticate_caller),
) -> dict[str, Any]:
    target_sid = payload.service_id.strip().lower()
    if caller_service_id is not None and caller_service_id != target_sid:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Este token solo puede enviar como '{caller_service_id}', no como '{target_sid}'",
        )
    svc = await store.get_service(target_sid)
    if not svc or not svc.get("active", True):
        raise HTTPException(status_code=404, detail=f"Servicio '{payload.service_id}' no existe o está inactivo")

    req_channel = (payload.channel or "auto").strip().lower()
    if req_channel not in {"auto", "whatsapp", "email"}:
        raise HTTPException(status_code=400, detail="channel debe ser 'auto', 'whatsapp' o 'email'")

    raw_to = payload.to.strip()
    is_email_target = "@" in raw_to
    target_email = raw_to.lower() if is_email_target else payload.to_email.strip().lower()

    async def _dispatch_email(email_dest: str) -> dict[str, Any]:
        if not email_dest or "@" not in email_dest:
            raise HTTPException(status_code=400, detail="Correo destino inválido")
        subj = payload.subject.strip() or str((payload.metadata or {}).get("subject") or f"Message from {svc['name']}")
        res_mail = await send_email(to_email=email_dest, subject=subj, body=payload.message)
        if res_mail["status"] == "sent":
            await store.bind_email(
                email_addr=email_dest,
                service_id=svc["service_id"],
                metadata=payload.metadata,
            )
        rec = {
            "ok": res_mail["status"] == "sent",
            "channel": "email",
            "direction": "outbound",
            "service_id": svc["service_id"],
            "to": email_dest,
            "subject": subj,
            "message": payload.message.strip(),
            "metadata": payload.metadata,
            "status": res_mail["status"],
            "provider_message_id": res_mail["provider_message_id"],
            "error": res_mail["error"],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        await store.append_log(rec)
        return rec

    if req_channel == "email" or (req_channel == "auto" and is_email_target):
        return await _dispatch_email(target_email)

    to_e164 = normalize_e164(raw_to)
    if not to_e164 or len(to_e164) < 8:
        if req_channel == "auto" and target_email:
            return await _dispatch_email(target_email)
        raise HTTPException(status_code=400, detail="Número destino inválido")

    if payload.check_whatsapp:
        checked = await check_whatsapp_numbers([to_e164])
        if to_e164 in checked and not checked[to_e164]:
            if req_channel == "auto" and target_email and smtp_configured():
                return await _dispatch_email(target_email)
            rec = {
                "ok": False,
                "channel": "whatsapp",
                "direction": "outbound",
                "service_id": svc["service_id"],
                "to": to_e164,
                "status": "not_on_whatsapp",
                "provider_message_id": None,
                "error": "El número no tiene cuenta de WhatsApp activa",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            await store.append_log(rec)
            return rec

    res = await send_text(to_e164=to_e164, message=payload.message)
    if res["status"] == "sent":
        await store.bind_chat(
            phone_e164=to_e164,
            service_id=svc["service_id"],
            state="bound",
            metadata=payload.metadata,
        )

    record = {
        "ok": res["status"] == "sent",
        "channel": "whatsapp",
        "direction": "outbound",
        "service_id": svc["service_id"],
        "to": to_e164,
        "message": payload.message.strip(),
        "metadata": payload.metadata,
        "status": res["status"],
        "provider_message_id": res["provider_message_id"],
        "error": res["error"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    await store.append_log(record)
    return record


@app.post("/api/v1/email/inbound", dependencies=[Depends(require_admin_key)])
async def email_inbound(payload: EmailInboundRequest) -> dict[str, Any]:
    """Recibe respuestas de correo y las enruta al webhook del servicio asociado."""
    sender = payload.from_email.strip().lower()
    binding = await store.get_email_binding(sender)
    if not binding or not binding.get("service_id"):
        return {"ok": False, "status": "unbound_email", "from_email": sender}
    svc = await store.get_service(binding["service_id"])
    if not svc or not svc.get("active", True):
        return {"ok": False, "status": "service_inactive", "service_id": binding.get("service_id")}
    fwd = await _forward_to_service(
        svc,
        event="email.received",
        from_e164=sender,
        message=payload.message,
        message_id=payload.message_id or f"mail-in-{int(datetime.now(timezone.utc).timestamp())}",
        push_name=sender,
        metadata={**(binding.get("metadata") or {}), "subject": payload.subject, "channel": "email"},
    )
    await store.append_log({
        "direction": "inbound",
        "channel": "email",
        "from": sender,
        "service_id": svc["service_id"],
        "message": payload.message[:300],
        "forward": fwd,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })
    return {"ok": True, "service_id": svc["service_id"], "forward": fwd}


@app.get("/api/v1/chats", dependencies=[Depends(require_admin_key)])
async def list_chats(limit: int = 100) -> dict[str, Any]:
    return {"chats": await store.list_chats(limit=limit)}


@app.post("/api/v1/chats/{phone}/assign", dependencies=[Depends(require_admin_key)])
async def assign_chat(phone: str, payload: AssignChatRequest) -> dict[str, Any]:
    svc = await store.get_service(payload.service_id)
    if not svc:
        raise HTTPException(status_code=404, detail="Servicio no encontrado")
    phone_e164 = normalize_e164(phone)
    binding = await store.bind_chat(
        phone_e164=phone_e164,
        service_id=svc["service_id"],
        state="bound",
        metadata=payload.metadata,
    )
    return {"ok": True, "chat": binding}


@app.get("/api/v1/logs", dependencies=[Depends(require_admin_key)])
async def get_logs(limit: int = 50) -> dict[str, Any]:
    return {"logs": await store.get_logs(limit=limit)}


@app.get("/api/v1/whatsapp/status", dependencies=[Depends(authenticate_caller)])
@app.get("/api/v1/whatsapp/qr", dependencies=[Depends(authenticate_caller)])
async def whatsapp_status() -> dict[str, Any]:
    return await get_connection_state_and_qr()


@app.post("/api/v1/whatsapp/check-numbers", dependencies=[Depends(authenticate_caller)])
async def whatsapp_check_numbers(payload: CheckNumbersRequest) -> dict[str, Any]:
    normalized = [normalize_e164(n) for n in payload.numbers if normalize_e164(n)]
    results = await check_whatsapp_numbers(normalized)
    return {"results": results}


async def _handle_inbound_message(
    *,
    from_e164: str,
    text_body: str,
    msg_id: str,
    push_name: str,
    raw_lid: str | None,
) -> None:
    services = await store.list_services(include_inactive=False)
    clean_lower = text_body.strip().lower()

    if clean_lower in {"menu", "menú", "0", "cambiar", "inicio", "start"}:
        await store.bind_chat(phone_e164=from_e164, service_id=None, state="pending_menu")
        await _send_welcome_menu(from_e164, services)
        await store.append_log({
            "direction": "inbound",
            "from": from_e164,
            "action": "menu_sent",
            "message": text_body,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        return

    binding = await store.get_chat_binding(from_e164)
    if binding and binding.get("state") == "bound" and binding.get("service_id"):
        svc = await store.get_service(binding["service_id"])
        if svc and svc.get("active", True):
            fwd = await _forward_to_service(
                svc,
                event="message.received",
                from_e164=from_e164,
                message=text_body,
                message_id=msg_id,
                push_name=push_name,
                metadata=binding.get("metadata") or {},
                raw_lid=raw_lid,
            )
            await store.append_log({
                "direction": "inbound",
                "from": from_e164,
                "service_id": svc["service_id"],
                "message": text_body,
                "forward": fwd,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })
            return

    matched = _match_service_from_text(text_body, services)
    if matched:
        await store.bind_chat(phone_e164=from_e164, service_id=matched["service_id"], state="bound")
        fwd = await _forward_to_service(
            matched,
            event="menu.selected",
            from_e164=from_e164,
            message=text_body,
            message_id=msg_id,
            push_name=push_name,
            metadata={},
            raw_lid=raw_lid,
        )
        if not fwd.get("forwarded"):
            await send_text(
                to_e164=from_e164,
                message=f"Perfecto, te conectamos con *{matched['name']}*. ¿En qué te podemos ayudar?",
            )
        await store.append_log({
            "direction": "inbound",
            "from": from_e164,
            "service_id": matched["service_id"],
            "action": "menu_matched",
            "message": text_body,
            "forward": fwd,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        return

    await store.bind_chat(phone_e164=from_e164, service_id=None, state="pending_menu")
    await _send_welcome_menu(from_e164, services)
    await store.append_log({
        "direction": "inbound",
        "from": from_e164,
        "action": "welcome_menu_sent",
        "message": text_body,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })


@app.post("/api/v1/evolution/webhook")
async def evolution_webhook(
    request: Request,
    x_evolution_secret: str | None = Header(default=None),
    secret: str | None = None,
) -> dict[str, str]:
    expected_secret = settings.EVOLUTION_WEBHOOK_SECRET.strip()
    if expected_secret:
        provided = (x_evolution_secret or secret or "").strip()
        if not provided or not hmac.compare_digest(provided, expected_secret):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Webhook secret inválido")

    try:
        payload = await request.json()
    except Exception:
        return {"status": "ignored"}

    event_name = str(payload.get("event") or "").lower().replace("_", ".")
    if event_name not in {"messages.upsert", "messages.set", "messages.update"}:
        return {"status": "ok"}

    data = payload.get("data")
    items = data if isinstance(data, list) else ([data] if isinstance(data, dict) else [])

    for item in items:
        if not isinstance(item, dict):
            continue
        key = item.get("key") or {}
        if event_name == "messages.update":
            # Maneja votos en encuestas interactivas (pollUpdates)
            poll_updates = item.get("pollUpdates") or []
            if not poll_updates:
                continue
            remote_jid = str(item.get("remoteJid") or key.get("remoteJid") or "")
            if not remote_jid or "@g.us" in remote_jid:
                continue
            selected_name = ""
            for pu in poll_updates:
                if isinstance(pu, dict) and pu.get("name"):
                    selected_name = str(pu.get("name") or "").strip()
            if not selected_name:
                continue
            from_e164 = (
                (await store.resolve_lid_phone(remote_jid.split("@")[0].strip()))
                if "@lid" in remote_jid
                else normalize_e164(remote_jid.split("@")[0])
            )
            if not from_e164:
                continue
            vote_id = str(item.get("keyId") or key.get("id") or "") + ":" + selected_name
            if not await store.mark_seen_once(vote_id):
                continue
            _track_task(
                _handle_inbound_message(
                    from_e164=from_e164,
                    text_body=selected_name,
                    msg_id=vote_id,
                    push_name=str(item.get("pushName") or ""),
                    raw_lid=remote_jid.split("@")[0].strip() if "@lid" in remote_jid else None,
                )
            )
            continue

        if key.get("fromMe"):
            continue
        remote_jid = str(key.get("remoteJid") or "")
        if not remote_jid or "@g.us" in remote_jid or "status@broadcast" in remote_jid:
            continue

        msg_id = str(key.get("id") or "")
        if msg_id and not await store.mark_seen_once(msg_id):
            continue

        msg_obj = item.get("message") or {}
        text_body = str(
            msg_obj.get("conversation")
            or (msg_obj.get("extendedTextMessage") or {}).get("text")
            or (msg_obj.get("imageMessage") or {}).get("caption")
            or ""
        ).strip()
        if not text_body:
            continue

        sender_pn = str(key.get("senderPn") or item.get("senderPn") or "").strip()
        raw_lid: str | None = None
        if "@lid" in remote_jid:
            lid_digits = remote_jid.split("@")[0].strip()
            raw_lid = lid_digits
            if sender_pn and "@" in sender_pn:
                from_e164 = normalize_e164(sender_pn.split("@")[0])
                await store.save_lid_phone(lid_digits, from_e164)
            else:
                from_e164 = (await store.resolve_lid_phone(lid_digits)) or normalize_e164(lid_digits)
        else:
            from_e164 = normalize_e164(remote_jid.split("@")[0])

        if not from_e164:
            continue

        push_name = str(item.get("pushName") or "").strip()
        _track_task(
            _handle_inbound_message(
                from_e164=from_e164,
                text_body=text_body,
                msg_id=msg_id,
                push_name=push_name,
                raw_lid=raw_lid,
            )
        )

    return {"status": "ok"}
