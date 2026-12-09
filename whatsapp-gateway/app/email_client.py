"""Cliente SMTP asíncrono para envío de correos desde el gateway."""

from __future__ import annotations

import asyncio
import smtplib
from email.message import EmailMessage
from email.utils import make_msgid
from typing import Any

from app.config import settings


def smtp_configured() -> bool:
    """Indica si el servidor SMTP está configurado."""
    return bool(settings.SMTP_HOST.strip() and settings.SMTP_USER.strip() and settings.SMTP_PASSWORD.strip())


def _send_sync(*, to_email: str, subject: str, body: str, reply_to: str = "") -> dict[str, Any]:
    host = settings.SMTP_HOST.strip()
    user = settings.SMTP_USER.strip()
    password = settings.SMTP_PASSWORD
    port = int(settings.SMTP_PORT)

    msg = EmailMessage()
    from_header = f"{settings.SMTP_FROM_NAME} <{user}>" if settings.SMTP_FROM_NAME.strip() else user
    msg["From"] = from_header
    msg["To"] = to_email.strip()
    msg["Subject"] = subject.strip() or "Message from JeiKeiSolutions"
    msg["Message-ID"] = make_msgid(domain=user.split("@")[-1] if "@" in user else "jeikeisolutions.com")
    if reply_to.strip():
        msg["Reply-To"] = reply_to.strip()
    msg.set_content(body.strip())

    try:
        if settings.SMTP_USE_SSL:
            with smtplib.SMTP_SSL(host, port, timeout=25) as server:
                server.login(user, password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=25) as server:
                if settings.SMTP_USE_TLS:
                    server.starttls()
                server.login(user, password)
                server.send_message(msg)
        return {"status": "sent", "provider_message_id": msg["Message-ID"], "error": None}
    except Exception as exc:
        return {"status": "error", "provider_message_id": None, "error": str(exc)}


async def send_email(*, to_email: str, subject: str, body: str, reply_to: str = "") -> dict[str, Any]:
    """Envía un correo electrónico vía SMTP sin bloquear el event loop."""
    if not smtp_configured():
        return {"status": "error", "provider_message_id": None, "error": "SMTP no configurado en el gateway"}
    return await asyncio.to_thread(_send_sync, to_email=to_email, subject=subject, body=body, reply_to=reply_to)
