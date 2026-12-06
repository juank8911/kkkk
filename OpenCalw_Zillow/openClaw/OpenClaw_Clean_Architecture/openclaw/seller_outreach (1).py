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

import hashlib
import hmac
import json
import logging
import os
import re
import secrets
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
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
            asunto = (
                f"Acquisition Inquiry: {propiedad.direccion} ({propiedad.ciudad_estado}) - "
                f"{self._id.company_name}"
            )
            cuerpo = (
                f"Hi {vendedor.nombre},\n\n"
                f"I am reaching out on behalf of {self._id.company_name} regarding the property at "
                f"{propiedad.direccion}, {propiedad.ciudad_estado} (listed at ${propiedad.precio_listado_usd:,.0f}).\n\n"
                f"Based on our underwriting (HUD FMR benchmark ~${propiedad.renta_hud_fmr_mensual:,.0f}/mo), "
                f"we are prepared to submit an offer around ${propiedad.oferta_objetivo_usd:,.0f} "
                f"({descuento_pct}% below ask) with flexible closing terms "
                f"({propiedad.estrategia.replace('_', ' ')}).\n\n"
                f"{('Notes: ' + propiedad.notas_adicionales + chr(10) + chr(10)) if propiedad.notas_adicionales else ''}"
                f"Please reply directly to {self._id.reply_to_email} or call {self._id.company_phone_e164} "
                f"if the seller is open to discussing terms.\n\n"
                f"Best regards,\n"
                f"{self._id.sender_name}\n"
                f"{self._id.company_name} | {self._id.sender_email}"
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
        self._transports: dict[str, TransportFn] = dict(transports or {})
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
        asunto_personalizado: str | None = None,
        mensaje_personalizado: str | None = None,
    ) -> dict[str, Any]:
        self._validar_chat_id(chat_id)
        c = canal.strip().lower()
        destino = self._resolver_destino(c, vendedor)
        asunto_auto, mensaje_auto = self.composer.construir_borrador(
            canal=c, vendedor=vendedor, propiedad=propiedad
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
