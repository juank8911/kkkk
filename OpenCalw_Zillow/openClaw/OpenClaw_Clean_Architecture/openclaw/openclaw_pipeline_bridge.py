"""Puente Pipeline E2E (`openclaw_pipeline_bridge.py`) para OpenClaw v2.3.

Conecta en un flujo determinista y asíncrono:
1. Búsqueda multi-plataforma (`openclaw_search_router.py` + Firecrawl v2 con
   evasión WAF `auto -> stealth` sobre las 9 plataformas).
2. Filtro cuantitativo determinista (Cap Rate bruto mínimo, precio máximo y
   prioridad a `seller_financing_hint`, sin llamadas LLM para latencia mínima).
3. Generación automática de borradores de contacto 2FA (`seller_outreach.py`)
   con identidad corporativa `JeiKeiSolutions LLC` (`acquisitions@jeikeisolutions.com`).
4. Adaptadores de transporte reales listos para modo `live`:
   - Email corporativo vía Resend API (`RESEND_API_KEY`).
   - WhatsApp Business Cloud API (`WHATSAPP_ACCESS_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID`).
   - Telegram Bot API (`TELEGRAM_BOT_TOKEN`).
   - Llamadas salientes vía Twilio Voice API (`TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`).
"""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from openclaw_search_router import (
    NormalizedListing,
    OpenClawSearchOrchestrator,
    SearchRequest,
    _verificar_api_key,
)
from seller_outreach import (
    CorporateIdentityConfig,
    OutreachDispatchRequest,
    PropertyOutreachBrief,
    SellerContact,
    SellerOutreachGuard,
    TransportFn,
)

logger = logging.getLogger("OpenClaw.PipelineBridge")


# --- Adaptadores de transporte reales (usados únicamente en modo live tras 2FA) ---

def construir_transportes_live(http_client: httpx.AsyncClient | None = None) -> dict[str, TransportFn]:
    """Construye adaptadores HTTP asíncronos para Email, WhatsApp, Telegram y Llamadas."""

    async def _post_json(url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        own = http_client is None
        client = http_client or httpx.AsyncClient(timeout=20.0)
        try:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            return resp.json() if resp.content else {}
        finally:
            if own:
                await client.aclose()

    async def email_resend_transport(req: OutreachDispatchRequest) -> dict[str, Any]:
        api_key = os.getenv("RESEND_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("RESEND_API_KEY no configurada para envío de correo empresarial.")
        data = await _post_json(
            "https://api.resend.com/emails",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            payload={
                "from": req.remitente_corporativo,
                "to": [req.vendedor.email],
                "reply_to": req.reply_to,
                "subject": req.asunto,
                "text": req.mensaje_o_guion,
            },
        )
        return {"message_id": data.get("id", "")}

    async def whatsapp_cloud_transport(req: OutreachDispatchRequest) -> dict[str, Any]:
        token = os.getenv("WHATSAPP_ACCESS_TOKEN", "").strip()
        phone_id = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "").strip()
        if not token or not phone_id:
            raise RuntimeError("WHATSAPP_ACCESS_TOKEN o WHATSAPP_PHONE_NUMBER_ID no configurados.")
        destino = (req.vendedor.whatsapp_destino() or "").lstrip("+")
        data = await _post_json(
            f"https://graph.facebook.com/v21.0/{phone_id}/messages",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            payload={
                "messaging_product": "whatsapp",
                "to": destino,
                "type": "text",
                "text": {"body": req.mensaje_o_guion},
            },
        )
        msgs = data.get("messages", [{}])
        return {"message_id": msgs[0].get("id", "") if msgs else ""}

    async def telegram_bot_transport(req: OutreachDispatchRequest) -> dict[str, Any]:
        bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        if not bot_token:
            raise RuntimeError("TELEGRAM_BOT_TOKEN no configurado.")
        data = await _post_json(
            f"https://api.telegram.org/bot{bot_token}/sendMessage",
            headers={"Content-Type": "application/json"},
            payload={
                "chat_id": req.vendedor.telegram_target,
                "text": req.mensaje_o_guion,
            },
        )
        result = data.get("result", {}) if isinstance(data, dict) else {}
        return {"message_id": str(result.get("message_id", ""))}

    async def twilio_voice_transport(req: OutreachDispatchRequest) -> dict[str, Any]:
        sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
        auth = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
        from_num = os.getenv("OPENCLAW_CORP_PHONE_E164", "").strip()
        if not sid or not auth or not from_num:
            raise RuntimeError("Credenciales TWILIO_ACCOUNT_SID/TWILIO_AUTH_TOKEN/OPENCLAW_CORP_PHONE_E164 faltantes.")
        twiml = f"<Response><Say voice='Polly.Matthew'>{req.mensaje_o_guion}</Say></Response>"
        own = http_client is None
        client = http_client or httpx.AsyncClient(timeout=20.0)
        try:
            resp = await client.post(
                f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Calls.json",
                auth=(sid, auth),
                data={"To": req.vendedor.telefono_e164, "From": from_num, "Twiml": twiml},
            )
            resp.raise_for_status()
            data = resp.json()
            return {"call_sid": data.get("sid", "")}
        finally:
            if own:
                await client.aclose()

    return {
        "email": email_resend_transport,
        "whatsapp": whatsapp_cloud_transport,
        "telegram": telegram_bot_transport,
        "call": twilio_voice_transport,
    }


# --- Modelos de solicitud/respuesta para el Pipeline E2E ---

class DiscoverAndDraftRequest(BaseModel):
    search: SearchRequest
    chat_id_aprobador: str = Field(..., min_length=1, description="chat_id autorizado en OPENCLAW_TELEGRAM_ALLOWED_CHAT_IDS")
    canal_preferido: str = Field(default="email", pattern="^(email|whatsapp|telegram|call)$")
    min_cap_rate_bruto: float = Field(default=0.14, ge=0.0, le=1.0)
    max_precio_usd: float = Field(default=150_000.0, gt=0.0)
    descuento_oferta_pct: float = Field(default=0.12, ge=0.0, le=0.5)
    max_borradores: int = Field(default=5, ge=1, le=20)


class DraftSummary(BaseModel):
    propiedad_id: str
    direccion: str
    precio_usd: float
    cap_rate_bruto_est: float
    canal: str
    destino: str
    confirm_command: str
    mode: str


class DiscoverAndDraftResponse(BaseModel):
    job_id: str
    query: str
    total_deduplicado: int
    total_calificadas: int
    borradores_2fa: list[DraftSummary]
    omitidas_sin_contacto: int


class ApproveOutreachRequest(BaseModel):
    token: str = Field(..., min_length=4, max_length=32)
    chat_id: str = Field(..., min_length=1)


def _seleccionar_canal_y_contacto(
    prop: NormalizedListing,
    canal_preferido: str,
) -> tuple[str, SellerContact] | None:
    vendedor = SellerContact(
        nombre=prop.agente_nombre or "Listing Agent",
        email=prop.agente_email,
        telefono_e164=prop.agente_telefono,
    )
    orden = [canal_preferido] + [c for c in ("email", "whatsapp", "call") if c != canal_preferido]
    for canal in orden:
        if canal == "email" and vendedor.email:
            return "email", vendedor
        if canal in ("whatsapp", "call") and vendedor.telefono_e164:
            return canal, vendedor
    return None


def crear_router_pipeline(
    *,
    orchestrator: OpenClawSearchOrchestrator | None = None,
    outreach_guard: SellerOutreachGuard | None = None,
) -> APIRouter:
    """Crea el APIRouter E2E (`/v1/openclaw/pipeline`) listo para montar en `main_v2.py`."""
    orch = orchestrator or OpenClawSearchOrchestrator()
    guard = outreach_guard or SellerOutreachGuard(
        identity=CorporateIdentityConfig(),
        transports=construir_transportes_live(),
    )
    router = APIRouter(prefix="/v1/openclaw/pipeline", tags=["OpenClaw Pipeline E2E"])

    @router.post(
        "/discover-and-draft",
        response_model=DiscoverAndDraftResponse,
        dependencies=[Depends(_verificar_api_key)],
    )
    async def discover_and_draft(payload: DiscoverAndDraftRequest) -> DiscoverAndDraftResponse:
        search_res = await orch.ejecutar_busqueda(payload.search)

        calificadas = [
            p
            for p in search_res.propiedades
            if p.precio_usd <= payload.max_precio_usd and p.cap_rate_bruto_est >= payload.min_cap_rate_bruto
        ]

        borradores: list[DraftSummary] = []
        omitidas_sin_contacto = 0

        for prop in calificadas:
            if len(borradores) >= payload.max_borradores:
                break
            match = _seleccionar_canal_y_contacto(prop, payload.canal_preferido)
            if match is None:
                omitidas_sin_contacto += 1
                continue

            canal, vendedor = match
            oferta_objetivo = round(prop.precio_usd * (1.0 - payload.descuento_oferta_pct), 2)
            brief = PropertyOutreachBrief(
                propiedad_id=prop.fingerprint,
                direccion=prop.direccion,
                ciudad_estado=prop.ciudad_estado,
                precio_listado_usd=prop.precio_usd,
                oferta_objetivo_usd=oferta_objetivo,
                renta_hud_fmr_mensual=payload.search.hud_fmr_mensual_estimado,
                estrategia="seller_finance_or_cash" if prop.seller_financing_hint else "section8_cash",
            )
            try:
                pend = await guard.solicitar_contacto(
                    canal=canal,
                    vendedor=vendedor,
                    propiedad=brief,
                    chat_id=payload.chat_id_aprobador,
                )
            except PermissionError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            except ValueError:
                omitidas_sin_contacto += 1
                continue

            borradores.append(
                DraftSummary(
                    propiedad_id=prop.fingerprint,
                    direccion=prop.direccion,
                    precio_usd=prop.precio_usd,
                    cap_rate_bruto_est=prop.cap_rate_bruto_est,
                    canal=canal,
                    destino=pend["destino"],
                    confirm_command=pend["confirm_command"],
                    mode=pend["mode"],
                )
            )

        return DiscoverAndDraftResponse(
            job_id=search_res.job_id,
            query=search_res.query,
            total_deduplicado=search_res.total_deduplicado,
            total_calificadas=len(calificadas),
            borradores_2fa=borradores,
            omitidas_sin_contacto=omitidas_sin_contacto,
        )

    @router.post("/approve-outreach", dependencies=[Depends(_verificar_api_key)])
    async def approve_outreach(payload: ApproveOutreachRequest) -> dict[str, Any]:
        try:
            res = await guard.confirmar_contacto(token=payload.token, chat_id=payload.chat_id)
            return res.to_dict()
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return router
