"""Endurecimiento de `execution.py`: Webhook Telegram con 2FA, Sandbox e Idempotencia.

Corrige las vulnerabilidades críticas detectadas en la auditoría de `execution.py`:
- Elimina el monto fijo (125,000 USDT) y el destino hardcodeado (`fiat_bridge_bank`).
- Exige firma `X-Telegram-Bot-Api-Secret-Token` en tiempo constante (`hmac.compare_digest`).
- Valida `chat_id` contra una lista blanca (`OPENCLAW_TELEGRAM_ALLOWED_CHAT_IDS`).
- Opera en modo `sandbox` por defecto (`OPENCLAW_EXECUTION_MODE=sandbox`); nunca mueve
  fondos reales sin habilitación explícita.
- Flujo obligatorio en dos pasos:
    1) `/buy <propiedad_id> <monto_usd> <destino>` -> emite token efímero en Redis (TTL 300s).
    2) `/confirm <token>` -> verifica autor, consume token atómicamente y aplica idempotencia.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import secrets
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

try:
    from app.core.otel_tracing import iniciar_span_openclaw
except ImportError:  # pragma: no cover
    class _FallbackSpan:
        def set_attribute(self, key: str, value: Any) -> None:
            return None

    @contextmanager
    def iniciar_span_openclaw(
        nombre_span: str,
        *,
        job_id: str | None = None,
        plataforma: str | None = None,
        parent_fields: dict[Any, Any] | None = None,
    ) -> Iterator[Any]:
        yield _FallbackSpan()

logger = logging.getLogger("OpenClaw.ExecutionSandbox")
router = APIRouter(prefix="/v1/webhook", tags=["Execution"])

CONFIRM_TTL_SECONDS = 300
IDEMPOTENCY_TTL_SECONDS = 86_400
MAX_SINGLE_ORDER_USD = 250_000.0


class OrdenCompraPendiente(BaseModel):
    order_id: str
    propiedad_id: str = Field(min_length=1, max_length=64)
    monto_usd: float = Field(gt=0.0, le=MAX_SINGLE_ORDER_USD)
    destino: str = Field(min_length=3, max_length=128)
    chat_id: str
    modo: str  # "sandbox" | "live"
    creada_en: str


def _verificar_secret_telegram(header_token: str | None) -> bool:
    expected = os.getenv("TELEGRAM_WEBHOOK_SECRET", "")
    if not expected or not header_token:
        return False
    return hmac.compare_digest(expected.encode("utf-8"), header_token.encode("utf-8"))


def _chat_autorizado(chat_id: str) -> bool:
    raw = os.getenv("OPENCLAW_TELEGRAM_ALLOWED_CHAT_IDS", "")
    permitidos = {c.strip() for c in raw.split(",") if c.strip()}
    return str(chat_id) in permitidos


def _modo_ejecucion() -> str:
    modo = os.getenv("OPENCLAW_EXECUTION_MODE", "sandbox").strip().lower()
    return "live" if modo == "live" else "sandbox"


class TelegramExecutionGuard:
    """Gestiona confirmación en dos pasos, sandbox e idempotencia para `/buy`."""

    def __init__(self, redis_client: Any) -> None:
        self._redis = redis_client

    @staticmethod
    def _token_key(token: str) -> str:
        return f"openclaw:exec:confirm:{token}"

    @staticmethod
    def _idemp_key(order_id: str) -> str:
        return f"openclaw:exec:idemp:{order_id}"

    async def solicitar_compra(
        self,
        *,
        chat_id: str,
        propiedad_id: str,
        monto_usd: float,
        destino: str,
    ) -> dict[str, Any]:
        if monto_usd <= 0 or monto_usd > MAX_SINGLE_ORDER_USD:
            raise HTTPException(
                status_code=400,
                detail=f"Monto fuera de límite permitido (0 < monto <= {MAX_SINGLE_ORDER_USD:,.0f} USD).",
            )
        if destino.strip().lower() == "fiat_bridge_bank":
            raise HTTPException(
                status_code=400,
                detail="Destino legado `fiat_bridge_bank` bloqueado por política de seguridad.",
            )

        token = secrets.token_hex(4).upper()
        order_id = f"ord-{propiedad_id}-{token.lower()}"
        orden = OrdenCompraPendiente(
            order_id=order_id,
            propiedad_id=propiedad_id,
            monto_usd=round(monto_usd, 2),
            destino=destino.strip(),
            chat_id=str(chat_id),
            modo=_modo_ejecucion(),
            creada_en=datetime.now(timezone.utc).isoformat(),
        )
        await self._redis.set(
            self._token_key(token),
            orden.model_dump_json(),
            ex=CONFIRM_TTL_SECONDS,
        )
        return {
            "status": "pending_confirmation",
            "mode": orden.modo,
            "order_id": orden.order_id,
            "confirm_command": f"/confirm {token}",
            "expires_in_seconds": CONFIRM_TTL_SECONDS,
        }

    async def confirmar_compra(self, *, chat_id: str, token: str) -> dict[str, Any]:
        key = self._token_key(token.strip().upper())
        raw = await self._redis.get(key)
        if not raw:
            raise HTTPException(status_code=404, detail="Token de confirmación expirado o inexistente.")

        payload_str = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
        orden = OrdenCompraPendiente.model_validate_json(payload_str)

        if orden.chat_id != str(chat_id):
            raise HTTPException(status_code=403, detail="Solo el chat solicitante puede confirmar esta orden.")

        # Idempotencia atómica antes de ejecutar
        reclamado = await self._redis.set(
            self._idemp_key(orden.order_id),
            "executed",
            nx=True,
            ex=IDEMPOTENCY_TTL_SECONDS,
        )
        if not reclamado:
            return {"status": "duplicate_ignored", "order_id": orden.order_id}

        await self._redis.delete(key)

        with iniciar_span_openclaw("execution.telegram.confirm", job_id=orden.order_id) as span:
            span.set_attribute("openclaw.execution_mode", orden.modo)
            span.set_attribute("openclaw.monto_usd", orden.monto_usd)

            if orden.modo == "sandbox":
                logger.info(
                    "[SANDBOX] Orden simulada %s | prop=%s | $%.2f -> %s",
                    orden.order_id,
                    orden.propiedad_id,
                    orden.monto_usd,
                    orden.destino,
                )
                return {
                    "status": "simulated_sandbox",
                    "order_id": orden.order_id,
                    "propiedad_id": orden.propiedad_id,
                    "monto_usd": orden.monto_usd,
                    "destino": orden.destino,
                    "funds_moved": False,
                }

            # En modo live se registra para despacho auditado externo (sin retiro directo no firmado)
            return {
                "status": "queued_for_custody_signoff",
                "order_id": orden.order_id,
                "propiedad_id": orden.propiedad_id,
                "monto_usd": orden.monto_usd,
                "destino": orden.destino,
                "funds_moved": False,
            }


async def procesar_comando_telegram(
    *,
    payload: dict[str, Any],
    secret_header: str | None,
    guard: TelegramExecutionGuard,
) -> dict[str, Any]:
    if not _verificar_secret_telegram(secret_header):
        raise HTTPException(status_code=401, detail="Header X-Telegram-Bot-Api-Secret-Token inválido.")

    message = payload.get("message") or {}
    chat_id = str((message.get("chat") or {}).get("id") or "")
    text = str(message.get("text") or "").strip()

    if not chat_id or not _chat_autorizado(chat_id):
        raise HTTPException(status_code=403, detail="Chat no autorizado para comandos de ejecución.")

    partes = text.split()
    if not partes:
        return {"status": "ignored", "reason": "empty_message"}

    cmd = partes[0].lower()
    if cmd == "/buy":
        if len(partes) != 4:
            raise HTTPException(
                status_code=400,
                detail="Uso esperado: /buy <propiedad_id> <monto_usd> <destino>",
            )
        try:
            monto = float(partes[2])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="El monto_usd debe ser numérico.") from exc
        return await guard.solicitar_compra(
            chat_id=chat_id,
            propiedad_id=partes[1],
            monto_usd=monto,
            destino=partes[3],
        )

    if cmd == "/confirm":
        if len(partes) != 2:
            raise HTTPException(status_code=400, detail="Uso esperado: /confirm <token>")
        return await guard.confirmar_compra(chat_id=chat_id, token=partes[1])

    return {"status": "ignored", "command": cmd}
