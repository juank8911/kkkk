"""Webhook firmado para recepción de eventos Firecrawl v2."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Query, Request

try:
    from app.core.redis_client import redis_client
except ImportError:  # pragma: no cover - fallback cuando se ejecuta fuera de OpenClaw_Clean_Architecture/openclaw
    redis_client: Any = None

logger = logging.getLogger("OpenClaw.FirecrawlWebhook")
router = APIRouter(prefix="/v1/openclaw/webhooks", tags=["Webhooks"])

INGEST_RESULTS_STREAM = "openclaw:streams:resultados"
STREAM_MAXLEN = 10_000


def _verificar_firma_firecrawl(raw_body: bytes, signature_header: str | None) -> bool:
    secret = os.getenv("FIRECRAWL_WEBHOOK_SECRET", "")
    if not secret or not signature_header:
        return False
    expected = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    provided = signature_header.replace("sha256=", "").strip()
    return hmac.compare_digest(expected, provided)


def _resolver_redis(request: Request) -> Any:
    if redis_client is not None:
        return redis_client
    state_redis = getattr(getattr(request, "app", None), "state", None)
    conn = getattr(state_redis, "redis", None)
    if conn is not None:
        return conn
    raise HTTPException(
        status_code=503,
        detail="Cliente Redis no inicializado. Ejecuta desde la raíz `openclaw/` o monta `app.state.redis`.",
    )


@router.post("/firecrawl")
async def recibir_evento_firecrawl(
    request: Request,
    job_id: str = Query(..., min_length=1),
    x_firecrawl_signature: str | None = Header(default=None, alias="X-Firecrawl-Signature"),
) -> dict[str, str]:
    raw_body = await request.body()
    if not _verificar_firma_firecrawl(raw_body, x_firecrawl_signature):
        raise HTTPException(status_code=401, detail="Firma X-Firecrawl-Signature inválida.")

    evento = json.loads(raw_body.decode("utf-8"))
    tipo = evento.get("type", "unknown")

    if tipo == "batch_scrape.page":
        conn = _resolver_redis(request)
        await conn.xadd(
            name=INGEST_RESULTS_STREAM,
            fields={"job_id": job_id, "payload": json.dumps(evento.get("data", {}))},
            maxlen=STREAM_MAXLEN,
            approximate=True,
        )
        logger.info("Página recibida por webhook para job %s", job_id)

    return {"status": "accepted", "event": tipo}
