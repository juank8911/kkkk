import hashlib
import hmac
import json
import logging
import os

from fastapi import APIRouter, Header, HTTPException, Query, Request

from app.core.redis_client import redis_client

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
        await redis_client.xadd(
            name=INGEST_RESULTS_STREAM,
            fields={"job_id": job_id, "payload": json.dumps(evento.get("data", {}))},
            maxlen=STREAM_MAXLEN,
            approximate=True,
        )
        logger.info("Página recibida por webhook para job %s", job_id)

    return {"status": "accepted", "event": tipo}
