"""Suite pytest sin red para FirecrawlBatchAdapter, webhook HMAC y OpenTelemetry."""

from __future__ import annotations

import hashlib
import hmac
import json
from unittest.mock import patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes.firecrawl_webhook import (
    INGEST_RESULTS_STREAM,
    STREAM_MAXLEN,
    _verificar_firma_firecrawl,
    router as webhook_router,
)
from app.core.otel_tracing import (
    extraer_contexto_de_stream,
    iniciar_span_openclaw,
    inyectar_contexto_en_stream,
)
from app.services.firecrawl_batch_adapter import FIRECRAWL_BATCH_URL, FirecrawlBatchAdapter


class FakeRedisStream:
    def __init__(self) -> None:
        self.entries: list[dict] = []

    async def xadd(
        self,
        *,
        name: str,
        fields: dict,
        maxlen: int | None = None,
        approximate: bool = False,
    ) -> str:
        self.entries.append(
            {
                "name": name,
                "fields": fields,
                "maxlen": maxlen,
                "approximate": approximate,
            }
        )
        return "1700000000000-0"


@pytest.mark.asyncio
async def test_firecrawl_batch_adapter_envia_payload_v2_optimizado():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"success": True, "id": "batch-999"})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        adapter = FirecrawlBatchAdapter(
            api_key="fc-test-key",
            webhook_url="https://api.jeikeisolutions.com/v1/openclaw/webhooks/firecrawl",
            client=client,
        )
        urls = [
            "https://www.zillow.com/homes/detroit-mi_rb/",
            "https://www.redfin.com/city/5665/MI/Detroit",
        ]
        res = await adapter.iniciar_lote_plataformas(
            job_id="job-detroit-01",
            urls=urls,
            max_concurrency=4,
            max_age_ms=3_600_000,
        )

    assert res["id"] == "batch-999"
    assert captured["url"] == FIRECRAWL_BATCH_URL
    assert captured["auth"] == "Bearer fc-test-key"
    assert captured["body"]["proxy"] == "auto"
    assert captured["body"]["maxAge"] == 3_600_000
    assert captured["body"]["checkPromptInjection"] is True
    assert captured["body"]["maxConcurrency"] == 4
    assert captured["body"]["webhook"]["url"].endswith("?job_id=job-detroit-01")


def test_verificar_firma_hmac_valida_y_rechaza_manipulacion(monkeypatch):
    secret = "super-secret-openclaw"
    monkeypatch.setenv("FIRECRAWL_WEBHOOK_SECRET", secret)
    body = b'{"type":"batch_scrape.page","data":{"markdown":"# Casa"}}'
    firma_valida = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()

    assert _verificar_firma_firecrawl(body, f"sha256={firma_valida}") is True
    assert _verificar_firma_firecrawl(body, firma_valida) is True
    assert _verificar_firma_firecrawl(body, "sha256=firma-invalida") is False
    assert _verificar_firma_firecrawl(body, None) is False


def test_webhook_rechaza_401_sin_firma_y_encola_con_maxlen_si_es_valido(monkeypatch):
    secret = "whsec-openclaw-test"
    monkeypatch.setenv("FIRECRAWL_WEBHOOK_SECRET", secret)

    app = FastAPI()
    app.include_router(webhook_router)
    client = TestClient(app)
    fake_redis = FakeRedisStream()

    payload = {
        "type": "batch_scrape.page",
        "data": {"url": "https://www.realtor.com/123", "markdown": "3bd 2ba $89,000"},
    }
    raw_body = json.dumps(payload).encode("utf-8")
    sig = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()

    with patch("app.api.routes.firecrawl_webhook.redis_client", fake_redis):
        # 1. Rechazo 401 con firma errónea
        r_bad = client.post(
            "/v1/openclaw/webhooks/firecrawl?job_id=job-77",
            content=raw_body,
            headers={"X-Firecrawl-Signature": "sha256=invalida"},
        )
        assert r_bad.status_code == 401
        assert len(fake_redis.entries) == 0

        # 2. Aceptación 200 y publicación acotada en Redis Streams
        r_ok = client.post(
            "/v1/openclaw/webhooks/firecrawl?job_id=job-77",
            content=raw_body,
            headers={"X-Firecrawl-Signature": f"sha256={sig}"},
        )
        assert r_ok.status_code == 200
        assert r_ok.json() == {"status": "accepted", "event": "batch_scrape.page"}

    assert len(fake_redis.entries) == 1
    entry = fake_redis.entries[0]
    assert entry["name"] == INGEST_RESULTS_STREAM
    assert entry["maxlen"] == STREAM_MAXLEN
    assert entry["approximate"] is True
    assert entry["fields"]["job_id"] == "job-77"


def test_otel_helpers_operan_sin_fallar_con_o_sin_sdk():
    enriched = inyectar_contexto_en_stream({"job_id": "job-otel-1"})
    assert enriched["job_id"] == "job-otel-1"

    _ = extraer_contexto_de_stream({b"job_id": b"job-otel-1"})

    with iniciar_span_openclaw("test.stage", job_id="job-otel-1", plataforma="zillow") as span:
        span.set_attribute("custom.ok", True)
