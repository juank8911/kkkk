"""Suite pytest sin red para `platform_metrics.py`."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.v2.platform_metrics import (
    CATALOGO_9_PLATAFORMAS,
    PlatformMetricsCollector,
    crear_router_platform_metrics,
)


class FakeRedisHashes:
    def __init__(self) -> None:
        self.hashes: dict[str, dict[str, str]] = {}

    async def hincrby(self, name: str, key: str, amount: int = 1) -> int:
        bucket = self.hashes.setdefault(name, {})
        val = int(float(bucket.get(key, "0"))) + int(amount)
        bucket[key] = str(val)
        return val

    async def hincrbyfloat(self, name: str, key: str, amount: float = 1.0) -> float:
        bucket = self.hashes.setdefault(name, {})
        val = float(bucket.get(key, "0")) + float(amount)
        bucket[key] = str(val)
        return val

    async def hgetall(self, name: str) -> dict[str, str]:
        return dict(self.hashes.get(name, {}))


@pytest.mark.asyncio
async def test_collector_calcula_kpis_y_ahorro_de_tokens_por_plataforma():
    redis = FakeRedisHashes()
    collector = PlatformMetricsCollector(redis)

    await collector.registrar_evento(
        plataforma="zillow",
        fuente_extraccion="json_schema",
        aprobada_grafo=True,
        latency_ms=420.0,
        firecrawl_credits=1.0,
    )
    await collector.registrar_evento(
        plataforma="zillow",
        fuente_extraccion="json_schema",
        es_duplicado=True,
        latency_ms=180.0,
        firecrawl_credits=1.0,
    )
    await collector.registrar_evento(
        plataforma="redfin",
        fuente_extraccion="markdown_fallback",
        bajada_precio=True,
        aprobada_grafo=True,
        latency_ms=600.0,
        firecrawl_credits=1.5,
    )

    zillow = await collector.obtener_resumen_plataforma("zillow")
    assert zillow["pages_received"] == 2
    assert zillow["json_schema_rate_pct"] == 100.0
    assert zillow["avg_latency_ms"] == 300.0
    assert zillow["duplicates_skipped"] == 1
    assert zillow["estimated_llm_tokens_saved"] == (2 * 1_200) + 800

    resumen = await collector.obtener_resumen_global()
    assert len(resumen["platforms"]) == len(CATALOGO_9_PLATAFORMAS) == 9
    assert resumen["totals"]["pages_received"] == 3
    assert resumen["totals"]["quant_approved"] == 2
    assert resumen["totals"]["price_drops_detected"] == 1
    assert resumen["totals"]["firecrawl_credits_est"] == 3.5


def test_endpoint_observability_metrics_responde_200():
    redis = FakeRedisHashes()
    collector = PlatformMetricsCollector(redis)
    app = FastAPI()
    app.include_router(crear_router_platform_metrics(collector))
    client = TestClient(app)

    resp = client.get("/v1/openclaw/observability/metrics")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["platforms"]) == 9
    assert body["totals"]["pages_received"] == 0
