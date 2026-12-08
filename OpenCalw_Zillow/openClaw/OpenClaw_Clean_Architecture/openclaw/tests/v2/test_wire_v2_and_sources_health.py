"""Suite pytest sin red para `sources_health_router.py` y `wire_v2_pipeline.py`."""

from __future__ import annotations

import json
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.v2.sources_health_router import (
    CATALOGO_9_PLATAFORMAS_ORDEN,
    consultar_salud_9_plataformas,
    crear_router_sources_health,
)
from app.v2.wire_v2_pipeline import ensamblar_runtime_v2


class FakeRedisRuntime:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.acked: list[str] = []

    async def get(self, key: str):
        return self.kv.get(key)

    async def set(self, key: str, value: str, nx: bool = False, ex: int | None = None):
        if nx and key in self.kv:
            return False
        self.kv[key] = value
        if ex is not None:
            self.ttls[key] = ex
        return True

    async def ttl(self, key: str) -> int:
        return self.ttls.get(key, -1)

    async def xack(self, stream, group, msg_id):
        self.acked.append(msg_id)
        return 1

    async def xadd(self, **kwargs):
        return "1-0"


@pytest.mark.asyncio
async def test_sources_health_reporta_9_plataformas_y_estado_degraded():
    redis = FakeRedisRuntime()
    redis.kv["openclaw:source_health:state:zillow"] = "bloqueada"
    redis.ttls["openclaw:source_health:state:zillow"] = 640
    redis.kv["openclaw:source_health:state:realtor"] = "limitada"
    redis.ttls["openclaw:source_health:state:realtor"] = 120

    resumen = await consultar_salud_9_plataformas(redis)
    assert resumen["status"] == "DEGRADED"
    assert resumen["total_platforms"] == 9
    assert resumen["available_count"] == 7

    por_nombre = {s["plataforma"]: s for s in resumen["sources"]}
    assert set(por_nombre.keys()) == set(CATALOGO_9_PLATAFORMAS_ORDEN)
    assert por_nombre["zillow"]["estado"] == "bloqueada"
    assert por_nombre["zillow"]["cooldown_restante_seg"] == 640
    assert por_nombre["realtor"]["estado"] == "limitada"
    assert por_nombre["redfin"]["estado"] == "disponible"


def test_endpoint_sources_health_responde_200():
    redis = FakeRedisRuntime()
    app = FastAPI()
    app.include_router(crear_router_sources_health(redis))
    client = TestClient(app)

    resp = client.get("/v1/openclaw/observability/sources-health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "OK"
    assert data["available_count"] == 9
    assert data["total_platforms"] == 9


@pytest.mark.asyncio
async def test_wire_v2_conecta_consumidor_con_bridge_y_grafo():
    redis = FakeRedisRuntime()
    invocaciones_grafo: list[dict] = []

    async def fake_graph(estado: dict) -> dict:
        invocaciones_grafo.append(estado)
        return {"veredicto": "comprar"}

    runtime = ensamblar_runtime_v2(
        redis_client=redis,
        graph_runner=fake_graph,
        firecrawl_api_key="fc-test",
    )

    # Simula un mensaje directo del stream `openclaw:streams:resultados`
    msg_fields = {
        b"job_id": b"job-e2e-99",
        b"payload": json.dumps(
            {
                "url": "https://www.redfin.com/MI/Detroit/101-Oak",
                "json": {
                    "ubicacion": "101 Oak St, Detroit, MI 48201",
                    "precio_usd": 88000,
                    "ingreso_anual_estimado": 16800,
                    "condado": "Wayne",
                },
            }
        ).encode("utf-8"),
    }

    estado = await runtime.results_consumer.procesar_mensaje("10-0", msg_fields)
    assert estado == "procesado"
    assert redis.acked == ["10-0"]
    assert len(invocaciones_grafo) == 1
    assert invocaciones_grafo[0]["precio_usd"] == 88000.0
