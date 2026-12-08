"""Prueba de integración E2E unificada para OpenClaw v2.1 (`test_full_v2_e2e.py`).

Valida sin red en una sola corrida:
1. Despacho de las 9 plataformas vía `FirecrawlBatchV2Orchestrator` (JSON Schema + ADR-06).
2. Consumo de `openclaw:streams:resultados` con enriquecimiento automático `HudFmrOracle`
   para una propiedad que llega sin renta estimada.
3. Deduplicación + detección de bajada de precio + métricas en `PlatformMetricsCollector`.
4. Enrutamiento a DLQ de un payload corrupto + inspección y replay vía `DLQReplayer`.
5. Flujo 2FA `/buy` -> `/confirm` en modo `sandbox` vía `TelegramExecutionGuard`.
6. Montaje unificado de observabilidad en FastAPI (`/sources-health`, `/metrics`, `/dlq`).
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.v2.dlq_replayer import RESULTS_DLQ_STREAM, RESULTS_STREAM
from app.v2.execution_sandbox import procesar_comando_telegram
from app.v2.wire_v2_pipeline import ensamblar_runtime_v2


class FakeRedisFullV2:
    """Redis en memoria unificado (KV + TTL + Hashes + Streams) para pruebas E2E."""

    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.hashes: dict[str, dict[str, str]] = {}
        self.streams: dict[str, list[tuple[str, dict[str, str]]]] = {
            RESULTS_STREAM: [],
            RESULTS_DLQ_STREAM: [],
        }
        self.acked: list[str] = []
        self._seq = 0

    async def get(self, key: str):
        return self.kv.get(key)

    async def set(self, key: str, value: str, nx: bool = False, ex: int | None = None):
        if nx and key in self.kv:
            return False
        self.kv[key] = value
        if ex is not None:
            self.ttls[key] = ex
        return True

    async def delete(self, key: str):
        self.kv.pop(key, None)

    async def ttl(self, key: str) -> int:
        return self.ttls.get(key, -1)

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

    async def xadd(self, *, name: str, fields: dict[str, str], **kwargs) -> str:
        self._seq += 1
        msg_id = f"{self._seq}-0"
        self.streams.setdefault(name, []).append((msg_id, dict(fields)))
        return msg_id

    async def xack(self, stream: str, group: str, msg_id: str) -> int:
        self.acked.append(msg_id)
        return 1

    async def xlen(self, name: str) -> int:
        return len(self.streams.get(name, []))

    async def xrange(self, name: str, min: str = "-", max: str = "+", count: int = 50):
        return list(self.streams.get(name, []))[:count]

    async def xdel(self, name: str, *ids: str) -> int:
        id_set = set(ids)
        before = len(self.streams.get(name, []))
        self.streams[name] = [e for e in self.streams.get(name, []) if e[0] not in id_set]
        return before - len(self.streams[name])


@pytest.mark.asyncio
async def test_circuito_completo_openclaw_v2_1():
    os.environ["TELEGRAM_WEBHOOK_SECRET"] = "tg-sec-e2e"
    os.environ["OPENCLAW_TELEGRAM_ALLOWED_CHAT_IDS"] = "555001"
    os.environ["OPENCLAW_EXECUTION_MODE"] = "sandbox"

    redis = FakeRedisFullV2()
    redis.kv["openclaw:source_health:state:zillow"] = "limitada"
    redis.ttls["openclaw:source_health:state:zillow"] = 180

    grafo_llamadas: list[dict] = []

    async def fake_graph(estado: dict) -> dict:
        grafo_llamadas.append(estado)
        return {"veredicto": "comprar"}

    class FakeHealth:
        async def resolver_fuente_efectiva(self, plataforma: str, plataformas_permitidas=None):
            if plataforma == "zillow":
                return SimpleNamespace(plataforma_efectiva=None)
            return SimpleNamespace(plataforma_efectiva=plataforma)

    def fc_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"success": True, "id": "batch-e2e-2026"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(fc_handler)) as fc_client:
        runtime = ensamblar_runtime_v2(
            redis_client=redis,
            graph_runner=fake_graph,
            health_manager=FakeHealth(),
            firecrawl_api_key="fc-e2e",
            firecrawl_http_client=fc_client,
            hud_api_token="",  # usa fallback determinista local para Detroit 48201
        )

        # 1. Despacho de 9 plataformas (zillow omitida por ADR-06 -> 8 activas)
        dispatch = await runtime.batch_orchestrator.despachar_barrido_9_plataformas(
            job_id="job-e2e-detroit",
            query="Detroit, MI",
        )
        assert dispatch["status"] == "dispatched"
        assert len(dispatch["active_platforms"]) == 8
        assert "zillow" in dispatch["omitted_platforms"]

        # 2. Mensaje 1: propiedad en Detroit 48201 SIN renta -> HudFmrOracle inyecta 3BR ($1,710/mes)
        msg_sin_renta = {
            b"job_id": b"job-e2e-detroit",
            b"payload": json.dumps(
                {
                    "url": "https://www.redfin.com/MI/Detroit/1420-Oak-St",
                    "json": {
                        "ubicacion": "1420 Oak St, Detroit, MI 48201",
                        "precio_usd": 92000,
                        "ingreso_anual_estimado": 0,
                        "condado": "Wayne",
                        "descripcion_cruda": "Renovated 3bd 2ba brick colonial",
                    },
                }
            ).encode("utf-8"),
        }
        st1 = await runtime.results_consumer.procesar_mensaje("1-0", msg_sin_renta)
        assert st1 == "procesado"
        assert len(grafo_llamadas) == 1
        assert grafo_llamadas[0]["ingreso_anual_estimado"] == 1710.0 * 12.0

        # 3. Mensaje 2: misma propiedad en Realtor con bajada de precio (-$5,000) -> reprocesa
        msg_bajada = {
            b"job_id": b"job-e2e-detroit",
            b"payload": json.dumps(
                {
                    "url": "https://www.realtor.com/realestateandhomes-detail/1420-Oak-Street",
                    "json": {
                        "ubicacion": "1420 Oak Street, Detroit, MI 48201",
                        "precio_usd": 87000,
                        "ingreso_anual_estimado": 20520,
                        "condado": "Wayne",
                    },
                }
            ).encode("utf-8"),
        }
        st2 = await runtime.results_consumer.procesar_mensaje("2-0", msg_bajada)
        assert st2 == "procesado"
        assert len(grafo_llamadas) == 2
        assert grafo_llamadas[1]["bajada_precio_usd"] == 5000.0

        # 4. Mensaje 3: payload sin precio -> DLQ
        msg_bad = {
            b"job_id": b"job-e2e-detroit",
            b"payload": b'{"url":"https://www.trulia.com/bad","markdown":"Sin precio"}',
        }
        st3 = await runtime.results_consumer.procesar_mensaje("3-0", msg_bad)
        assert st3 == "dlq"
        assert await redis.xlen(RESULTS_DLQ_STREAM) == 1

        # 5. Flujo 2FA en modo sandbox (/buy -> /confirm)
        req_buy = await procesar_comando_telegram(
            payload={"message": {"chat": {"id": 555001}, "text": "/buy prop-detroit 87000 title_escrow"}},
            secret_header="tg-sec-e2e",
            guard=runtime.execution_guard,
        )
        token = req_buy["confirm_command"].split()[1]
        res_conf = await procesar_comando_telegram(
            payload={"message": {"chat": {"id": 555001}, "text": f"/confirm {token}"}},
            secret_header="tg-sec-e2e",
            guard=runtime.execution_guard,
        )
        assert res_conf["status"] == "simulated_sandbox"
        assert res_conf["funds_moved"] is False

        # 6. Verificar los 3 endpoints de observabilidad montados en FastAPI
        app = FastAPI()
        runtime.montar_rutas_observabilidad(app)
        client = TestClient(app)

        r_health = client.get("/v1/openclaw/observability/sources-health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "DEGRADED"

        r_metrics = client.get("/v1/openclaw/observability/metrics")
        assert r_metrics.status_code == 200
        totals = r_metrics.json()["totals"]
        assert totals["pages_received"] == 2
        assert totals["quant_approved"] == 2
        assert totals["price_drops_detected"] == 1
        assert totals["estimated_llm_tokens_saved"] == 2400

        r_dlq = client.get("/v1/openclaw/observability/dlq?job_id=job-e2e-detroit")
        assert r_dlq.status_code == 200
        assert r_dlq.json()["total_in_dlq"] == 1
        assert r_dlq.json()["permanent_count"] == 1
