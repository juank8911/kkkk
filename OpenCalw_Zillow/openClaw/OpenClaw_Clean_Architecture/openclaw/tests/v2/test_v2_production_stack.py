"""Suite pytest sin red para las 3 mejoras de producción OpenClaw v2.2:
1. `property_repository.py` (historial de precios + caídas acumuladas + auditoría `/buy`).
2. `main_v2.py` (FastAPI `lifespan`, `/healthz`, `/panel`, observabilidad y webhook 2FA).
3. `panel_v2.html` (contrato de endpoints de observabilidad y DLQ).
"""

from __future__ import annotations

import os
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from app.v2.property_repository import InMemoryPropertyRepository
from app.v2.main_v2 import crear_app_v2


class FakeRedisServer:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.hashes: dict[str, dict[str, str]] = {}
        self.streams: dict[str, list] = {}

    async def ping(self) -> bool:
        return True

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

    async def hgetall(self, name: str):
        return dict(self.hashes.get(name, {}))

    async def xlen(self, name: str) -> int:
        return len(self.streams.get(name, []))

    async def xrange(self, name: str, min: str = "-", max: str = "+", count: int = 50):
        return list(self.streams.get(name, []))[:count]


@pytest.mark.asyncio
async def test_repositorio_detecta_caidas_acumuladas_y_guarda_veredicto():
    repo = InMemoryPropertyRepository()

    r1 = await repo.upsert_propiedad_y_registrar_precio(
        fingerprint="fp-detroit-1",
        ubicacion="1420 Oak St, Detroit, MI 48201",
        precio_usd=100_000.0,
        plataforma="zillow",
        condado="Wayne",
    )
    assert r1.es_nueva is True
    assert r1.caida_acumulada_usd == 0.0

    # Semana 2: baja $6,000 en Redfin
    r2 = await repo.upsert_propiedad_y_registrar_precio(
        fingerprint="fp-detroit-1",
        ubicacion="1420 Oak St, Detroit, MI 48201",
        precio_usd=94_000.0,
        plataforma="redfin",
    )
    assert r2.delta_vs_anterior_usd == -6_000.0
    assert r2.caida_acumulada_usd == 6_000.0

    # Semana 4: baja otros $4,000 en Realtor -> caída acumulada $10,000 (10%)
    r3 = await repo.upsert_propiedad_y_registrar_precio(
        fingerprint="fp-detroit-1",
        ubicacion="1420 Oak St, Detroit, MI 48201",
        precio_usd=90_000.0,
        plataforma="realtor",
    )
    assert r3.caida_acumulada_usd == 10_000.0
    assert r3.caida_acumulada_pct == 10.0
    assert r3.precio_minimo_usd == 90_000.0

    ok = await repo.registrar_veredicto_langgraph(
        fingerprint="fp-detroit-1",
        veredicto="comprar",
        cap_rate_estimado=0.115,
        dscr_estimado=1.42,
    )
    assert ok is True

    hist = await repo.obtener_historial_precios("fp-detroit-1")
    assert hist is not None
    assert hist["veredicto_langgraph"] == "comprar"
    assert len(hist["history"]) == 3


def test_main_v2_lifespan_endpoints_panel_y_auditoria_2fa():
    os.environ["TELEGRAM_WEBHOOK_SECRET"] = "sec-prod-test"
    os.environ["OPENCLAW_TELEGRAM_ALLOWED_CHAT_IDS"] = "777001"
    os.environ["OPENCLAW_EXECUTION_MODE"] = "sandbox"

    redis = FakeRedisServer()
    repo = InMemoryPropertyRepository()
    app = crear_app_v2(
        redis_client=redis,
        property_repo=repo,
        enable_background_worker=False,
    )

    with TestClient(app) as client:
        r_healthz = client.get("/healthz")
        assert r_healthz.status_code == 200
        assert r_healthz.json()["redis_connected"] is True

        r_panel = client.get("/panel")
        assert r_panel.status_code == 200
        assert "/v1/openclaw/observability/sources-health" in r_panel.text
        assert "/v1/openclaw/observability/metrics" in r_panel.text
        assert "/v1/openclaw/observability/dlq/replay" in r_panel.text

        assert client.get("/v1/openclaw/observability/sources-health").status_code == 200
        assert client.get("/v1/openclaw/observability/metrics").status_code == 200
        assert client.get("/v1/openclaw/observability/dlq").status_code == 200

        # Flujo 2FA /buy -> /confirm queda registrado en auditoría PostgreSQL/Repo
        r_buy = client.post(
            "/v1/webhook/telegram-comando",
            headers={"X-Telegram-Bot-Api-Secret-Token": "sec-prod-test"},
            json={"message": {"chat": {"id": 777001}, "text": "/buy prop-88 89000 title_escrow"}},
        )
        assert r_buy.status_code == 200
        token = r_buy.json()["confirm_command"].split()[1]

        r_conf = client.post(
            "/v1/webhook/telegram-comando",
            headers={"X-Telegram-Bot-Api-Secret-Token": "sec-prod-test"},
            json={"message": {"chat": {"id": 777001}, "text": f"/confirm {token}"}},
        )
        assert r_conf.status_code == 200
        assert r_conf.json()["status"] == "simulated_sandbox"

        r_audit = client.get("/v1/openclaw/execution/audit")
        assert r_audit.status_code == 200
        assert r_audit.json()["count"] == 1
        assert r_audit.json()["items"][0]["propiedad_id"] == "prop-88"
