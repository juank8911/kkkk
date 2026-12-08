"""Suite pytest sin red para OpenClaw v2.2 (`property_repository.py`, `main_v2.py`, `panel_v2.html`)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.v2.main_v2 import crear_app_v2
from app.v2.property_repository import AsyncPropertyRepository


class FakeRedisMainV2:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.hashes: dict[str, dict[str, str]] = {}
        self.streams: dict[str, list[tuple[str, dict[str, str]]]] = {
            "openclaw:streams:resultados": [],
            "openclaw:streams:resultados:dlq": [],
        }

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

    async def xlen(self, name: str) -> int:
        return len(self.streams.get(name, []))

    async def xrange(self, name: str, min: str = "-", max: str = "+", count: int = 50):
        return list(self.streams.get(name, []))[:count]

    async def xadd(self, *, name: str, fields: dict[str, str], **kwargs) -> str:
        self.streams.setdefault(name, []).append(("1-0", dict(fields)))
        return "1-0"

    async def xdel(self, name: str, *ids: str) -> int:
        return 0

    async def xack(self, stream: str, group: str, msg_id: str) -> int:
        return 1


@pytest.mark.asyncio
async def test_property_repository_registra_caida_acumulada_y_auditoria(tmp_path: Path):
    pytest.importorskip("aiosqlite")
    db_file = tmp_path / "openclaw_test.db"
    repo = AsyncPropertyRepository.from_database_url(f"sqlite+aiosqlite:///{db_file}")
    await repo.inicializar_esquema()

    try:
        r1 = await repo.registrar_propiedad_y_precio(
            fingerprint="fp-detroit-1",
            job_id="job-1",
            ubicacion="1420 Oak St, Detroit, MI 48201",
            precio_usd=100_000.0,
            ingreso_anual_estimado=20_520.0,
            condado="Wayne",
            plataforma="zillow",
        )
        assert r1["es_nueva"] is True
        assert r1["bajada_acumulada_usd"] == 0.0

        # Semana 2: baja $6,000
        r2 = await repo.registrar_propiedad_y_precio(
            fingerprint="fp-detroit-1",
            job_id="job-2",
            ubicacion="1420 Oak St, Detroit, MI 48201",
            precio_usd=94_000.0,
            plataforma="redfin",
        )
        # Semana 3: baja otros $4,000 -> caída acumulada $10,000 (10%)
        r3 = await repo.registrar_propiedad_y_precio(
            fingerprint="fp-detroit-1",
            job_id="job-3",
            ubicacion="1420 Oak St, Detroit, MI 48201",
            precio_usd=90_000.0,
            plataforma="realtor",
        )
        assert r2["bajada_reciente_usd"] == 6_000.0
        assert r3["bajada_acumulada_usd"] == 10_000.0
        assert r3["bajada_acumulada_pct"] == 10.0

        historial = await repo.obtener_historial_precios("fp-detroit-1")
        assert len(historial) == 3
        assert [h["precio_usd"] for h in historial] == [100_000.0, 94_000.0, 90_000.0]

        verdict_id = await repo.registrar_veredicto(
            fingerprint="fp-detroit-1",
            job_id="job-3",
            veredicto="comprar",
            cap_rate_estimado=0.13,
            dscr_estimado=1.65,
        )
        assert verdict_id > 0

        audit_id = await repo.registrar_auditoria_ejecucion(
            order_id="ord-detroit-1",
            propiedad_id="fp-detroit-1",
            chat_id="555001",
            monto_usd=90_000.0,
            destino="title_escrow",
            modo="sandbox",
            estado="simulated_sandbox",
            funds_moved=False,
        )
        assert audit_id > 0

        caidas = await repo.listar_mayores_caidas(limit=5)
        assert len(caidas) == 1
        assert caidas[0]["caida_acumulada_usd"] == 10_000.0
    finally:
        await repo.cerrar()


def test_main_v2_monta_observabilidad_panel_y_telegram_sandbox(tmp_path: Path):
    os.environ["TELEGRAM_WEBHOOK_SECRET"] = "sec-main-v2"
    os.environ["OPENCLAW_TELEGRAM_ALLOWED_CHAT_IDS"] = "777001"
    os.environ["OPENCLAW_EXECUTION_MODE"] = "sandbox"

    panel_file = Path("panel_v2.html")
    assert panel_file.exists(), "panel_v2.html debe existir junto a main_v2.py"

    redis = FakeRedisMainV2()
    app = crear_app_v2(
        redis_client=redis,
        repository=None,
        start_background_worker=False,
        panel_path=panel_file,
    )

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/v1/openclaw/observability/sources-health").status_code == 200
        assert client.get("/v1/openclaw/observability/metrics").status_code == 200
        assert client.get("/v1/openclaw/observability/dlq").status_code == 200
        assert client.get("/v1/openclaw/observability/price-drops").status_code == 200

        panel_resp = client.get("/panel")
        assert panel_resp.status_code == 200
        assert "/v1/openclaw/observability/sources-health" in panel_resp.text
        assert "/v1/openclaw/observability/dlq/replay" in panel_resp.text

        buy_resp = client.post(
            "/v1/webhook/telegram-comando",
            headers={"X-Telegram-Bot-Api-Secret-Token": "sec-main-v2"},
            json={"message": {"chat": {"id": 777001}, "text": "/buy fp-1 85000 title_escrow"}},
        )
        assert buy_resp.status_code == 200
        token = buy_resp.json()["confirm_command"].split()[1]

        conf_resp = client.post(
            "/v1/webhook/telegram-comando",
            headers={"X-Telegram-Bot-Api-Secret-Token": "sec-main-v2"},
            json={"message": {"chat": {"id": 777001}, "text": f"/confirm {token}"}},
        )
        assert conf_resp.status_code == 200
        assert conf_resp.json()["status"] == "simulated_sandbox"
        assert conf_resp.json()["funds_moved"] is False
