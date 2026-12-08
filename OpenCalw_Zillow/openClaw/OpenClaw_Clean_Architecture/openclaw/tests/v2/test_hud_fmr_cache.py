"""Suite pytest sin red para `hud_fmr_cache.py`."""

from __future__ import annotations

import json
import httpx
import pytest
from pydantic import BaseModel

from app.v2.hud_fmr_cache import (
    HudFmrOracle,
    detectar_dormitorios,
    extraer_zip_code,
)


class FakeRedisFmr:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.ttls: dict[str, int] = {}

    async def get(self, key: str):
        return self.kv.get(key)

    async def set(self, key: str, value: str, ex: int | None = None):
        self.kv[key] = value
        if ex is not None:
            self.ttls[key] = ex
        return True


class DummyPropiedad(BaseModel):
    job_id: str = "job-fmr-1"
    ubicacion: str
    precio_usd: float
    ingreso_anual_estimado: float = 0.0
    descripcion_cruda: str = ""


def test_extraccion_zip_y_dormitorios():
    assert extraer_zip_code("1420 Oak St, Detroit, MI 48201") == "48201"
    assert extraer_zip_code("55 Pine Ave, Cleveland, OH 44102-1234") == "44102"
    assert extraer_zip_code("Sin codigo postal") is None

    assert detectar_dormitorios("Single family 3bd 2ba renovated") == 3
    assert detectar_dormitorios("Cozy 2 bedroom bungalow") == 2
    assert detectar_dormitorios("Sin mención de cuartos", default=3) == 3


@pytest.mark.asyncio
async def test_hud_api_cachea_en_redis_y_segunda_lectura_no_usa_red():
    redis = FakeRedisFmr()
    api_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal api_calls
        api_calls += 1
        assert request.headers["Authorization"] == "Bearer hud-token-test"
        return httpx.Response(
            200,
            json={
                "data": {
                    "basicdata": {
                        "Efficiency": 900,
                        "One-Bedroom": 1050,
                        "Two-Bedroom": 1300,
                        "Three-Bedroom": 1650,
                        "Four-Bedroom": 1900,
                    }
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        oracle = HudFmrOracle(redis, hud_api_token="hud-token-test", client=client)

        r1 = await oracle.consultar_fmr(
            ubicacion="100 Woodward Ave, Detroit, MI 48226",
            descripcion="3bd 1.5ba brick home",
        )
        r2 = await oracle.consultar_fmr(
            ubicacion="200 Woodward Ave, Detroit, MI 48226",
            descripcion="3 bed colonial",
        )

    assert api_calls == 1
    assert r1.source == "hud_api"
    assert r1.monthly_fmr_usd == 1650.0
    assert r1.annual_fmr_usd == 19800.0
    assert r2.source == "redis_cache"
    assert r2.annual_fmr_usd == 19800.0
    assert "openclaw:fmr:zip:48226" in redis.kv


@pytest.mark.asyncio
async def test_fallback_local_enriquece_propiedad_sin_renta_y_respeta_renta_existente():
    redis = FakeRedisFmr()
    oracle = HudFmrOracle(redis, hud_api_token="")

    prop_sin_renta = DummyPropiedad(
        ubicacion="1420 Oak St, Detroit, MI 48201",
        precio_usd=92000.0,
        ingreso_anual_estimado=0.0,
        descripcion_cruda="Great 3bd 2ba cashflow opportunity",
    )
    enriquecida, res1 = await oracle.enriquecer_propiedad(prop_sin_renta)
    assert res1.source == "local_baseline"
    assert enriquecida.ingreso_anual_estimado == 1710.0 * 12.0

    prop_con_renta = DummyPropiedad(
        ubicacion="1420 Oak St, Detroit, MI 48201",
        precio_usd=92000.0,
        ingreso_anual_estimado=18000.0,
    )
    intacta, res2 = await oracle.enriquecer_propiedad(prop_con_renta)
    assert res2.source == "portal_provided"
    assert intacta.ingreso_anual_estimado == 18000.0
