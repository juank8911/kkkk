"""Suite pytest sin red para OpenClawPipelineBridge y AsyncTelegramNotifier."""

from __future__ import annotations

import json
import httpx
import pytest

try:
    from app.workers.results_stream_worker import PropiedadNormalizadaV2
except ImportError:
    from app.v2.results_stream_worker import PropiedadNormalizadaV2  # type: ignore[no-redef]

try:
    from app.orchestrator.pipeline_bridge import (
        AsyncTelegramNotifier,
        FIRECRAWL_PROPERTY_JSON_SCHEMA,
        OpenClawPipelineBridge,
        generar_fingerprint_propiedad,
    )
except ImportError:
    from app.v2.pipeline_bridge import (  # type: ignore[no-redef]
        AsyncTelegramNotifier,
        FIRECRAWL_PROPERTY_JSON_SCHEMA,
        OpenClawPipelineBridge,
        generar_fingerprint_propiedad,
    )


class FakeRedisKV:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    async def get(self, key: str):
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None):
        self.store[key] = value
        return True


def test_fingerprint_unifica_abreviaturas_entre_plataformas():
    fp1 = generar_fingerprint_propiedad("1420 Oak Street, Detroit, MI 48201", "Wayne")
    fp2 = generar_fingerprint_propiedad("1420 Oak St., Detroit, MI 48201", "wayne")
    assert fp1 == fp2
    assert "precio_usd" in FIRECRAWL_PROPERTY_JSON_SCHEMA["properties"]


@pytest.mark.asyncio
async def test_deduplica_mismo_precio_y_reprocesa_si_hay_bajada_de_precio():
    redis = FakeRedisKV()
    llamadas_grafo: list[dict] = []

    async def fake_graph(estado: dict) -> dict:
        llamadas_grafo.append(estado)
        return {"veredicto": "comprar"}

    sent_messages: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent_messages.append(body["text"])
        return httpx.Response(200, json={"ok": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        notifier = AsyncTelegramNotifier("token-test", "chat-123", client=client)
        bridge = OpenClawPipelineBridge(redis, fake_graph, notifier=notifier)

        prop_zillow = PropiedadNormalizadaV2(
            job_id="job-1",
            id_plataforma_origen="https://www.zillow.com/1",
            ubicacion="1420 Oak Street, Detroit, MI",
            precio_usd=90_000.0,
            ingreso_anual_estimado=18_000.0,
            condado="Wayne",
        )
        prop_redfin_igual = prop_zillow.model_copy(
            update={
                "id_plataforma_origen": "https://www.redfin.com/1",
                "ubicacion": "1420 Oak St, Detroit, MI",
            }
        )
        prop_realtor_bajada = prop_redfin_igual.model_copy(
            update={
                "id_plataforma_origen": "https://www.realtor.com/1",
                "precio_usd": 82_000.0,
            }
        )

        ev1 = await bridge.procesar_propiedad(prop_zillow)
        ev2 = await bridge.procesar_propiedad(prop_redfin_igual)
        ev3 = await bridge.procesar_propiedad(prop_realtor_bajada)

    assert ev1.aprobada_para_grafo is True
    assert ev2.es_duplicado is True
    assert ev2.aprobada_para_grafo is False
    assert ev3.es_duplicado is False
    assert ev3.bajada_precio_usd == 8_000.0
    assert len(llamadas_grafo) == 2
    assert len(sent_messages) == 2
    assert "-$8,000" in sent_messages[1]


@pytest.mark.asyncio
async def test_compuerta_cuantitativa_descarta_bajo_rendimiento_sin_llamar_grafo():
    redis = FakeRedisKV()
    llamadas_grafo: list[dict] = []

    async def fake_graph(estado: dict) -> dict:
        llamadas_grafo.append(estado)
        return {"veredicto": "comprar"}

    bridge = OpenClawPipelineBridge(redis, fake_graph)
    prop_mala = PropiedadNormalizadaV2(
        job_id="job-2",
        id_plataforma_origen="https://www.trulia.com/99",
        ubicacion="880 Maple Ave, Detroit, MI",
        precio_usd=145_000.0,
        ingreso_anual_estimado=10_800.0,  # $900/mes -> 0.62% (< 0.9%)
        condado="Wayne",
    )

    ev = await bridge.procesar_propiedad(prop_mala)
    assert ev.aprobada_para_grafo is False
    assert "Regla 1%" in ev.motivo
    assert len(llamadas_grafo) == 0
