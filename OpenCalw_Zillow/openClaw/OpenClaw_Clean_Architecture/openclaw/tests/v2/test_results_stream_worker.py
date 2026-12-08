"""Suite pytest sin red para ResultsStreamConsumer (`openclaw:streams:resultados`)."""

from __future__ import annotations

import json
import pytest

try:
    from app.workers.results_stream_worker import (
        PropiedadNormalizadaV2,
        RESULTS_DLQ_STREAM,
        RESULTS_STREAM,
        ResultsStreamConsumer,
        normalizar_payload_firecrawl,
    )
except ImportError:
    from app.v2.results_stream_worker import (  # type: ignore[no-redef]
        PropiedadNormalizadaV2,
        RESULTS_DLQ_STREAM,
        RESULTS_STREAM,
        ResultsStreamConsumer,
        normalizar_payload_firecrawl,
    )


class FakeRedisConsumer:
    def __init__(self, pending: list, fresh: list) -> None:
        self.pending = list(pending)
        self.fresh = list(fresh)
        self.cursors_requested: list[str] = []
        self.acked: list[str] = []
        self.dlq_entries: list[dict] = []

    async def xgroup_create(self, *args, **kwargs):
        return True

    async def xreadgroup(self, *, groupname, consumername, streams, count=10, block=None):
        cursor = next(iter(streams.values()))
        self.cursors_requested.append(cursor)
        if cursor == "0":
            batch = self.pending[:count]
            self.pending = self.pending[count:]
            return [(RESULTS_STREAM, batch)] if batch else []
        batch = self.fresh[:count]
        self.fresh = self.fresh[count:]
        return [(RESULTS_STREAM, batch)] if batch else []

    async def xack(self, stream, group, msg_id):
        self.acked.append(msg_id)
        return 1

    async def xadd(self, *, name, fields, maxlen=None, approximate=False):
        self.dlq_entries.append(
            {"name": name, "fields": fields, "maxlen": maxlen, "approximate": approximate}
        )
        return "dlq-1-0"


def test_normalizar_prioriza_json_estructurado_y_usa_fallback_markdown():
    prop_json = normalizar_payload_firecrawl(
        "job-1",
        {
            "url": "https://www.zillow.com/homedetails/123",
            "json": {
                "ubicacion": "1420 Oak St, Detroit, MI 48201",
                "precio_usd": 89500,
                "ingreso_anual_estimado": 15600,
                "condado": "Wayne",
            },
        },
    )
    assert prop_json.fuente_extraccion == "json_schema"
    assert prop_json.precio_usd == 89500.0
    assert prop_json.condado == "Wayne"

    prop_md = normalizar_payload_firecrawl(
        "job-2",
        {
            "url": "https://www.redfin.com/MI/Detroit/55-Pine",
            "metadata": {"title": "55 Pine Ave, Detroit, MI"},
            "markdown": "Listing price $112,000. Est. Rent $1,350/mo. https://img.example.com/1.jpg",
        },
    )
    assert prop_md.fuente_extraccion == "markdown_fallback"
    assert prop_md.precio_usd == 112000.0
    assert prop_md.ingreso_anual_estimado == 16200.0
    assert prop_md.imagenes == ["https://img.example.com/1.jpg"]


@pytest.mark.asyncio
async def test_drena_pendientes_antes_de_nuevos_y_prefiltra_precio():
    pending_msg = (
        b"1-0",
        {
            b"job_id": b"job-pend",
            b"payload": json.dumps(
                {
                    "url": "https://www.realtor.com/a",
                    "json": {"ubicacion": "10 Main St", "precio_usd": 95000},
                }
            ).encode("utf-8"),
        },
    )
    fresh_expensive = (
        b"2-0",
        {
            b"job_id": b"job-high",
            b"payload": json.dumps(
                {
                    "url": "https://www.zillow.com/b",
                    "json": {"ubicacion": "99 Mansion Rd", "precio_usd": 420000},
                }
            ).encode("utf-8"),
        },
    )

    redis = FakeRedisConsumer(pending=[pending_msg], fresh=[fresh_expensive])
    recibidas: list[PropiedadNormalizadaV2] = []

    async def on_prop(p: PropiedadNormalizadaV2) -> None:
        recibidas.append(p)

    consumer = ResultsStreamConsumer(redis, on_prop, max_price_prefilter=150_000.0)

    r1 = await consumer.ejecutar_ciclo()
    r2 = await consumer.ejecutar_ciclo()
    r3 = await consumer.ejecutar_ciclo()

    assert redis.cursors_requested == ["0", "0", ">"]
    assert r1 == ["procesado"]
    assert r2 == []
    assert r3 == ["descartado_prefiltro"]
    assert len(recibidas) == 1
    assert recibidas[0].job_id == "job-pend"
    assert redis.acked == ["1-0", "2-0"]


@pytest.mark.asyncio
async def test_payload_invalido_va_a_dlq_acotada_y_hace_ack():
    bad_msg = (
        b"3-0",
        {
            b"job_id": b"job-bad",
            b"payload": b'{"url":"https://www.trulia.com/x","markdown":"Sin precio"}',
        },
    )
    redis = FakeRedisConsumer(pending=[bad_msg], fresh=[])

    async def on_prop(p: PropiedadNormalizadaV2) -> None:
        raise AssertionError("No debe invocar on_property en payload inválido")

    consumer = ResultsStreamConsumer(redis, on_prop)
    res = await consumer.ejecutar_ciclo()

    assert res == ["dlq"]
    assert redis.acked == ["3-0"]
    assert len(redis.dlq_entries) == 1
    assert redis.dlq_entries[0]["name"] == RESULTS_DLQ_STREAM
    assert redis.dlq_entries[0]["approximate"] is True
