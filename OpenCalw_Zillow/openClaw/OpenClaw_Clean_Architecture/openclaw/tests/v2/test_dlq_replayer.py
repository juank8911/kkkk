"""Suite pytest sin red para `dlq_replayer.py`."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.v2.dlq_replayer import (
    DLQReplayer,
    RESULTS_DLQ_STREAM,
    RESULTS_STREAM,
    clasificar_error_dlq,
    crear_router_dlq_replayer,
)


class FakeRedisDLQ:
    def __init__(self, dlq_entries: list[tuple[bytes, dict[bytes, bytes]]]) -> None:
        self.streams: dict[str, list[tuple[str, dict[str, str]]]] = {
            RESULTS_DLQ_STREAM: [
                (
                    raw_id.decode("utf-8"),
                    {k.decode("utf-8"): v.decode("utf-8") for k, v in fields.items()},
                )
                for raw_id, fields in dlq_entries
            ],
            RESULTS_STREAM: [],
        }
        self._seq = 100

    async def xlen(self, name: str) -> int:
        return len(self.streams.get(name, []))

    async def xrange(self, name: str, min: str = "-", max: str = "+", count: int = 50):
        return list(self.streams.get(name, []))[:count]

    async def xadd(self, *, name: str, fields: dict[str, str], **kwargs) -> str:
        self._seq += 1
        msg_id = f"{self._seq}-0"
        self.streams.setdefault(name, []).append((msg_id, dict(fields)))
        return msg_id

    async def xdel(self, name: str, *ids: str) -> int:
        id_set = set(ids)
        before = len(self.streams.get(name, []))
        self.streams[name] = [
            entry for entry in self.streams.get(name, []) if entry[0] not in id_set
        ]
        return before - len(self.streams[name])


def test_clasificador_distingue_transitorios_y_permanentes():
    assert clasificar_error_dlq("httpx.ReadTimeout: timed out calling HUD API") == "transitorio"
    assert clasificar_error_dlq("HTTP 429 Too Many Requests - rate limit") == "transitorio"
    assert clasificar_error_dlq("No se encontró precio válido en el payload") == "permanente"
    assert clasificar_error_dlq("JSONDecodeError: Expecting value") == "permanente"


@pytest.mark.asyncio
async def test_replay_respeta_dry_run_max_retries_y_filtra_permanentes():
    redis = FakeRedisDLQ(
        [
            (
                b"1-0",
                {
                    b"job_id": b"job-A",
                    b"error": b"HTTP 503 Service temporarily unavailable",
                    b"raw_payload": b'{"url":"https://zillow.com/1"}',
                    b"retry_count": b"1",
                },
            ),
            (
                b"2-0",
                {
                    b"job_id": b"job-A",
                    b"error": b"No se encontr\xc3\xb3 precio v\xc3\xa1lido",
                    b"raw_payload": b'{"markdown":"sin precio"}',
                    b"retry_count": b"0",
                },
            ),
            (
                b"3-0",
                {
                    b"job_id": b"job-A",
                    b"error": b"Redis connection reset timeout",
                    b"raw_payload": b'{"url":"https://redfin.com/2"}',
                    b"retry_count": b"3",
                },
            ),
        ]
    )
    replayer = DLQReplayer(redis)

    # 1. Dry-run: identifica 1 elegible sin mutar streams
    dry = await replayer.reinyectar_lote(dry_run=True, max_retries=3)
    assert dry["mode"] == "dry_run"
    assert dry["replayed_ids"] == ["1-0"]
    assert dry["skipped_permanent_count"] == 1
    assert dry["skipped_max_retries_count"] == 1
    assert await redis.xlen(RESULTS_STREAM) == 0
    assert await redis.xlen(RESULTS_DLQ_STREAM) == 3

    # 2. Ejecución real: mueve solo 1-0 al stream principal con retry_count=2 y lo borra de DLQ
    live = await replayer.reinyectar_lote(dry_run=False, max_retries=3)
    assert live["mode"] == "executed"
    assert live["replayed_ids"] == ["1-0"]
    assert await redis.xlen(RESULTS_STREAM) == 1
    assert await redis.xlen(RESULTS_DLQ_STREAM) == 2

    _, replayed_fields = redis.streams[RESULTS_STREAM][0]
    assert replayed_fields["retry_count"] == "2"
    assert replayed_fields["replayed_from_dlq_id"] == "1-0"

    # 3. Con force_permanent=True reinyecta el mensaje 2-0 pero mantiene bloqueado 3-0 (max_retries)
    forced = await replayer.reinyectar_lote(dry_run=False, force_permanent=True, max_retries=3)
    assert forced["replayed_ids"] == ["2-0"]
    assert forced["skipped_max_retries_count"] == 1
    assert await redis.xlen(RESULTS_DLQ_STREAM) == 1


def test_endpoints_dlq_inspect_y_replay_responden_200():
    redis = FakeRedisDLQ(
        [
            (
                b"10-0",
                {
                    b"job_id": b"job-detroit",
                    b"error": b"504 Gateway Timeout",
                    b"raw_payload": b'{"url":"https://realtor.com/x"}',
                },
            )
        ]
    )
    replayer = DLQReplayer(redis)
    app = FastAPI()
    app.include_router(crear_router_dlq_replayer(replayer))
    client = TestClient(app)

    r_get = client.get("/v1/openclaw/observability/dlq?job_id=job-detroit")
    assert r_get.status_code == 200
    body = r_get.json()
    assert body["total_in_dlq"] == 1
    assert body["transient_count"] == 1

    r_post = client.post(
        "/v1/openclaw/observability/dlq/replay",
        json={"job_id": "job-detroit", "dry_run": False, "max_retries": 3},
    )
    assert r_post.status_code == 200
    assert r_post.json()["replayed_count"] == 1
