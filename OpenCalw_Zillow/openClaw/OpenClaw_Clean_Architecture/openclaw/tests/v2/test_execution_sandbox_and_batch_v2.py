"""Suite pytest sin red para execution_sandbox.py y firecrawl_batch_v2.py."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

from app.v2.execution_sandbox import TelegramExecutionGuard, procesar_comando_telegram
from app.v2.firecrawl_batch_v2 import (
    CATALOGO_9_PLATAFORMAS,
    FirecrawlBatchV2Orchestrator,
    construir_urls_9_plataformas,
)


class FakeRedisExec:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}

    async def get(self, key: str):
        return self.kv.get(key)

    async def set(self, key: str, value: str, nx: bool = False, ex: int | None = None):
        if nx and key in self.kv:
            return False
        self.kv[key] = value
        return True

    async def delete(self, key: str):
        self.kv.pop(key, None)


@pytest.mark.asyncio
async def test_execution_bloquea_sin_secret_o_chat_no_autorizado(monkeypatch):
    monkeypatch.setenv("TELEGRAM_WEBHOOK_SECRET", "sec-123")
    monkeypatch.setenv("OPENCLAW_TELEGRAM_ALLOWED_CHAT_IDS", "999001")
    guard = TelegramExecutionGuard(FakeRedisExec())

    with pytest.raises(HTTPException) as exc1:
        await procesar_comando_telegram(
            payload={"message": {"chat": {"id": 999001}, "text": "/buy p1 50000 escrow_tx"}},
            secret_header="wrong",
            guard=guard,
        )
    assert exc1.value.status_code == 401

    with pytest.raises(HTTPException) as exc2:
        await procesar_comando_telegram(
            payload={"message": {"chat": {"id": 111111}, "text": "/buy p1 50000 escrow_tx"}},
            secret_header="sec-123",
            guard=guard,
        )
    assert exc2.value.status_code == 403


@pytest.mark.asyncio
async def test_execution_flujo_2fa_sandbox_y_bloqueo_destino_legado(monkeypatch):
    monkeypatch.setenv("TELEGRAM_WEBHOOK_SECRET", "sec-123")
    monkeypatch.setenv("OPENCLAW_TELEGRAM_ALLOWED_CHAT_IDS", "999001")
    monkeypatch.setenv("OPENCLAW_EXECUTION_MODE", "sandbox")
    guard = TelegramExecutionGuard(FakeRedisExec())

    # 1. Bloqueo de destino legado hardcodeado
    with pytest.raises(HTTPException) as exc_legacy:
        await procesar_comando_telegram(
            payload={"message": {"chat": {"id": 999001}, "text": "/buy prop-1 85000 fiat_bridge_bank"}},
            secret_header="sec-123",
            guard=guard,
        )
    assert exc_legacy.value.status_code == 400

    # 2. Solicitud /buy válida -> emite token 2FA
    res_req = await procesar_comando_telegram(
        payload={"message": {"chat": {"id": 999001}, "text": "/buy prop-1 85000 title_company_escrow"}},
        secret_header="sec-123",
        guard=guard,
    )
    assert res_req["status"] == "pending_confirmation"
    assert res_req["mode"] == "sandbox"
    token = res_req["confirm_command"].split()[1]

    # 3. Confirmación /confirm -> simula en sandbox sin mover fondos
    res_ok = await procesar_comando_telegram(
        payload={"message": {"chat": {"id": 999001}, "text": f"/confirm {token}"}},
        secret_header="sec-123",
        guard=guard,
    )
    assert res_ok["status"] == "simulated_sandbox"
    assert res_ok["funds_moved"] is False

    # 4. Reutilizar el mismo token falla con 404 (consumido atómicamente)
    with pytest.raises(HTTPException) as exc_reuse:
        await procesar_comando_telegram(
            payload={"message": {"chat": {"id": 999001}, "text": f"/confirm {token}"}},
            secret_header="sec-123",
            guard=guard,
        )
    assert exc_reuse.value.status_code == 404


@pytest.mark.asyncio
async def test_batch_v2_inyecta_json_schema_y_filtra_fuentes_en_cooldown():
    assert len(CATALOGO_9_PLATAFORMAS) == 9
    urls = construir_urls_9_plataformas("Detroit, MI")
    assert len(urls) == 9

    class FakeHealth:
        async def resolver_fuente_efectiva(self, plataforma: str, plataformas_permitidas=None):
            if plataforma == "zillow":
                return SimpleNamespace(plataforma_efectiva=None)
            return SimpleNamespace(plataforma_efectiva=plataforma)

    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"success": True, "id": "batch-v2-777"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        orch = FirecrawlBatchV2Orchestrator(
            api_key="fc-key",
            webhook_url="https://api.jeikeisolutions.com/v1/openclaw/webhooks/firecrawl",
            health_manager=FakeHealth(),
            client=client,
        )
        res = await orch.despachar_barrido_9_plataformas(
            job_id="job-detroit-9",
            query="Detroit, MI",
        )

    assert res["status"] == "dispatched"
    assert res["batch_id"] == "batch-v2-777"
    assert "zillow" in res["omitted_platforms"]
    assert len(res["active_platforms"]) == 8
    assert captured["body"]["formats"][0]["type"] == "json"
    assert "precio_usd" in captured["body"]["formats"][0]["schema"]["properties"]
    assert captured["body"]["checkPromptInjection"] is True
