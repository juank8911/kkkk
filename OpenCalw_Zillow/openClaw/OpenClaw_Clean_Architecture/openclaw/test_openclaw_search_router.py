"""Pruebas unitarias sin red para `openclaw_search_router.py` (API + Firecrawl v2 + 9 plataformas)."""

from __future__ import annotations

import os
import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from openclaw_search_router import (
    CATALOGO_9_PLATAFORMAS,
    FirecrawlStealthClient,
    OpenClawSearchOrchestrator,
    PlatformCircuitBreaker,
    crear_router_busqueda,
)


def _build_mock_app(transport: httpx.MockTransport) -> FastAPI:
    client = httpx.AsyncClient(transport=transport)
    fc = FirecrawlStealthClient(api_key="fc-test-key", http_client=client)
    orch = OpenClawSearchOrchestrator(firecrawl_client=fc, circuit_breaker=PlatformCircuitBreaker())
    app = FastAPI()
    app.include_router(crear_router_busqueda(orch))
    return app


def test_api_busqueda_9_plataformas_escalado_stealth_y_deduplicacion():
    os.environ["OPENCLAW_API_KEY"] = "secret-openclaw-key"
    stealth_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content.decode("utf-8"))
        url = body["url"]
        proxy = body["proxy"]

        # Simula WAF 403 en Zillow con proxy=auto -> debe escalar automáticamente a stealth
        if "zillow.com" in url and proxy == "auto":
            return httpx.Response(403, json={"error": "WAF challenge"})
        if "zillow.com" in url and proxy == "stealth":
            stealth_calls.append("zillow")

        # Simula bloqueo persistente en LoopNet (abre circuit breaker)
        if "loopnet.com" in url:
            return httpx.Response(429, json={"error": "Rate limit exceeded"})

        # Devuelve misma propiedad en zillow y redfin para probar deduplicación SHA-256
        listings = [
            {
                "direccion": "1420 Oak St",
                "ciudad_estado": "Detroit, MI",
                "precio_usd": 85000,
                "seller_financing_hint": "zillow.com" in url,
            }
        ]
        if "realtor.com" in url:
            listings.append(
                {
                    "direccion": "880 Pine Ave",
                    "ciudad_estado": "Detroit, MI",
                    "precio_usd": 72000,
                    "seller_financing_hint": True,
                }
            )
        return httpx.Response(200, json={"success": True, "data": {"json": {"listings": listings}}})

    app = _build_mock_app(httpx.MockTransport(handler))
    tc = TestClient(app)

    # 1. Sin API key -> 401
    unauth = tc.post("/v1/openclaw/search", json={"query": "Detroit, MI"})
    assert unauth.status_code == 401

    # 2. Con API key -> procesa las 9 plataformas
    resp = tc.post(
        "/v1/openclaw/search",
        headers={"X-API-Key": "secret-openclaw-key"},
        json={"query": "Detroit, MI", "max_concurrency": 4},
    )
    assert resp.status_code == 200
    data = resp.json()

    assert len(data["plataformas_solicitadas"]) == len(CATALOGO_9_PLATAFORMAS) == 9
    assert stealth_calls == ["zillow"]
    assert "zillow" in data["plataformas_ok"]
    assert "loopnet" in data["plataformas_fallidas"]
    # 8 plataformas devolvieron "1420 Oak St" + realtor devolvió "880 Pine Ave" => 2 únicas
    assert data["total_deduplicado"] == 2

    # 3. Consultar estado del job y semáforo de plataformas
    job_resp = tc.get(f"/v1/openclaw/search/status/{data['job_id']}", headers={"X-API-Key": "secret-openclaw-key"})
    assert job_resp.status_code == 200

    health_resp = tc.get("/v1/openclaw/search/platforms", headers={"X-API-Key": "secret-openclaw-key"})
    assert health_resp.status_code == 200
    assert health_resp.json()["platforms"]["loopnet"]["status"] == "cooldown"
