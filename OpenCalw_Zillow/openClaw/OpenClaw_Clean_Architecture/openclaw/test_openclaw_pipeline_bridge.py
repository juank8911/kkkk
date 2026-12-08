"""Pruebas unitarias sin red para `openclaw_pipeline_bridge.py` (Búsqueda 9 plataformas -> Filtro -> Borrador 2FA)."""

from __future__ import annotations

import json
import os
import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from openclaw_pipeline_bridge import crear_router_pipeline
from openclaw_search_router import (
    FirecrawlStealthClient,
    OpenClawSearchOrchestrator,
    PlatformCircuitBreaker,
)
from seller_outreach import CorporateIdentityConfig, SellerOutreachGuard


def test_discover_and_draft_y_aprobacion_2fa_sandbox():
    os.environ["OPENCLAW_API_KEY"] = "secret-key-e2e"
    os.environ["OPENCLAW_OUTREACH_MODE"] = "sandbox"
    os.environ["OPENCLAW_TELEGRAM_ALLOWED_CHAT_IDS"] = "990011"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        url = body["url"]
        if "zillow.com" in url:
            listings = [
                {
                    "direccion": "1420 Oak St",
                    "ciudad_estado": "Detroit, MI",
                    "precio_usd": 82000,
                    "seller_financing_hint": True,
                    "agente_nombre": "Marcus Vance",
                    "agente_email": "mvance@detroitrealty.com",
                    "agente_telefono": "+13135550199",
                },
                {
                    "direccion": "999 Expensive Blvd",
                    "ciudad_estado": "Detroit, MI",
                    "precio_usd": 320000,
                    "seller_financing_hint": False,
                    "agente_email": "high@realty.com",
                },
            ]
        else:
            listings = []
        return httpx.Response(200, json={"success": True, "data": {"json": {"listings": listings}}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    orch = OpenClawSearchOrchestrator(
        firecrawl_client=FirecrawlStealthClient(api_key="fc-test", http_client=client),
        circuit_breaker=PlatformCircuitBreaker(),
    )
    guard = SellerOutreachGuard(
        identity=CorporateIdentityConfig(
            sender_email="acquisitions@jeikeisolutions.com",
            company_name="JeiKeiSolutions LLC",
        )
    )

    app = FastAPI()
    app.include_router(crear_router_pipeline(orchestrator=orch, outreach_guard=guard))
    tc = TestClient(app)

    resp = tc.post(
        "/v1/openclaw/pipeline/discover-and-draft",
        headers={"X-API-Key": "secret-key-e2e"},
        json={
            "search": {"query": "Detroit, MI", "plataformas": ["zillow", "realtor"], "hud_fmr_mensual_estimado": 1350},
            "chat_id_aprobador": "990011",
            "canal_preferido": "email",
            "min_cap_rate_bruto": 0.15,
            "max_precio_usd": 120000,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_calificadas"] == 1
    assert len(data["borradores_2fa"]) == 1
    assert data["borradores_2fa"][0]["destino"] == "mvance@detroitrealty.com"

    token = data["borradores_2fa"][0]["confirm_command"].split()[1]
    approve = tc.post(
        "/v1/openclaw/pipeline/approve-outreach",
        headers={"X-API-Key": "secret-key-e2e"},
        json={"token": token, "chat_id": "990011"},
    )
    assert approve.status_code == 200
    assert approve.json()["estado"] == "simulated_sandbox"
    assert approve.json()["contacted_external"] is False
