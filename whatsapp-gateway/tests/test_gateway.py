from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.config import settings
from app.main import app, store
from app.storage import GatewayStore


def _reset_store() -> None:
    store._redis = None
    store._redis_url = ""
    store._mem_kv.clear()
    store._mem_hashes.clear()
    store._mem_logs.clear()
    asyncio.run(store.ensure_default_services())


def test_outbound_binds_chat_and_routes_inbound_reply() -> None:
    _reset_store()
    headers = {"X-API-Key": settings.GATEWAY_API_KEY}

    with (
        patch("app.main.check_whatsapp_numbers", new=AsyncMock(return_value={"+17346443947": True})),
        patch("app.main.send_text", new=AsyncMock(return_value={"status": "sent", "provider_message_id": "m1", "error": None})),
        patch("app.main._forward_to_service", new=AsyncMock(return_value={"forwarded": True, "status_code": 200})) as mock_fwd,
    ):
        with TestClient(app) as client:
            r = client.post(
                "/api/v1/messages/send",
                headers=headers,
                json={
                    "service_id": "accountari",
                    "to": "+17346443947",
                    "message": "Hi Javan, is 15770 Mendota St still available?",
                    "metadata": {"property_label": "15770 Mendota St"},
                },
            )
            assert r.status_code == 200
            assert r.json()["ok"] is True

            asyncio.run(
                app.router.lifespan_context(app).__aenter__()  # no-op check
            ) if False else None

            from app.main import _handle_inbound_message
            asyncio.run(
                _handle_inbound_message(
                    from_e164="+17346443947",
                    text_body="Yes it is available",
                    msg_id="in-1",
                    push_name="Javan",
                    raw_lid=None,
                )
            )
            mock_fwd.assert_awaited_once()
            call_kwargs = mock_fwd.await_args.kwargs
            assert call_kwargs["event"] == "message.received"
            assert mock_fwd.await_args.args[0]["service_id"] == "accountari"
            assert call_kwargs["metadata"] == {"property_label": "15770 Mendota St"}


def test_first_time_inbound_sends_menu_then_routes_selection() -> None:
    _reset_store()
    with (
        patch("app.main.send_poll", new=AsyncMock(return_value={"status": "sent", "provider_message_id": "m2", "error": None})) as mock_poll,
        patch("app.main.send_text", new=AsyncMock(return_value={"status": "sent", "provider_message_id": "m2b", "error": None})),
        patch("app.main._forward_to_service", new=AsyncMock(return_value={"forwarded": True, "status_code": 200})) as mock_fwd,
    ):
        from app.main import _handle_inbound_message

        # 1. First message from unknown user -> sends Interactive Poll Menu
        asyncio.run(
            _handle_inbound_message(
                from_e164="+13135550199",
                text_body="Hola, quiero info",
                msg_id="in-2",
                push_name="Carlos",
                raw_lid=None,
            )
        )
        mock_poll.assert_awaited_once()
        sent_options = mock_poll.await_args.kwargs["options"]
        assert "1. Adquisiciones - Accountari" in sent_options
        assert "2. SEO - GEO AI" in sent_options
        mock_fwd.assert_not_awaited()

        # 2. User taps option "2. SEO - GEO AI" -> binds to seo_geo_ai and forwards menu.selected
        asyncio.run(
            _handle_inbound_message(
                from_e164="+13135550199",
                text_body="2. SEO - GEO AI",
                msg_id="in-3",
                push_name="Carlos",
                raw_lid=None,
            )
        )
        mock_fwd.assert_awaited_once()
        assert mock_fwd.await_args.args[0]["service_id"] == "seo_geo_ai"
        assert mock_fwd.await_args.kwargs["event"] == "menu.selected"


def test_email_channel_and_auto_fallback() -> None:
    _reset_store()
    headers = {"X-API-Key": settings.GATEWAY_API_KEY}

    with (
        patch("app.main.smtp_configured", return_value=True),
        patch("app.main.send_email", new=AsyncMock(return_value={"status": "sent", "provider_message_id": "<id1@jk>", "error": None})) as mock_mail,
        patch("app.main.check_whatsapp_numbers", new=AsyncMock(return_value={"+18775551234": False})),
    ):
        with TestClient(app) as client:
            # 1. Direct email target with channel="auto"
            r1 = client.post(
                "/api/v1/messages/send",
                headers=headers,
                json={
                    "service_id": "seo_geo_ai",
                    "to": "client@example.com",
                    "subject": "Propuesta SEO - GEO AI",
                    "message": "Hola, adjuntamos tu diagnóstico SEO.",
                },
            )
            assert r1.status_code == 200
            assert r1.json()["channel"] == "email"
            assert r1.json()["ok"] is True

            # 2. Phone not on WhatsApp + to_email -> auto-fallback to email
            r2 = client.post(
                "/api/v1/messages/send",
                headers=headers,
                json={
                    "service_id": "accountari",
                    "to": "+18775551234",
                    "to_email": "seller@example.com",
                    "message": "Hi, is 9192 Harvard Rd still available?",
                },
            )
            assert r2.status_code == 200
            assert r2.json()["channel"] == "email"
            assert r2.json()["to"] == "seller@example.com"
            assert mock_mail.await_count == 2


def test_per_service_token_isolation_and_webhook_secret() -> None:
    _reset_store()
    acc_token = settings.DEFAULT_SERVICES[0]["api_token"]
    seo_token = settings.DEFAULT_SERVICES[1]["api_token"]

    with (
        patch("app.main.check_whatsapp_numbers", new=AsyncMock(return_value={"+17346443947": True})),
        patch("app.main.send_text", new=AsyncMock(return_value={"status": "sent", "provider_message_id": "m3", "error": None})),
    ):
        with TestClient(app) as client:
            # accountari token can send as accountari
            ok_acc = client.post(
                "/api/v1/messages/send",
                headers={"X-API-Key": acc_token},
                json={"service_id": "accountari", "to": "+17346443947", "message": "Hi"},
            )
            assert ok_acc.status_code == 200

            # accountari token CANNOT impersonate seo_geo_ai
            forbid = client.post(
                "/api/v1/messages/send",
                headers={"X-API-Key": acc_token},
                json={"service_id": "seo_geo_ai", "to": "+17346443947", "message": "Hi"},
            )
            assert forbid.status_code == 403

            # seo_geo_ai token CANNOT impersonate accountari or create services
            forbid_seo = client.post(
                "/api/v1/messages/send",
                headers={"X-API-Key": seo_token},
                json={"service_id": "accountari", "to": "+17346443947", "message": "Hi"},
            )
            assert forbid_seo.status_code == 403

            forbid_admin = client.post(
                "/api/v1/services",
                headers={"X-API-Key": seo_token},
                json={"service_id": "hack", "name": "Hack"},
            )
            assert forbid_admin.status_code == 401


def test_forward_to_service_sends_authorization_and_secret() -> None:
    _reset_store()
    from app.main import _forward_to_service

    mock_resp = type("Resp", (), {"status_code": 200})()
    captured = {}

    class DummyClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, headers=None, json=None):
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            return mock_resp

    with patch("app.main.httpx.AsyncClient", DummyClient):
        res = asyncio.run(
            _forward_to_service(
                {
                    "service_id": "seo_geo_ai",
                    "webhook_url": "https://example.com/hook",
                    "webhook_secret": "sec123",
                    "webhook_auth_header": "Bearer routine_key_xyz",
                },
                event="message.received",
                from_e164="+13135550199",
                message="prueba",
                message_id="m9",
                push_name="Test",
                metadata={},
            )
        )
    assert res["forwarded"] is True
    assert captured["headers"]["X-Service-Secret"] == "sec123"
    assert captured["headers"]["Authorization"] == "Bearer routine_key_xyz"



