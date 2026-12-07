"""Pruebas para el agente entrante basado en modelo + herramientas."""

from __future__ import annotations

import json
import pytest

from app.services import inbound_model_agent as agent


class _FakeRedis:
    def __init__(self) -> None:
        self.lists: dict[str, list[str]] = {}
        self.hashes: dict[str, dict[str, str]] = {}

    async def lrange(self, key: str, start: int, stop: int) -> list[str]:
        return self.lists.get(key, [])[start : stop + 1]

    async def lpush(self, key: str, value: str) -> int:
        lst = self.lists.setdefault(key, [])
        lst.insert(0, value)
        return len(lst)

    async def ltrim(self, key: str, start: int, stop: int) -> bool:
        lst = self.lists.get(key, [])
        self.lists[key] = lst[start : stop + 1]
        return True

    async def hset(self, key: str, field: str, value: str) -> int:
        self.hashes.setdefault(key, {})[field] = value
        return 1


@pytest.mark.asyncio
async def test_inbound_message_calls_model_and_executes_selected_tools(monkeypatch) -> None:
    fake_redis = _FakeRedis()
    monkeypatch.setattr(agent, "redis_client", fake_redis)
    monkeypatch.setattr(agent.settings, "OPENCLAW_OUTREACH_MODE", "sandbox")

    class _FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "message": {
                    "content": "Registro WhatsApp y respondo por WhatsApp.",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "register_whatsapp_contact",
                                "arguments": {
                                    "property_label": "123 Oak St",
                                    "whatsapp_e164": "+19015550199",
                                },
                            }
                        },
                        {
                            "function": {
                                "name": "send_whatsapp_message",
                                "arguments": {
                                    "to_e164": "+19015550199",
                                    "message": "Hi! Thanks for sharing your WhatsApp. Is 123 Oak St still available?",
                                    "property_label": "123 Oak St",
                                },
                            }
                        },
                    ],
                }
            }

    class _FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self) -> "_FakeClient":
            return self

        async def __aexit__(self, *args) -> None:
            return None

        async def post(self, *args, **kwargs) -> _FakeResponse:
            return _FakeResponse()

    monkeypatch.setattr(agent.httpx, "AsyncClient", _FakeClient)

    result = await agent.procesar_mensaje_entrante_con_modelo(
        channel="email",
        sender="seller@example.com",
        subject="Re: 123 Oak St",
        message="You can text me on WhatsApp at +19015550199",
        property_label="123 Oak St",
    )

    assert result["status"] == "completed"
    assert len(result["tools_executed"]) == 2
    assert fake_redis.hashes[agent.WA_CONTACT_OVERRIDES_KEY]["123 Oak St"] == "+19015550199"
    saved_wa = json.loads(fake_redis.lists[agent.WA_MESSAGES_KEY][0])
    assert saved_wa["to"] == "+19015550199"
    assert saved_wa["generated_by"] == "model"
