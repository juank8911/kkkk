"""Almacenamiento en Redis (con fallback en memoria para tests) para servicios y rutas de chat."""

from __future__ import annotations

import hmac
import json
import re
import secrets
from datetime import datetime, timezone
from typing import Any

import redis.asyncio as aioredis

from app.config import settings

SERVICES_KEY = "wa_gw:services"
CHAT_PREFIX = "wa_gw:chat:"
EMAIL_PREFIX = "wa_gw:email:"
LID_MAP_KEY = "wa_gw:lid_map"
SEEN_PREFIX = "wa_gw:seen:"
LOG_KEY = "wa_gw:logs"

_NON_DIGITS = re.compile(r"\D+")


def normalize_e164(raw: str) -> str:
    """Normaliza un número telefónico a formato E.164 (+...)."""
    digits = _NON_DIGITS.sub("", (raw or "").strip())
    if not digits:
        return ""
    if len(digits) == 10:
        return f"+1{digits}"
    return f"+{digits}"


class GatewayStore:
    """Capa de estado compartida para servicios, bindings de chats y deduplicación."""

    def __init__(self, redis_url: str | None = None) -> None:
        self._redis_url = redis_url or settings.REDIS_URL
        self._redis: aioredis.Redis | None = None
        self._mem_kv: dict[str, str] = {}
        self._mem_hashes: dict[str, dict[str, str]] = {}
        self._mem_logs: list[str] = []

    async def _client(self) -> aioredis.Redis | None:
        if self._redis is None and self._redis_url:
            try:
                client = aioredis.from_url(self._redis_url, decode_responses=True)
                await client.ping()
                self._redis = client
            except Exception:
                self._redis = None
        return self._redis

    async def ensure_default_services(self) -> None:
        """Registra los servicios iniciales si el catálogo aún está vacío."""
        existing = await self.list_services(include_inactive=True)
        if existing:
            return
        for svc in settings.DEFAULT_SERVICES:
            await self.upsert_service(svc)

    async def list_services(self, *, include_inactive: bool = False) -> list[dict[str, Any]]:
        r = await self._client()
        if r is not None:
            raw_map = await r.hgetall(SERVICES_KEY)
        else:
            raw_map = self._mem_hashes.get(SERVICES_KEY, {})

        items: list[dict[str, Any]] = []
        for val in raw_map.values():
            try:
                item = json.loads(val)
                if include_inactive or item.get("active", True):
                    items.append(item)
            except ValueError:
                continue
        items.sort(key=lambda x: (str(x.get("menu_option") or "99"), str(x.get("service_id") or "")))
        return items

    async def get_service(self, service_id: str) -> dict[str, Any] | None:
        sid = service_id.strip().lower()
        r = await self._client()
        if r is not None:
            raw = await r.hget(SERVICES_KEY, sid)
        else:
            raw = self._mem_hashes.get(SERVICES_KEY, {}).get(sid)
        if not raw:
            return None
        return json.loads(raw)

    async def upsert_service(self, data: dict[str, Any]) -> dict[str, Any]:
        sid = str(data["service_id"]).strip().lower()
        existing = await self.get_service(sid) or {}
        token = str(data.get("api_token") or existing.get("api_token") or "").strip()
        if not token:
            token = f"jk-svc-{sid}-{secrets.token_urlsafe(24)}"
        payload = {
            "service_id": sid,
            "name": str(data.get("name") or sid).strip(),
            "description": str(data.get("description") or "").strip(),
            "api_token": token,
            "webhook_url": str(data.get("webhook_url") or "").strip(),
            "webhook_secret": str(data.get("webhook_secret") or "").strip(),
            "webhook_auth_header": str(data.get("webhook_auth_header") or "").strip(),
            "menu_option": str(data.get("menu_option") or "").strip(),
            "keywords": [str(k).strip().lower() for k in (data.get("keywords") or []) if str(k).strip()],
            "active": bool(data.get("active", True)),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        r = await self._client()
        encoded = json.dumps(payload, ensure_ascii=False)
        if r is not None:
            await r.hset(SERVICES_KEY, sid, encoded)
        else:
            self._mem_hashes.setdefault(SERVICES_KEY, {})[sid] = encoded
        return payload

    async def get_service_by_token(self, token: str) -> dict[str, Any] | None:
        candidate = (token or "").strip()
        if not candidate:
            return None
        services = await self.list_services(include_inactive=True)
        for svc in services:
            svc_token = str(svc.get("api_token") or "").strip()
            if svc_token and hmac.compare_digest(candidate, svc_token):
                return svc
        return None

    async def delete_service(self, service_id: str) -> bool:
        sid = service_id.strip().lower()
        r = await self._client()
        if r is not None:
            removed = await r.hdel(SERVICES_KEY, sid)
            return bool(removed)
        return self._mem_hashes.get(SERVICES_KEY, {}).pop(sid, None) is not None

    async def get_chat_binding(self, phone_e164: str) -> dict[str, Any] | None:
        phone = normalize_e164(phone_e164)
        if not phone:
            return None
        key = f"{CHAT_PREFIX}{phone}"
        r = await self._client()
        raw = await r.get(key) if r is not None else self._mem_kv.get(key)
        if not raw:
            return None
        return json.loads(raw)

    async def bind_chat(
        self,
        *,
        phone_e164: str,
        service_id: str | None,
        state: str = "bound",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        phone = normalize_e164(phone_e164)
        existing = await self.get_chat_binding(phone) or {}
        merged_meta = {**(existing.get("metadata") or {}), **(metadata or {})}
        record = {
            "phone_e164": phone,
            "service_id": service_id.strip().lower() if service_id else None,
            "state": state,
            "metadata": merged_meta,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        key = f"{CHAT_PREFIX}{phone}"
        encoded = json.dumps(record, ensure_ascii=False)
        r = await self._client()
        if r is not None:
            await r.set(key, encoded, ex=settings.CHAT_TTL_SECONDS)
        else:
            self._mem_kv[key] = encoded
        return record

    async def get_email_binding(self, email_addr: str) -> dict[str, Any] | None:
        addr = (email_addr or "").strip().lower()
        if not addr or "@" not in addr:
            return None
        key = f"{EMAIL_PREFIX}{addr}"
        r = await self._client()
        raw = await r.get(key) if r is not None else self._mem_kv.get(key)
        return json.loads(raw) if raw else None

    async def bind_email(
        self,
        *,
        email_addr: str,
        service_id: str | None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        addr = (email_addr or "").strip().lower()
        existing = await self.get_email_binding(addr) or {}
        merged_meta = {**(existing.get("metadata") or {}), **(metadata or {})}
        record = {
            "email": addr,
            "service_id": service_id.strip().lower() if service_id else None,
            "metadata": merged_meta,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        key = f"{EMAIL_PREFIX}{addr}"
        encoded = json.dumps(record, ensure_ascii=False)
        r = await self._client()
        if r is not None:
            await r.set(key, encoded, ex=settings.CHAT_TTL_SECONDS)
        else:
            self._mem_kv[key] = encoded
        return record

    async def list_chats(self, limit: int = 100) -> list[dict[str, Any]]:
        r = await self._client()
        records: list[dict[str, Any]] = []
        if r is not None:
            keys = await r.keys(f"{CHAT_PREFIX}*")
            for k in keys[:limit]:
                raw = await r.get(k)
                if raw:
                    records.append(json.loads(raw))
        else:
            for k, raw in list(self._mem_kv.items())[:limit]:
                if k.startswith(CHAT_PREFIX):
                    records.append(json.loads(raw))
        records.sort(key=lambda x: str(x.get("updated_at") or ""), reverse=True)
        return records

    async def mark_seen_once(self, msg_id: str) -> bool:
        if not msg_id:
            return True
        key = f"{SEEN_PREFIX}{msg_id}"
        r = await self._client()
        if r is not None:
            return bool(await r.set(key, "1", ex=86400, nx=True))
        if key in self._mem_kv:
            return False
        self._mem_kv[key] = "1"
        return True

    async def save_lid_phone(self, lid_digits: str, phone_e164: str) -> None:
        if not lid_digits or not phone_e164:
            return
        r = await self._client()
        if r is not None:
            await r.hset(LID_MAP_KEY, lid_digits, phone_e164)
        else:
            self._mem_hashes.setdefault(LID_MAP_KEY, {})[lid_digits] = phone_e164

    async def resolve_lid_phone(self, lid_digits: str) -> str | None:
        if not lid_digits:
            return None
        r = await self._client()
        if r is not None:
            return await r.hget(LID_MAP_KEY, lid_digits)
        return self._mem_hashes.get(LID_MAP_KEY, {}).get(lid_digits)

    async def append_log(self, entry: dict[str, Any]) -> None:
        encoded = json.dumps(entry, ensure_ascii=False)
        r = await self._client()
        if r is not None:
            await r.lpush(LOG_KEY, encoded)
            await r.ltrim(LOG_KEY, 0, 199)
        else:
            self._mem_logs.insert(0, encoded)
            del self._mem_logs[200:]

    async def get_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        r = await self._client()
        if r is not None:
            raw_list = await r.lrange(LOG_KEY, 0, max(0, limit - 1))
        else:
            raw_list = self._mem_logs[:limit]
        out: list[dict[str, Any]] = []
        for item in raw_list:
            try:
                out.append(json.loads(item))
            except ValueError:
                continue
        return out
