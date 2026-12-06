"""Circuit Breaker adaptativo y evasion WAF (Fase 117)."""

from __future__ import annotations

import json
import logging
from typing import Any

from app.core.redis_client import redis_client

logger = logging.getLogger("OpenClaw.WAFResilience")

MAX_FAILURES_BEFORE_STEALTH = 2
MAX_FAILURES_BEFORE_TRIP = 4
COOLDOWN_SECONDS = 900
FAILURE_TTL_SECONDS = 1800
TELEMETRY_CHANNEL = "openclaw_live_telemetry"


async def obtener_perfil_evasion(plataforma: str) -> dict[str, Any] | None:
    clave_abierta = f"openclaw:waf:circuit_open:{plataforma}"
    if await redis_client.exists(clave_abierta):
        ttl = await redis_client.ttl(clave_abierta)
        logger.warning("[%s] Circuito ABIERTO. Enfriamiento restante: %ss.", plataforma, ttl)
        return None

    fallos = int(await redis_client.get(f"openclaw:waf:failures:{plataforma}") or 0)
    if fallos >= MAX_FAILURES_BEFORE_STEALTH:
        return {
            "formats": ["markdown"],
            "onlyMainContent": True,
            "waitFor": 3500,
            "headers": {"Accept-Language": "en-US,en;q=0.9"},
        }
    return {"formats": ["markdown"], "onlyMainContent": True}


async def registrar_resultado_waf(plataforma: str, exito: bool) -> None:
    clave_fallos = f"openclaw:waf:failures:{plataforma}"
    if exito:
        await redis_client.delete(clave_fallos)
        return

    pipe = redis_client.pipeline()
    pipe.incr(clave_fallos)
    pipe.expire(clave_fallos, FAILURE_TTL_SECONDS)
    fallos_actuales, _ = await pipe.execute()

    if int(fallos_actuales) >= MAX_FAILURES_BEFORE_TRIP:
        await redis_client.set(
            f"openclaw:waf:circuit_open:{plataforma}",
            "1",
            ex=COOLDOWN_SECONDS,
        )
        await redis_client.publish(
            TELEMETRY_CHANNEL,
            json.dumps(
                {
                    "plataforma": plataforma,
                    "estado": "CIRCUITO_ABIERTO",
                    "cooldown_seg": COOLDOWN_SECONDS,
                }
            ),
        )
        logger.error(
            "[%s] WAF agresivo detectado. Circuito abierto por %ss.",
            plataforma,
            COOLDOWN_SECONDS,
        )
