"""Endpoint de observabilidad en vivo para el catálogo de 9 plataformas (ADR-06).

Expone `GET /v1/openclaw/observability/sources-health` para que `panel.html` y
JeiKeiStation consulten en tiempo real qué portales están `disponible`, `limitada`,
`degradada`, `bloqueada` o `no_autorizada`, junto con su TTL de cooldown restante
en Redis.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter

CATALOGO_9_PLATAFORMAS_ORDEN: tuple[str, ...] = (
    "zillow",
    "realtor",
    "redfin",
    "trulia",
    "loopnet",
    "craigslist",
    "century21",
    "coldwell",
    "remax",
)

ESTADOS_VALIDOS = {
    "disponible",
    "limitada",
    "degradada",
    "bloqueada",
    "no_autorizada",
}


async def consultar_salud_9_plataformas(redis_client: Any) -> dict[str, Any]:
    """Lee estado y TTL de cooldown desde Redis para las 9 plataformas sin bloquear."""
    plataformas_estado: list[dict[str, Any]] = []
    disponibles = 0

    for plataforma in CATALOGO_9_PLATAFORMAS_ORDEN:
        state_key = f"openclaw:source_health:state:{plataforma}"
        raw_state = await redis_client.get(state_key)
        if raw_state:
            estado = (
                raw_state.decode("utf-8")
                if isinstance(raw_state, bytes)
                else str(raw_state)
            ).strip().lower()
            if estado not in ESTADOS_VALIDOS:
                estado = "disponible"
        else:
            estado = "disponible"

        ttl_restante = 0
        if estado != "disponible" and hasattr(redis_client, "ttl"):
            raw_ttl = await redis_client.ttl(state_key)
            ttl_restante = max(0, int(raw_ttl or 0))

        if estado == "disponible":
            disponibles += 1

        plataformas_estado.append(
            {
                "plataforma": plataforma,
                "estado": estado,
                "cooldown_restante_seg": ttl_restante,
            }
        )

    total = len(CATALOGO_9_PLATAFORMAS_ORDEN)
    salud_global = "OK" if disponibles == total else ("DEGRADED" if disponibles > 0 else "DOWN")

    return {
        "status": salud_global,
        "available_count": disponibles,
        "total_platforms": total,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "sources": plataformas_estado,
    }


def crear_router_sources_health(redis_client: Any) -> APIRouter:
    """Fábrica de router FastAPI con `redis_client` inyectado para pruebas y producción."""
    router = APIRouter(prefix="/v1/openclaw/observability", tags=["Observabilidad"])

    @router.get("/sources-health")
    async def obtener_salud_fuentes() -> dict[str, Any]:
        return await consultar_salud_9_plataformas(redis_client)

    return router
