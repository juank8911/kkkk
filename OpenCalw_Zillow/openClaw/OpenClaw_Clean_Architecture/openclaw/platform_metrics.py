"""Telemetría de costos, calidad de extracción y latencia por plataforma (`platform_metrics.py`).

Registra métricas atómicas en Redis (`HINCRBY` / `HINCRBYFLOAT`) para las 9 plataformas
de OpenClaw y expone `GET /v1/openclaw/observability/metrics` para monitorear en vivo:
- Tasa de éxito de extracción estructurada (`json_schema` vs. `markdown_fallback`).
- Tasa de deduplicación multi-plataforma y bajadas de precio detectadas.
- Propiedades aprobadas por la compuerta cuantitativa hacia LangGraph.
- Créditos estimados de Firecrawl v2, latencia promedio (ms) y tokens LLM ahorrados.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter

CATALOGO_9_PLATAFORMAS: tuple[str, ...] = (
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

# Estimación conservadora de tokens LLM evitados por propiedad resuelta sin LLM local
ESTIMATED_TOKENS_SAVED_PER_JSON_EXTRACTION = 1_200
ESTIMATED_TOKENS_SAVED_PER_SKIPPED_ITEM = 800


def _normalizar_plataforma(plataforma: str) -> str:
    p = (plataforma or "").strip().lower()
    if p in CATALOGO_9_PLATAFORMAS:
        return p
    return "otra"


def _to_float(val: Any) -> float:
    if val is None:
        return 0.0
    if isinstance(val, bytes):
        val = val.decode("utf-8")
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def _to_int(val: Any) -> int:
    return int(round(_to_float(val)))


class PlatformMetricsCollector:
    """Colector ligero de métricas operativas por plataforma respaldado en Redis."""

    def __init__(self, redis_client: Any, *, key_prefix: str = "openclaw:metrics:platform") -> None:
        self._redis = redis_client
        self._prefix = key_prefix

    def _hash_key(self, plataforma: str) -> str:
        return f"{self._prefix}:{_normalizar_plataforma(plataforma)}"

    async def registrar_evento(
        self,
        *,
        plataforma: str,
        fuente_extraccion: str | None = None,  # "json_schema" | "markdown_fallback"
        es_duplicado: bool = False,
        bajada_precio: bool = False,
        aprobada_grafo: bool = False,
        es_dlq: bool = False,
        latency_ms: float | None = None,
        firecrawl_credits: float = 1.0,
    ) -> None:
        key = self._hash_key(plataforma)
        await self._redis.hincrby(key, "pages_received", 1)

        if fuente_extraccion == "json_schema":
            await self._redis.hincrby(key, "json_schema_hits", 1)
        elif fuente_extraccion == "markdown_fallback":
            await self._redis.hincrby(key, "markdown_fallbacks", 1)

        if es_duplicado:
            await self._redis.hincrby(key, "duplicates_skipped", 1)
        if bajada_precio:
            await self._redis.hincrby(key, "price_drops_detected", 1)
        if aprobada_grafo:
            await self._redis.hincrby(key, "quant_approved", 1)
        if es_dlq:
            await self._redis.hincrby(key, "dlq_errors", 1)

        if firecrawl_credits > 0:
            await self._redis.hincrbyfloat(key, "firecrawl_credits_est", float(firecrawl_credits))

        if latency_ms is not None and latency_ms >= 0:
            await self._redis.hincrbyfloat(key, "latency_ms_sum", float(latency_ms))
            await self._redis.hincrby(key, "latency_samples", 1)

    async def obtener_resumen_plataforma(self, plataforma: str) -> dict[str, Any]:
        raw = await self._redis.hgetall(self._hash_key(plataforma)) or {}
        decoded = {
            (k.decode("utf-8") if isinstance(k, bytes) else str(k)): v
            for k, v in raw.items()
        }

        pages = _to_int(decoded.get("pages_received"))
        json_hits = _to_int(decoded.get("json_schema_hits"))
        md_fallbacks = _to_int(decoded.get("markdown_fallbacks"))
        dups = _to_int(decoded.get("duplicates_skipped"))
        drops = _to_int(decoded.get("price_drops_detected"))
        approved = _to_int(decoded.get("quant_approved"))
        dlq = _to_int(decoded.get("dlq_errors"))
        credits = round(_to_float(decoded.get("firecrawl_credits_est")), 2)
        lat_sum = _to_float(decoded.get("latency_ms_sum"))
        lat_n = _to_int(decoded.get("latency_samples"))

        extractions = json_hits + md_fallbacks
        json_rate = round((json_hits / extractions) * 100.0, 2) if extractions > 0 else 0.0
        approval_rate = round((approved / pages) * 100.0, 2) if pages > 0 else 0.0
        avg_latency = round(lat_sum / lat_n, 2) if lat_n > 0 else 0.0
        tokens_saved = (
            json_hits * ESTIMATED_TOKENS_SAVED_PER_JSON_EXTRACTION
            + dups * ESTIMATED_TOKENS_SAVED_PER_SKIPPED_ITEM
        )

        return {
            "plataforma": _normalizar_plataforma(plataforma),
            "pages_received": pages,
            "json_schema_hits": json_hits,
            "markdown_fallbacks": md_fallbacks,
            "json_schema_rate_pct": json_rate,
            "duplicates_skipped": dups,
            "price_drops_detected": drops,
            "quant_approved": approved,
            "approval_rate_pct": approval_rate,
            "dlq_errors": dlq,
            "firecrawl_credits_est": credits,
            "avg_latency_ms": avg_latency,
            "estimated_llm_tokens_saved": tokens_saved,
        }

    async def obtener_resumen_global(self) -> dict[str, Any]:
        por_plataforma = [
            await self.obtener_resumen_plataforma(p) for p in CATALOGO_9_PLATAFORMAS
        ]
        total_pages = sum(p["pages_received"] for p in por_plataforma)
        total_json = sum(p["json_schema_hits"] for p in por_plataforma)
        total_md = sum(p["markdown_fallbacks"] for p in por_plataforma)
        total_approved = sum(p["quant_approved"] for p in por_plataforma)
        total_dups = sum(p["duplicates_skipped"] for p in por_plataforma)
        total_drops = sum(p["price_drops_detected"] for p in por_plataforma)
        total_dlq = sum(p["dlq_errors"] for p in por_plataforma)
        total_credits = round(sum(p["firecrawl_credits_est"] for p in por_plataforma), 2)
        total_tokens_saved = sum(p["estimated_llm_tokens_saved"] for p in por_plataforma)

        total_ext = total_json + total_md
        global_json_rate = round((total_json / total_ext) * 100.0, 2) if total_ext > 0 else 0.0

        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "totals": {
                "pages_received": total_pages,
                "json_schema_rate_pct": global_json_rate,
                "duplicates_skipped": total_dups,
                "price_drops_detected": total_drops,
                "quant_approved": total_approved,
                "dlq_errors": total_dlq,
                "firecrawl_credits_est": total_credits,
                "estimated_llm_tokens_saved": total_tokens_saved,
            },
            "platforms": por_plataforma,
        }


def crear_router_platform_metrics(collector: PlatformMetricsCollector) -> APIRouter:
    """Expone `GET /v1/openclaw/observability/metrics` para paneles y alertas."""
    router = APIRouter(prefix="/v1/openclaw/observability", tags=["Observabilidad"])

    @router.get("/metrics")
    async def obtener_metricas_plataformas() -> dict[str, Any]:
        return await collector.obtener_resumen_global()

    return router
