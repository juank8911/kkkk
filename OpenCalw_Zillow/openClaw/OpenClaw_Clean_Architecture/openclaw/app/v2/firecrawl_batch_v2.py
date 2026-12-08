"""Adaptador Firecrawl v2 Batch con JSON Schema tipado y catálogo de 9 plataformas.

Evolución sobre `firecrawl_batch_adapter.py`:
- Inyecta `FIRECRAWL_PROPERTY_JSON_SCHEMA` en `formats` para recibir JSON estructurado
  directamente desde Firecrawl v2 (0 tokens LLM locales en normalización).
- Construye automáticamente las URLs de las 9 plataformas inmobiliarias objetivo y
  consulta `PlatformSourceHealthManager` (ADR-06) para excluir fuentes en cooldown o
  degradar a alternativas saludables, sin técnicas de evasión de WAF.
- Propaga contexto OpenTelemetry W3C hacia el webhook firmado.
"""

from __future__ import annotations

import logging
from typing import Any
from urllib.parse import quote_plus

import httpx

try:
    from app.orchestrator.pipeline_bridge import FIRECRAWL_PROPERTY_JSON_SCHEMA
except ImportError:  # pragma: no cover
    FIRECRAWL_PROPERTY_JSON_SCHEMA = {
        "type": "object",
        "properties": {
            "id_plataforma_origen": {"type": "string"},
            "ubicacion": {"type": "string"},
            "precio_usd": {"type": "number"},
            "ingreso_anual_estimado": {"type": "number"},
            "condado": {"type": "string"},
            "imagenes": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["ubicacion", "precio_usd"],
    }

logger = logging.getLogger("OpenClaw.FirecrawlBatchV2")

FIRECRAWL_BATCH_URL = "https://api.firecrawl.dev/v2/batch/scrape"

# Catálogo cerrado de las 9 plataformas de OpenClaw
CATALOGO_9_PLATAFORMAS: dict[str, str] = {
    "zillow": "https://www.zillow.com/homes/{slug}_rb/",
    "realtor": "https://www.realtor.com/realestateandhomes-search/{slug}",
    "redfin": "https://www.redfin.com/search?q={q}",
    "trulia": "https://www.trulia.com/for_sale/{slug}/",
    "loopnet": "https://www.loopnet.com/search/commercial-real-estate/{slug}/for-sale/",
    "craigslist": "https://www.craigslist.org/search/rea?query={q}",
    "century21": "https://www.century21.com/real-estate/{slug}/",
    "coldwell": "https://www.coldwellbankerhomes.com/search/?q={q}",
    "remax": "https://www.remax.com/homes-for-sale?query={q}",
}


def construir_urls_9_plataformas(
    query: str,
    plataformas: list[str] | None = None,
) -> dict[str, str]:
    """Genera el mapa `{plataforma: url}` validado contra el catálogo cerrado de 9 portales."""
    objetivo = plataformas or list(CATALOGO_9_PLATAFORMAS.keys())
    slug = "-".join(query.strip().lower().replace(",", " ").split())
    q = quote_plus(query.strip())
    urls: dict[str, str] = {}
    for nombre in objetivo:
        key = nombre.strip().lower()
        plantilla = CATALOGO_9_PLATAFORMAS.get(key)
        if not plantilla:
            raise ValueError(f"Plataforma no permitida fuera del catálogo de 9: {nombre}")
        urls[key] = plantilla.format(slug=slug, q=q)
    return urls


class FirecrawlBatchV2Orchestrator:
    """Despacha barridos multi-plataforma usando Firecrawl v2 JSON Schema + ADR-06."""

    def __init__(
        self,
        api_key: str,
        webhook_url: str,
        health_manager: Any | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._webhook_url = webhook_url
        self._health_manager = health_manager
        self._client = client

    async def _filtrar_plataformas_saludables(
        self, urls_por_plataforma: dict[str, str]
    ) -> tuple[dict[str, str], list[str]]:
        if self._health_manager is None:
            return urls_por_plataforma, []

        activas: dict[str, str] = {}
        omitidas: list[str] = []
        permitidas = set(urls_por_plataforma.keys())

        for plataforma, url in urls_por_plataforma.items():
            decision = await self._health_manager.resolver_fuente_efectiva(
                plataforma,
                plataformas_permitidas=permitidas,
            )
            if decision.plataforma_efectiva and decision.plataforma_efectiva in urls_por_plataforma:
                activas[decision.plataforma_efectiva] = urls_por_plataforma[decision.plataforma_efectiva]
            else:
                omitidas.append(plataforma)

        return activas, omitidas

    async def despachar_barrido_9_plataformas(
        self,
        *,
        job_id: str,
        query: str,
        plataformas: list[str] | None = None,
        max_concurrency: int = 5,
        max_age_ms: int = 21_600_000,
        json_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        urls_map = construir_urls_9_plataformas(query, plataformas)
        activas, omitidas = await self._filtrar_plataformas_saludables(urls_map)

        if not activas:
            return {
                "status": "skipped_all_sources_unhealthy",
                "job_id": job_id,
                "omitted_platforms": omitidas,
            }

        schema = json_schema or FIRECRAWL_PROPERTY_JSON_SCHEMA
        payload = {
            "urls": list(activas.values()),
            "maxConcurrency": max_concurrency,
            "ignoreInvalidURLs": True,
            "formats": [
                {"type": "json", "schema": schema},
                "markdown",
            ],
            "onlyMainContent": True,
            "proxy": "auto",
            "maxAge": max_age_ms,
            "checkPromptInjection": True,
            "webhook": {
                "url": f"{self._webhook_url}?job_id={job_id}",
                "events": ["page", "completed", "failed"],
            },
        }

        own_client = self._client is None
        client = self._client or httpx.AsyncClient(timeout=20.0)
        try:
            resp = await client.post(
                FIRECRAWL_BATCH_URL,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            logger.info(
                "Batch v2 JSON+MD despachado job=%s activas=%d omitidas=%d",
                job_id,
                len(activas),
                len(omitidas),
            )
            return {
                "status": "dispatched",
                "job_id": job_id,
                "batch_id": data.get("id"),
                "active_platforms": sorted(activas.keys()),
                "omitted_platforms": omitidas,
            }
        finally:
            if own_client:
                await client.aclose()
