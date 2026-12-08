"""Ensamblador E2E del pipeline OpenClaw v2.1 (`wire_v2_pipeline.py`).

Conecta en un único contenedor de dependencias (`OpenClawV2Runtime`):
1. `FirecrawlBatchV2Orchestrator` (despacho JSON Schema + Markdown para 9 plataformas + ADR-06).
2. `HudFmrOracle` (enriquecimiento automático de renta HUD FMR con caché Redis de 30 días).
3. `OpenClawPipelineBridge` (deduplicación multi-plataforma, radar de bajada de precio y compuerta cuantitativa).
4. `PlatformMetricsCollector` (telemetría de costos, latencia, tasa JSON Schema y ahorro de tokens por plataforma).
5. `ResultsStreamConsumer` (consumo de `openclaw:streams:resultados` con drenaje `"0"` -> `">"` y DLQ acotada).
6. `DLQReplayer` (inspección y reprocesamiento selectivo de `openclaw:streams:resultados:dlq` con `max_retries`).
7. `AsyncTelegramNotifier` + `TelegramExecutionGuard` (alertas asíncronas + 2FA en modo `sandbox`).
8. Routers FastAPI de observabilidad (`/sources-health`, `/metrics`, `/dlq`, `/dlq/replay`).
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

import httpx
from fastapi import APIRouter, FastAPI

try:
    from app.services.firecrawl_batch_v2 import FirecrawlBatchV2Orchestrator
    from app.services.hud_fmr_cache import HudFmrOracle
    from app.services.platform_metrics import (
        CATALOGO_9_PLATAFORMAS,
        PlatformMetricsCollector,
        crear_router_platform_metrics,
    )
    from app.workers.results_stream_worker import PropiedadNormalizadaV2, ResultsStreamConsumer
    from app.workers.dlq_replayer import DLQReplayer, crear_router_dlq_replayer
    from app.orchestrator.pipeline_bridge import AsyncTelegramNotifier, OpenClawPipelineBridge
    from app.api.routes.execution_sandbox import TelegramExecutionGuard
    from app.api.routes.sources_health_router import crear_router_sources_health
except ImportError:  # pragma: no cover - soporte para ejecución directa en raíz de openclaw/
    from app.v2.firecrawl_batch_v2 import FirecrawlBatchV2Orchestrator  # type: ignore[no-redef]
    from app.v2.hud_fmr_cache import HudFmrOracle  # type: ignore[no-redef]
    from app.v2.platform_metrics import (  # type: ignore[no-redef]
        CATALOGO_9_PLATAFORMAS,
        PlatformMetricsCollector,
        crear_router_platform_metrics,
    )
    from app.v2.results_stream_worker import PropiedadNormalizadaV2, ResultsStreamConsumer  # type: ignore[no-redef]
    from app.v2.dlq_replayer import DLQReplayer, crear_router_dlq_replayer  # type: ignore[no-redef]
    from app.v2.pipeline_bridge import AsyncTelegramNotifier, OpenClawPipelineBridge  # type: ignore[no-redef]
    from app.v2.execution_sandbox import TelegramExecutionGuard  # type: ignore[no-redef]
    from app.v2.sources_health_router import crear_router_sources_health  # type: ignore[no-redef]

logger = logging.getLogger("OpenClaw.WireV2")


def inferir_plataforma_desde_url(url_o_id: str) -> str:
    """Identifica cuál de las 9 plataformas originó la propiedad a partir de su URL."""
    texto = (url_o_id or "").lower()
    for plataforma in CATALOGO_9_PLATAFORMAS:
        if plataforma in texto:
            return plataforma
    if "coldwellbanker" in texto:
        return "coldwell"
    return "otra"


@dataclass
class OpenClawV2Runtime:
    batch_orchestrator: FirecrawlBatchV2Orchestrator
    results_consumer: ResultsStreamConsumer
    pipeline_bridge: OpenClawPipelineBridge
    hud_fmr_oracle: HudFmrOracle
    metrics_collector: PlatformMetricsCollector
    dlq_replayer: DLQReplayer
    execution_guard: TelegramExecutionGuard
    sources_health_router: APIRouter
    metrics_router: APIRouter
    dlq_router: APIRouter

    def montar_rutas_observabilidad(self, app: FastAPI) -> None:
        """Registra los tres routers de observabilidad v2.1 en una instancia FastAPI."""
        app.include_router(self.sources_health_router)
        app.include_router(self.metrics_router)
        app.include_router(self.dlq_router)


def ensamblar_runtime_v2(
    *,
    redis_client: Any,
    graph_runner: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    health_manager: Any | None = None,
    firecrawl_api_key: str | None = None,
    firecrawl_webhook_url: str | None = None,
    firecrawl_http_client: httpx.AsyncClient | None = None,
    hud_api_token: str | None = None,
    hud_http_client: httpx.AsyncClient | None = None,
    telegram_bot_token: str | None = None,
    telegram_chat_id: str | None = None,
    max_price_prefilter: float = 150_000.0,
) -> OpenClawV2Runtime:
    """Construye y conecta todas las piezas del pipeline OpenClaw v2.1 con inyección limpia."""
    fc_key = firecrawl_api_key or os.getenv("FIRECRAWL_API_KEY", "")
    fc_webhook = firecrawl_webhook_url or os.getenv(
        "OPENCLAW_FIRECRAWL_WEBHOOK_URL",
        "https://api.jeikeisolutions.com/v1/openclaw/webhooks/firecrawl",
    )
    tg_token = telegram_bot_token or os.getenv("TELEGRAM_BOT_TOKEN", "")
    tg_chat = telegram_chat_id or os.getenv("TELEGRAM_CHAT_ID", "")

    notifier = (
        AsyncTelegramNotifier(bot_token=tg_token, chat_id=tg_chat)
        if tg_token and tg_chat
        else None
    )

    hud_oracle = HudFmrOracle(
        redis_client=redis_client,
        hud_api_token=hud_api_token,
        client=hud_http_client,
    )
    metrics_collector = PlatformMetricsCollector(redis_client=redis_client)
    dlq_replayer = DLQReplayer(redis_client=redis_client)

    bridge = OpenClawPipelineBridge(
        redis_client=redis_client,
        graph_runner=graph_runner,
        notifier=notifier,
    )

    async def _procesar_propiedad_enriquecida(propiedad: PropiedadNormalizadaV2) -> None:
        inicio = time.perf_counter()
        prop_enriquecida, _ = await hud_oracle.enriquecer_propiedad(propiedad)
        evaluacion = await bridge.procesar_propiedad(prop_enriquecida)
        elapsed_ms = (time.perf_counter() - inicio) * 1000.0

        await metrics_collector.registrar_evento(
            plataforma=inferir_plataforma_desde_url(prop_enriquecida.id_plataforma_origen),
            fuente_extraccion=prop_enriquecida.fuente_extraccion,
            es_duplicado=evaluacion.es_duplicado,
            bajada_precio=evaluacion.bajada_precio_usd > 0,
            aprobada_grafo=evaluacion.aprobada_para_grafo,
            latency_ms=elapsed_ms,
        )

    consumer = ResultsStreamConsumer(
        redis_client=redis_client,
        on_property=_procesar_propiedad_enriquecida,
        max_price_prefilter=max_price_prefilter,
    )
    batch_orch = FirecrawlBatchV2Orchestrator(
        api_key=fc_key,
        webhook_url=fc_webhook,
        health_manager=health_manager,
        client=firecrawl_http_client,
    )
    exec_guard = TelegramExecutionGuard(redis_client=redis_client)

    sources_health_router = crear_router_sources_health(redis_client=redis_client)
    metrics_router = crear_router_platform_metrics(metrics_collector)
    dlq_router = crear_router_dlq_replayer(dlq_replayer)

    logger.info(
        "Runtime OpenClaw v2.1 ensamblado (prefiltro=$%.0f, HUD FMR + Metrics + DLQ activos)",
        max_price_prefilter,
    )
    return OpenClawV2Runtime(
        batch_orchestrator=batch_orch,
        results_consumer=consumer,
        pipeline_bridge=bridge,
        hud_fmr_oracle=hud_oracle,
        metrics_collector=metrics_collector,
        dlq_replayer=dlq_replayer,
        execution_guard=exec_guard,
        sources_health_router=sources_health_router,
        metrics_router=metrics_router,
        dlq_router=dlq_router,
    )
