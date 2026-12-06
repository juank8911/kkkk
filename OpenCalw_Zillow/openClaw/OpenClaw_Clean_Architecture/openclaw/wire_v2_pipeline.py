"""Ensamblador E2E del pipeline OpenClaw v2 (`wire_v2_pipeline.py`).

Conecta en un único contenedor de dependencias:
1. `FirecrawlBatchV2Orchestrator` (despacho JSON Schema + Markdown para 9 plataformas).
2. `ResultsStreamConsumer` (consumo de `openclaw:streams:resultados` con drenaje `"0"` -> `">"` y DLQ).
3. `OpenClawPipelineBridge` (deduplicación con radar de bajada de precio + compuerta cuantitativa).
4. `AsyncTelegramNotifier` (alertas asíncronas sin bloqueo) + `TelegramExecutionGuard` (2FA sandbox).
5. `crear_router_sources_health` (endpoint `/v1/openclaw/observability/sources-health`).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from fastapi import APIRouter

try:
    from app.services.firecrawl_batch_v2 import FirecrawlBatchV2Orchestrator
    from app.workers.results_stream_worker import ResultsStreamConsumer
    from app.orchestrator.pipeline_bridge import AsyncTelegramNotifier, OpenClawPipelineBridge
    from app.api.routes.execution_sandbox import TelegramExecutionGuard
    from app.api.routes.sources_health_router import crear_router_sources_health
except ImportError:  # pragma: no cover - soporte para ejecución directa en raíz de openclaw/
    from firecrawl_batch_v2 import FirecrawlBatchV2Orchestrator  # type: ignore[no-redef]
    from results_stream_worker import ResultsStreamConsumer  # type: ignore[no-redef]
    from pipeline_bridge import AsyncTelegramNotifier, OpenClawPipelineBridge  # type: ignore[no-redef]
    from execution_sandbox import TelegramExecutionGuard  # type: ignore[no-redef]
    from sources_health_router import crear_router_sources_health  # type: ignore[no-redef]

logger = logging.getLogger("OpenClaw.WireV2")


@dataclass
class OpenClawV2Runtime:
    batch_orchestrator: FirecrawlBatchV2Orchestrator
    results_consumer: ResultsStreamConsumer
    pipeline_bridge: OpenClawPipelineBridge
    execution_guard: TelegramExecutionGuard
    sources_health_router: APIRouter


def ensamblar_runtime_v2(
    *,
    redis_client: Any,
    graph_runner: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    health_manager: Any | None = None,
    firecrawl_api_key: str | None = None,
    firecrawl_webhook_url: str | None = None,
    telegram_bot_token: str | None = None,
    telegram_chat_id: str | None = None,
    max_price_prefilter: float = 150_000.0,
) -> OpenClawV2Runtime:
    """Construye y conecta todas las piezas del pipeline v2 con inyección limpia."""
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

    bridge = OpenClawPipelineBridge(
        redis_client=redis_client,
        graph_runner=graph_runner,
        notifier=notifier,
    )
    consumer = ResultsStreamConsumer(
        redis_client=redis_client,
        on_property=bridge.procesar_propiedad,
        max_price_prefilter=max_price_prefilter,
    )
    batch_orch = FirecrawlBatchV2Orchestrator(
        api_key=fc_key,
        webhook_url=fc_webhook,
        health_manager=health_manager,
    )
    exec_guard = TelegramExecutionGuard(redis_client=redis_client)
    health_router = crear_router_sources_health(redis_client=redis_client)

    logger.info("Runtime OpenClaw v2 ensamblado correctamente (prefiltro=$%.0f)", max_price_prefilter)
    return OpenClawV2Runtime(
        batch_orchestrator=batch_orch,
        results_consumer=consumer,
        pipeline_bridge=bridge,
        execution_guard=exec_guard,
        sources_health_router=health_router,
    )
