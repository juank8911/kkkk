"""Entrypoint de producción FastAPI con `lifespan` para OpenClaw v2.2 (`main_v2.py`).

Integra en un único servidor ASGI:
- Ciclo de vida (`lifespan`) que inicializa Redis, PostgreSQL (`AsyncPropertyRepository`),
  `OpenClawV2Runtime` y arranca `ResultsStreamConsumer` en segundo plano con apagado limpio.
- Montaje de routers de observabilidad v2.1 (`/sources-health`, `/metrics`, `/dlq`, `/dlq/replay`),
  historial de caídas de precio (`/v1/openclaw/observability/price-drops`),
  webhook Telegram 2FA en modo `sandbox` (`/v1/webhook/telegram-comando`),
  y servicio del panel web (`GET /panel` -> `panel_v2.html`).
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Awaitable, Callable

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse

try:
    from app.core.wire_v2_pipeline import (
        OpenClawV2Runtime,
        ensamblar_runtime_v2,
        inferir_plataforma_desde_url,
    )
    from app.api.routes.execution_sandbox import procesar_comando_telegram
    from app.repositories.property_repository import AsyncPropertyRepository
    from app.orchestrator.pipeline_bridge import generar_fingerprint_propiedad
except ImportError:  # pragma: no cover - soporte para ejecución directa en raíz de openclaw/
    from wire_v2_pipeline import (  # type: ignore[no-redef]
        OpenClawV2Runtime,
        ensamblar_runtime_v2,
        inferir_plataforma_desde_url,
    )
    from execution_sandbox import procesar_comando_telegram  # type: ignore[no-redef]
    from property_repository import AsyncPropertyRepository  # type: ignore[no-redef]
    from pipeline_bridge import generar_fingerprint_propiedad  # type: ignore[no-redef]

logger = logging.getLogger("OpenClaw.MainV2")


async def _default_graph_runner(estado: dict[str, Any]) -> dict[str, Any]:
    """Runner por defecto si no se inyecta un grafo LangGraph compilado."""
    cap_rate = float(estado.get("cap_rate_pre_score") or 0.0)
    dscr = float(estado.get("dscr_pre_score") or 0.0)
    veredicto = "comprar" if (cap_rate >= 0.08 and dscr >= 1.20) else "revisar"
    return {"veredicto": veredicto, "cap_rate": cap_rate, "dscr": dscr}


def _resolver_panel_html(panel_path: Path | None = None) -> Path:
    candidatos = [
        panel_path,
        Path(__file__).resolve().parent / "panel_v2.html",
        Path.cwd() / "panel_v2.html",
        Path.cwd() / "static" / "panel_v2.html",
    ]
    for path in candidatos:
        if path and path.exists():
            return path
    return Path("panel_v2.html")


def crear_app_v2(
    *,
    redis_client: Any | None = None,
    repository: AsyncPropertyRepository | None = None,
    graph_runner: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
    start_background_worker: bool = True,
    panel_path: Path | None = None,
) -> FastAPI:
    """Fábrica principal de la aplicación FastAPI OpenClaw v2.2."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        own_redis = False
        active_redis = redis_client
        if active_redis is None:
            import redis.asyncio as aioredis  # type: ignore[import-untyped]

            redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
            active_redis = aioredis.from_url(redis_url, decode_responses=False)
            own_redis = True

        own_repo = False
        active_repo = repository
        if active_repo is None and os.getenv("DATABASE_URL", "").strip():
            active_repo = AsyncPropertyRepository.from_database_url(os.environ["DATABASE_URL"])
            own_repo = True

        if active_repo is not None:
            await active_repo.inicializar_esquema()

        base_graph = graph_runner or _default_graph_runner

        async def _graph_con_persistencia(estado: dict[str, Any]) -> dict[str, Any]:
            resultado = await base_graph(estado)
            if active_repo is not None:
                fp = str(
                    estado.get("propiedad_id")
                    or generar_fingerprint_propiedad(
                        str(estado.get("ubicacion", "")),
                        str(estado.get("condado", "")),
                    )
                )
                await active_repo.registrar_propiedad_y_precio(
                    fingerprint=fp,
                    job_id=str(estado.get("job_id", "unknown")),
                    ubicacion=str(estado.get("ubicacion", "Sin dirección")),
                    precio_usd=float(estado.get("precio_usd", 0.0)),
                    ingreso_anual_estimado=float(estado.get("ingreso_anual_estimado", 0.0)),
                    condado=str(estado.get("condado", "desconocido")),
                    plataforma=inferir_plataforma_desde_url(str(estado.get("url_origen", ""))),
                    url_origen=str(estado.get("url_origen", "")),
                )
                await active_repo.registrar_veredicto(
                    fingerprint=fp,
                    job_id=str(estado.get("job_id", "unknown")),
                    veredicto=str(resultado.get("veredicto", "revisar")),
                    cap_rate_estimado=float(estado.get("cap_rate_pre_score", 0.0)),
                    dscr_estimado=float(estado.get("dscr_pre_score", 0.0)),
                    detalle=resultado,
                )
            return resultado

        runtime: OpenClawV2Runtime = ensamblar_runtime_v2(
            redis_client=active_redis,
            graph_runner=_graph_con_persistencia,
        )
        runtime.montar_rutas_observabilidad(app)

        app.state.redis = active_redis
        app.state.repository = active_repo
        app.state.runtime = runtime

        stop_event = asyncio.Event()
        worker_task: asyncio.Task[Any] | None = None
        if start_background_worker:
            worker_task = asyncio.create_task(
                runtime.results_consumer.iniciar_bucle(stop_event=stop_event),
                name="openclaw-results-stream-worker",
            )
            logger.info("Worker de resultados iniciado en segundo plano.")

        try:
            yield
        finally:
            stop_event.set()
            if worker_task is not None:
                worker_task.cancel()
                try:
                    await worker_task
                except asyncio.CancelledError:
                    pass
                logger.info("Worker de resultados detenido limpiamente.")

            if own_repo and active_repo is not None:
                await active_repo.cerrar()
            if own_redis and hasattr(active_redis, "aclose"):
                await active_redis.aclose()

    app = FastAPI(
        title="OpenClaw v2.2 Real Estate Engine",
        version="2.2.0",
        lifespan=lifespan,
    )

    @app.get("/health", tags=["Sistema"])
    async def healthcheck() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "2.2.0",
            "persistence_enabled": getattr(app.state, "repository", None) is not None,
            "execution_mode": os.getenv("OPENCLAW_EXECUTION_MODE", "sandbox"),
        }

    @app.get("/v1/openclaw/observability/price-drops", tags=["Observabilidad"])
    async def listar_caidas_precio(limit: int = 20) -> dict[str, Any]:
        repo: AsyncPropertyRepository | None = getattr(app.state, "repository", None)
        if repo is None:
            return {"persistence_enabled": False, "items": []}
        items = await repo.listar_mayores_caidas(limit=max(1, min(100, limit)))
        return {"persistence_enabled": True, "count": len(items), "items": items}

    @app.post("/v1/webhook/telegram-comando", tags=["Execution"])
    async def telegram_comando(
        request: Request,
        x_telegram_bot_api_secret_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        runtime: OpenClawV2Runtime = app.state.runtime
        payload = await request.json()
        resultado = await procesar_comando_telegram(
            payload=payload,
            secret_header=x_telegram_bot_api_secret_token,
            guard=runtime.execution_guard,
        )
        repo: AsyncPropertyRepository | None = getattr(app.state, "repository", None)
        if repo is not None and resultado.get("status") in {
            "simulated_sandbox",
            "queued_for_custody_signoff",
        }:
            chat_id = str(((payload.get("message") or {}).get("chat") or {}).get("id") or "")
            await repo.registrar_auditoria_ejecucion(
                order_id=resultado["order_id"],
                propiedad_id=resultado["propiedad_id"],
                chat_id=chat_id,
                monto_usd=float(resultado["monto_usd"]),
                destino=str(resultado["destino"]),
                modo=os.getenv("OPENCLAW_EXECUTION_MODE", "sandbox"),
                estado=resultado["status"],
                funds_moved=bool(resultado.get("funds_moved", False)),
            )
        return resultado

    @app.get("/panel", response_class=HTMLResponse, tags=["Panel"])
    async def servir_panel() -> HTMLResponse:
        target = _resolver_panel_html(panel_path)
        if not target.exists():
            raise HTTPException(status_code=404, detail="panel_v2.html no encontrado.")
        return HTMLResponse(content=target.read_text(encoding="utf-8"))

    return app


app = crear_app_v2(start_background_worker=os.getenv("OPENCLAW_DISABLE_WORKER", "0") != "1")
