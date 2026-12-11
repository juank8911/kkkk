"""Entrypoint de producción FastAPI con `lifespan` para OpenClaw v2.2 (`main_v2.py`).

Integra en un único servidor ASGI:
- Ciclo de vida (`lifespan`) con inicialización de Redis, PostgreSQL (`AsyncPropertyRepository`),
  ensamblaje de `OpenClawV2Runtime` y ejecución en segundo plano de `ResultsStreamConsumer`
  con apagado ordenado (`stop_event`).
- Routers de observabilidad v2.1 (`/sources-health`, `/metrics`, `/dlq`, `/dlq/replay`).
- Búsqueda multi-plataforma Firecrawl v2 (`/v1/openclaw/search` + `GET /v1/openclaw/search/{batch_id}`)
  con evasión WAF (`auto`/`enhanced`), `changeTracking`, `checkPromptInjection` y guardia `X-API-Key`.
- Endpoints de persistencia duradera (`/v1/openclaw/properties/{fingerprint}/price-history` y
  `/v1/openclaw/execution/audit`).
- Webhook Telegram 2FA endurecido (`/v1/webhook/telegram-comando`) con registro en bitácora.
- Panel de control en tiempo real servido en `GET /panel` (`panel_v2.html`).
"""

from __future__ import annotations

import asyncio
import hmac
import inspect
import logging
import os
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.v2.results_stream_worker import PropiedadNormalizadaV2
from app.v2.firecrawl_batch_v2 import FirecrawlBatchV2Orchestrator
from app.v2.firecrawl_webhook import router as firecrawl_webhook_router

try:
    from app.core.wire_v2_pipeline import OpenClawV2Runtime, ensamblar_runtime_v2
    from app.api.routes.execution_sandbox import procesar_comando_telegram
    from app.repositories.property_repository import (
        AsyncPropertyRepository,
        InMemoryPropertyRepository,
    )
except ImportError:  # pragma: no cover - soporte para ejecución directa en raíz de openclaw/
    from app.v2.wire_v2_pipeline import OpenClawV2Runtime, ensamblar_runtime_v2  # type: ignore[no-redef]
    from app.v2.execution_sandbox import procesar_comando_telegram  # type: ignore[no-redef]
    from app.v2.property_repository import (  # type: ignore[no-redef]
        AsyncPropertyRepository,
        InMemoryPropertyRepository,
    )

logger = logging.getLogger("OpenClaw.MainV2")

PANEL_SEARCH_PATHS: tuple[Path, ...] = (
    Path(__file__).resolve().parent / "panel_v2.html",
    Path(__file__).resolve().parent.parent / "panel_v2.html",
    Path.cwd() / "panel_v2.html",
)

MAX_AGE_SOFT_CAP_MS = 604_800_000  # 7 días (límite suave recomendado en Firecrawl v2)


def _verificar_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    """Protege endpoints sensibles con `X-API-Key` en tiempo constante si `OPENCLAW_API_KEY` está definida."""
    esperada = os.getenv("OPENCLAW_API_KEY", "").strip()
    if not esperada:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key.strip(), esperada):
        raise HTTPException(status_code=401, detail="X-API-Key inválida o ausente.")


async def _default_graph_runner(estado: dict[str, Any]) -> dict[str, Any]:
    """Fallback determinista si aún no se inyecta el grafo compilado de LangGraph."""
    cap = float(estado.get("cap_rate_pre_score") or 0.0)
    dscr = float(estado.get("dscr_pre_score") or 0.0)
    veredicto = "comprar" if (cap >= 0.08 and dscr >= 1.20) else "revisar"
    return {"veredicto": veredicto, "origen": "default_quant_fallback"}


def _cargar_html_panel() -> str:
    for path in PANEL_SEARCH_PATHS:
        if path.exists():
            return path.read_text(encoding="utf-8")
    return "<h1>OpenClaw v2.2</h1><p>panel_v2.html no encontrado en el directorio de despliegue.</p>"


def _resolver_redis_desde_env() -> Any:
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    import redis.asyncio as aioredis  # type: ignore[import-not-found]

    return aioredis.from_url(redis_url, decode_responses=False)


def _resolver_repo_desde_env() -> Any:
    db_url = os.getenv("DATABASE_URL", "").strip()
    if db_url:
        return AsyncPropertyRepository.from_url(db_url)
    logger.warning("DATABASE_URL no definida; iniciando con InMemoryPropertyRepository.")
    return InMemoryPropertyRepository()


class SearchV2Request(BaseModel):
    query: str = Field(..., min_length=2)
    plataformas: list[str] | None = None
    max_concurrency: int = Field(default=5, ge=1, le=20)
    job_id: str | None = None
    proxy: str = Field(
        default="auto",
        description="basic | auto (default recomendado) | enhanced (evasión WAF sin recargo en Firecrawl v2)",
    )
    max_age_ms: int = Field(default=21_600_000, ge=0, le=MAX_AGE_SOFT_CAP_MS)
    enable_change_tracking: bool = Field(
        default=False,
        description="Activa diff git-diff persistente en Firecrawl v2 para detectar caídas de precio.",
    )
    change_tracking_tag: str = Field(default="openclaw_section8_v2", max_length=64)
    check_prompt_injection: bool = Field(
        default=True,
        description="Activa escaneo anti-prompt-injection nativo en Firecrawl v2.",
    )


class PipelineV2Request(BaseModel):
    propiedad: PropiedadNormalizadaV2
    crear_borrador_2fa: bool = True
    chat_id: str | None = None
    monto_oferta_usd: float | None = Field(default=None, gt=0)
    destino: str = "escrow_title_company"


def crear_app_v2(
    *,
    redis_client: Any | None = None,
    property_repo: Any | None = None,
    graph_runner: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
    health_manager: Any | None = None,
    enable_background_worker: bool | None = None,
) -> FastAPI:
    """Fábrica principal de la aplicación FastAPI OpenClaw v2.2."""

    worker_enabled = (
        enable_background_worker
        if enable_background_worker is not None
        else os.getenv("OPENCLAW_ENABLE_BACKGROUND_WORKER", "true").strip().lower() == "true"
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owns_redis = redis_client is None
        owns_repo = property_repo is None

        active_redis = redis_client if redis_client is not None else _resolver_redis_desde_env()
        active_repo = property_repo if property_repo is not None else _resolver_repo_desde_env()
        await active_repo.init_schema()

        base_graph = graph_runner or _default_graph_runner

        async def _graph_con_persistencia(estado: dict[str, Any]) -> dict[str, Any]:
            fp = str(estado.get("propiedad_id") or "")
            if fp:
                await active_repo.upsert_propiedad_y_registrar_precio(
                    fingerprint=fp,
                    ubicacion=str(estado.get("ubicacion") or "Sin dirección"),
                    precio_usd=float(estado.get("precio_usd") or 0.0),
                    plataforma=str(estado.get("url_origen") or "otra")[:64],
                    url_origen=str(estado.get("url_origen") or ""),
                    condado=str(estado.get("condado") or "desconocido"),
                    ingreso_anual_estimado=float(estado.get("ingreso_anual_estimado") or 0.0),
                )
            resultado = await base_graph(estado)
            if fp:
                await active_repo.registrar_veredicto_langgraph(
                    fingerprint=fp,
                    veredicto=str(resultado.get("veredicto") or "revisar"),
                    cap_rate_estimado=float(estado.get("cap_rate_pre_score") or 0.0),
                    dscr_estimado=float(estado.get("dscr_pre_score") or 0.0),
                )
            return resultado

        runtime: OpenClawV2Runtime = ensamblar_runtime_v2(
            redis_client=active_redis,
            graph_runner=_graph_con_persistencia,
            health_manager=health_manager,
        )
        runtime.montar_rutas_observabilidad(app)

        app.state.redis = active_redis
        app.state.repo = active_repo
        app.state.runtime = runtime
        app.state.started_at = datetime.now(timezone.utc).isoformat()

        stop_event = asyncio.Event()
        worker_task: asyncio.Task[Any] | None = None
        if worker_enabled:
            worker_task = asyncio.create_task(
                runtime.results_consumer.iniciar_bucle(stop_event),
                name="openclaw-results-stream-worker",
            )
            logger.info("Worker de resultados iniciado en segundo plano.")

        try:
            yield
        finally:
            stop_event.set()
            if worker_task is not None:
                worker_task.cancel()
                with suppress(asyncio.CancelledError):
                    await worker_task
            if owns_repo:
                await active_repo.close()
            if owns_redis and hasattr(active_redis, "aclose"):
                await active_redis.aclose()
            logger.info("OpenClaw v2.2 detenido de forma ordenada.")

    app = FastAPI(
        title="OpenClaw Real Estate Intelligence API",
        version="2.2.0",
        lifespan=lifespan,
    )
    app.include_router(firecrawl_webhook_router)

    @app.post("/v1/openclaw/search", tags=["Scraping"], dependencies=[Depends(_verificar_api_key)])
    async def search_9_plataformas_v2(body: SearchV2Request, request: Request) -> dict[str, Any]:
        """Despacha búsqueda en las 9 plataformas mediante Firecrawl v2 + circuito de salud."""
        runtime: OpenClawV2Runtime = request.app.state.runtime
        api_key = os.getenv("FIRECRAWL_API_KEY", "").strip()
        if not api_key:
            raise HTTPException(status_code=503, detail="FIRECRAWL_API_KEY no configurada en el servidor.")
        webhook_url = os.getenv(
            "FIRECRAWL_WEBHOOK_URL",
            "https://jeikeisolutions.com/accountari/v1/openclaw/webhooks/firecrawl",
        ).strip()
        job_id = body.job_id or f"v2-{uuid4().hex[:10]}"
        orch = FirecrawlBatchV2Orchestrator(
            api_key=api_key,
            webhook_url=webhook_url,
            health_manager=runtime.health_manager,
        )

        # Paso retrocompatible de parámetros nuevos solo si el orquestador desplegado los soporta
        kwargs: dict[str, Any] = {
            "job_id": job_id,
            "query": body.query,
            "plataformas": body.plataformas,
            "max_concurrency": body.max_concurrency,
        }
        sig_params = inspect.signature(orch.despachar_barrido_9_plataformas).parameters
        extras = {
            "max_age_ms": body.max_age_ms,
            "proxy": body.proxy,
            "enable_change_tracking": body.enable_change_tracking,
            "change_tracking_tag": body.change_tracking_tag,
            "check_prompt_injection": body.check_prompt_injection,
        }
        for k, v in extras.items():
            if k in sig_params:
                kwargs[k] = v

        try:
            return await orch.despachar_barrido_9_plataformas(**kwargs)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/v1/openclaw/search/{batch_id}", tags=["Scraping"], dependencies=[Depends(_verificar_api_key)])
    async def consultar_estado_busqueda_v2(batch_id: str) -> dict[str, Any]:
        """Consulta el estado de un lote Firecrawl v2 (`GET /v2/batch/scrape/{batch_id}`)."""
        api_key = os.getenv("FIRECRAWL_API_KEY", "").strip()
        if not api_key:
            raise HTTPException(status_code=503, detail="FIRECRAWL_API_KEY no configurada en el servidor.")
        webhook_url = os.getenv(
            "FIRECRAWL_WEBHOOK_URL",
            "https://jeikeisolutions.com/accountari/v1/openclaw/webhooks/firecrawl",
        ).strip()
        orch = FirecrawlBatchV2Orchestrator(api_key=api_key, webhook_url=webhook_url)
        if not hasattr(orch, "consultar_estado_batch"):
            raise HTTPException(
                status_code=501,
                detail="Actualiza app/v2/firecrawl_batch_v2.py para habilitar consultar_estado_batch.",
            )
        try:
            return await orch.consultar_estado_batch(batch_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/v1/openclaw/pipeline", tags=["Pipeline"], dependencies=[Depends(_verificar_api_key)])
    async def ejecutar_pipeline_v2(body: PipelineV2Request, request: Request) -> dict[str, Any]:
        """Evalúa filtro cuantitativo (Cap Rate / DSCR) y genera borrador 2FA si es aprobada."""
        runtime: OpenClawV2Runtime = request.app.state.runtime
        evaluacion = await runtime.pipeline_bridge.procesar_propiedad(body.propiedad)
        borrador_2fa: dict[str, Any] | None = None
        if evaluacion.aprobada_para_grafo and body.crear_borrador_2fa:
            chat_id = (body.chat_id or os.getenv("TG_CHAT_ID", "0")).strip()
            monto = float(body.monto_oferta_usd or body.propiedad.precio_usd)
            borrador_2fa = await runtime.execution_guard.solicitar_compra(
                chat_id=chat_id,
                propiedad_id=evaluacion.fingerprint,
                monto_usd=monto,
                destino=body.destino,
            )
        return {
            "evaluacion": evaluacion.model_dump(),
            "borrador_2fa": borrador_2fa,
        }

    @app.get("/healthz", tags=["Sistema"])
    async def healthz(request: Request) -> dict[str, Any]:
        redis_ok = True
        redis_conn = getattr(request.app.state, "redis", None)
        if redis_conn is not None and hasattr(redis_conn, "ping"):
            try:
                await redis_conn.ping()
            except Exception:
                redis_ok = False
        return {
            "status": "ok" if redis_ok else "degraded",
            "version": "2.2.0",
            "redis_connected": redis_ok,
            "started_at": getattr(request.app.state, "started_at", None),
        }

    @app.get("/panel", response_class=HTMLResponse, tags=["Observabilidad"])
    async def panel_observabilidad() -> HTMLResponse:
        return HTMLResponse(content=_cargar_html_panel())

    @app.get("/v1/openclaw/properties/{fingerprint}/price-history", tags=["Persistencia"])
    async def obtener_historial_propiedad(
        fingerprint: str,
        request: Request,
        limit: int = 50,
    ) -> dict[str, Any]:
        repo = request.app.state.repo
        data = await repo.obtener_historial_precios(fingerprint, limit=limit)
        if data is None:
            raise HTTPException(status_code=404, detail="Propiedad no encontrada en historial.")
        return data

    @app.get("/v1/openclaw/execution/audit", tags=["Execution"])
    async def listar_auditoria_ejecucion(request: Request, limit: int = 50) -> dict[str, Any]:
        repo = request.app.state.repo
        entries = await repo.listar_auditoria_ordenes(limit=limit)
        return {"count": len(entries), "items": entries}

    @app.post("/v1/webhook/telegram-comando", tags=["Execution"])
    async def webhook_telegram_comando(
        request: Request,
        x_telegram_bot_api_secret_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        payload = await request.json()
        runtime: OpenClawV2Runtime = request.app.state.runtime
        resultado = await procesar_comando_telegram(
            payload=payload,
            secret_header=x_telegram_bot_api_secret_token,
            guard=runtime.execution_guard,
        )
        if resultado.get("status") in {"simulated_sandbox", "queued_for_custody_signoff"}:
            chat_id = str(((payload.get("message") or {}).get("chat") or {}).get("id") or "")
            await request.app.state.repo.registrar_auditoria_orden(
                order_id=resultado["order_id"],
                propiedad_id=resultado["propiedad_id"],
                chat_id=chat_id,
                monto_usd=float(resultado["monto_usd"]),
                destino=str(resultado["destino"]),
                modo="sandbox" if resultado["status"] == "simulated_sandbox" else "live",
                estado=resultado["status"],
                funds_moved=bool(resultado.get("funds_moved", False)),
            )
        return resultado

    return app


# Instancia lista para `uvicorn main_v2:app --host 0.0.0.0 --port 8000`
app = crear_app_v2()
