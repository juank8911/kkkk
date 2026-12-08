"""Reprocesador controlado de Dead-Letter Queue (`dlq_replayer.py`) para OpenClaw v2.

Permite inspeccionar `openclaw:streams:resultados:dlq`, clasificar errores transitorios
frente a payloads permanentemente corruptos y reinyectar lotes selectivos al stream
principal `openclaw:streams:resultados` con límite estricto de reintentos (`max_retries`)
para evitar bucles infinitos.

Expone endpoints FastAPI para operación desde `panel.html` o JeiKeiStation:
- `GET  /v1/openclaw/observability/dlq`
- `POST /v1/openclaw/observability/dlq/replay`
"""

from __future__ import annotations

import logging
import re
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from fastapi import APIRouter
from pydantic import BaseModel, Field

try:
    from app.core.otel_tracing import iniciar_span_openclaw
except ImportError:  # pragma: no cover - fallback seguro en ejecución aislada
    class _FallbackSpan:
        def set_attribute(self, key: str, value: Any) -> None:
            return None

    @contextmanager
    def iniciar_span_openclaw(
        nombre_span: str,
        *,
        job_id: str | None = None,
        plataforma: str | None = None,
        parent_fields: dict[Any, Any] | None = None,
    ) -> Iterator[Any]:
        yield _FallbackSpan()

logger = logging.getLogger("OpenClaw.DLQReplayer")

RESULTS_STREAM = "openclaw:streams:resultados"
RESULTS_DLQ_STREAM = "openclaw:streams:resultados:dlq"
DEFAULT_MAX_RETRIES = 3

TRANSIENT_ERROR_PATTERNS = re.compile(
    r"(timeout|timed out|429|rate limit|502|503|504|temporarily unavailable|"
    r"connection reset|connection refused|redis|deadlock|network)",
    re.IGNORECASE,
)

PERMANENT_ERROR_PATTERNS = re.compile(
    r"(no se encontró precio válido|jsondecodeerror|expecting value|"
    r"validationerror|field required|input should be)",
    re.IGNORECASE,
)


class ReplayRequest(BaseModel):
    limit: int = Field(default=50, ge=1, le=500)
    max_retries: int = Field(default=DEFAULT_MAX_RETRIES, ge=1, le=10)
    job_id: str | None = Field(default=None, min_length=1, max_length=128)
    force_permanent: bool = Field(default=False)
    dry_run: bool = Field(default=True)


def _decodificar_campos(fields: dict[Any, Any]) -> dict[str, str]:
    decoded: dict[str, str] = {}
    for k, v in fields.items():
        key = k.decode("utf-8") if isinstance(k, bytes) else str(k)
        val = v.decode("utf-8") if isinstance(v, bytes) else str(v)
        decoded[key] = val
    return decoded


def clasificar_error_dlq(error_msg: str) -> str:
    """Clasifica un error registrado en DLQ como `transitorio` o `permanente`."""
    texto = (error_msg or "").strip()
    if TRANSIENT_ERROR_PATTERNS.search(texto):
        return "transitorio"
    if PERMANENT_ERROR_PATTERNS.search(texto):
        return "permanente"
    return "permanente"


class DLQReplayer:
    """Inspecciona y reinyecta de forma controlada mensajes desde la DLQ de resultados."""

    def __init__(
        self,
        redis_client: Any,
        *,
        results_stream: str = RESULTS_STREAM,
        dlq_stream: str = RESULTS_DLQ_STREAM,
        default_max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> None:
        self._redis = redis_client
        self._results_stream = results_stream
        self._dlq_stream = dlq_stream
        self._default_max_retries = default_max_retries

    async def inspeccionar(
        self,
        *,
        limit: int = 50,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        total_dlq = await self._redis.xlen(self._dlq_stream)
        entries = await self._redis.xrange(self._dlq_stream, min="-", max="+", count=limit)

        items: list[dict[str, Any]] = []
        transitorios = 0
        permanentes = 0

        for raw_id, raw_fields in entries or []:
            msg_id = raw_id.decode("utf-8") if isinstance(raw_id, bytes) else str(raw_id)
            fields = _decodificar_campos(raw_fields)
            entry_job_id = fields.get("job_id", "unknown")
            if job_id and entry_job_id != job_id:
                continue

            error_txt = fields.get("error", "")
            categoria = clasificar_error_dlq(error_txt)
            if categoria == "transitorio":
                transitorios += 1
            else:
                permanentes += 1

            retry_count = int(fields.get("retry_count", "0") or 0)
            items.append(
                {
                    "dlq_id": msg_id,
                    "source_message_id": fields.get("source_message_id", ""),
                    "job_id": entry_job_id,
                    "categoria": categoria,
                    "retry_count": retry_count,
                    "error": error_txt[:200],
                }
            )

        return {
            "dlq_stream": self._dlq_stream,
            "total_in_dlq": int(total_dlq or 0),
            "inspected_count": len(items),
            "transient_count": transitorios,
            "permanent_count": permanentes,
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "items": items,
        }

    async def reinyectar_lote(
        self,
        *,
        limit: int = 50,
        max_retries: int | None = None,
        job_id: str | None = None,
        force_permanent: bool = False,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        limite_reintentos = max_retries or self._default_max_retries
        entries = await self._redis.xrange(self._dlq_stream, min="-", max="+", count=limit)

        replayed_ids: list[str] = []
        skipped_permanent: list[str] = []
        skipped_max_retries: list[str] = []
        skipped_job_filter: int = 0

        with iniciar_span_openclaw("worker.dlq.replay_batch", job_id=job_id) as span:
            span.set_attribute("openclaw.dlq.dry_run", dry_run)
            span.set_attribute("openclaw.dlq.limit", limit)

            for raw_id, raw_fields in entries or []:
                msg_id = raw_id.decode("utf-8") if isinstance(raw_id, bytes) else str(raw_id)
                fields = _decodificar_campos(raw_fields)
                entry_job_id = fields.get("job_id", "unknown")

                if job_id and entry_job_id != job_id:
                    skipped_job_filter += 1
                    continue

                retry_count = int(fields.get("retry_count", "0") or 0)
                if retry_count >= limite_reintentos:
                    skipped_max_retries.append(msg_id)
                    continue

                categoria = clasificar_error_dlq(fields.get("error", ""))
                if categoria == "permanente" and not force_permanent:
                    skipped_permanent.append(msg_id)
                    continue

                if not dry_run:
                    nuevo_payload = {
                        "job_id": entry_job_id,
                        "payload": fields.get("raw_payload", "{}"),
                        "retry_count": str(retry_count + 1),
                        "replayed_from_dlq_id": msg_id,
                    }
                    await self._redis.xadd(name=self._results_stream, fields=nuevo_payload)
                    await self._redis.xdel(self._dlq_stream, msg_id)

                replayed_ids.append(msg_id)

            span.set_attribute("openclaw.dlq.replayed_count", len(replayed_ids))
            span.set_attribute("openclaw.dlq.skipped_max_retries", len(skipped_max_retries))

        logger.info(
            "DLQ replay (%s): replayed=%d, skipped_permanent=%d, skipped_max_retries=%d",
            "DRY_RUN" if dry_run else "LIVE",
            len(replayed_ids),
            len(skipped_permanent),
            len(skipped_max_retries),
        )
        return {
            "mode": "dry_run" if dry_run else "executed",
            "target_stream": self._results_stream,
            "max_retries": limite_reintentos,
            "replayed_count": len(replayed_ids),
            "replayed_ids": replayed_ids,
            "skipped_permanent_count": len(skipped_permanent),
            "skipped_max_retries_count": len(skipped_max_retries),
            "skipped_job_filter_count": skipped_job_filter,
        }


def crear_router_dlq_replayer(replayer: DLQReplayer) -> APIRouter:
    """Expone endpoints de inspección y reprocesamiento controlado de la DLQ."""
    router = APIRouter(prefix="/v1/openclaw/observability", tags=["Observabilidad"])

    @router.get("/dlq")
    async def inspeccionar_dlq(limit: int = 50, job_id: str | None = None) -> dict[str, Any]:
        return await replayer.inspeccionar(limit=limit, job_id=job_id)

    @router.post("/dlq/replay")
    async def reprocesar_dlq(req: ReplayRequest) -> dict[str, Any]:
        return await replayer.reinyectar_lote(
            limit=req.limit,
            max_retries=req.max_retries,
            job_id=req.job_id,
            force_permanent=req.force_permanent,
            dry_run=req.dry_run,
        )

    return router
