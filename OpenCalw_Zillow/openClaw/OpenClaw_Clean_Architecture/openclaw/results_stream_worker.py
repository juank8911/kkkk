"""Consumidor resiliente del stream `openclaw:streams:resultados` (Firecrawl v2 Webhook).

Características clave:
- Drenaje obligatorio de mensajes pendientes ("0") antes de leer nuevos (">") para
  evitar pérdida o inanición tras reinicios de contenedores.
- Continuación de trazas distribuidas W3C con OpenTelemetry (`otel_tracing.py`).
- Normalización híbrida (JSON estructurado de Firecrawl v2 + fallback determinista
  en Markdown) hacia `PropiedadNormalizadaV2` antes de invocar LangGraph.
- Enrutamiento a Dead-Letter Queue (`openclaw:streams:resultados:dlq`) acotada con
  MAXLEN aproximado para aislar payloads corruptos sin bloquear el grupo.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from contextlib import contextmanager
from typing import Any, Awaitable, Callable, Iterator

from pydantic import BaseModel, Field, ValidationError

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

logger = logging.getLogger("OpenClaw.ResultsStreamWorker")

RESULTS_STREAM = "openclaw:streams:resultados"
RESULTS_DLQ_STREAM = "openclaw:streams:resultados:dlq"
CONSUMER_GROUP = "openclaw_results_processors"
DLQ_MAXLEN = 5_000

PRICE_RE = re.compile(r"\$\s*([0-9]{2,3}(?:,[0-9]{3})+|[0-9]{5,7})")
RENT_RE = re.compile(r"(?:rent|fmr|est\.?\s*rent)\D{0,15}\$\s*([0-9]{1,2},?[0-9]{3})", re.IGNORECASE)
IMAGE_RE = re.compile(r'https?://[^\s)\"\']+\.(?:jpg|jpeg|png|webp)', re.IGNORECASE)


class PropiedadNormalizadaV2(BaseModel):
    """Contrato normalizado compatible con DatosPropiedadNormalizados y trazabilidad."""

    job_id: str = Field(min_length=1)
    id_plataforma_origen: str = Field(min_length=1)
    ubicacion: str = Field(min_length=1)
    precio_usd: float = Field(gt=0)
    ingreso_anual_estimado: float = Field(default=0.0, ge=0.0)
    imagenes: list[str] = Field(default_factory=list)
    condado: str = Field(default="desconocido")
    latitud: float | None = None
    longitud: float | None = None
    descripcion_cruda: str = Field(default="")
    fuente_extraccion: str = Field(default="json_schema")  # "json_schema" | "markdown_fallback"


def _decodificar_campos(fields: dict[Any, Any]) -> dict[str, str]:
    decoded: dict[str, str] = {}
    for k, v in fields.items():
        key = k.decode("utf-8") if isinstance(k, bytes) else str(k)
        val = v.decode("utf-8") if isinstance(v, bytes) else str(v)
        decoded[key] = val
    return decoded


def normalizar_payload_firecrawl(job_id: str, data: dict[str, Any]) -> PropiedadNormalizadaV2:
    """
    Extrae y valida una propiedad desde el evento `batch_scrape.page` de Firecrawl v2.
    Prioriza JSON estructurado (`json`/`extract`) para evitar consumo de tokens LLM y
    usa extracción determinista sobre `markdown` como respaldo.
    """
    metadata = data.get("metadata") or {}
    source_url = str(data.get("url") or metadata.get("sourceURL") or metadata.get("url") or "").strip()
    markdown = str(data.get("markdown") or "")
    structured = data.get("json") or data.get("extract")

    if isinstance(structured, dict) and structured.get("precio_usd"):
        return PropiedadNormalizadaV2(
            job_id=job_id,
            id_plataforma_origen=str(structured.get("id_plataforma_origen") or source_url),
            ubicacion=str(structured.get("ubicacion") or metadata.get("title") or "Sin dirección"),
            precio_usd=float(structured["precio_usd"]),
            ingreso_anual_estimado=float(structured.get("ingreso_anual_estimado") or 0.0),
            imagenes=list(structured.get("imagenes") or []),
            condado=str(structured.get("condado") or "desconocido"),
            latitud=structured.get("latitud"),
            longitud=structured.get("longitud"),
            descripcion_cruda=str(structured.get("descripcion_cruda") or markdown[:2000]),
            fuente_extraccion="json_schema",
        )

    # Fallback determinista desde Markdown (0 tokens LLM)
    price_match = PRICE_RE.search(markdown)
    if not price_match:
        raise ValueError("No se encontró precio válido en el payload ni en el markdown.")

    precio_usd = float(price_match.group(1).replace(",", ""))
    rent_match = RENT_RE.search(markdown)
    ingreso_anual = float(rent_match.group(1).replace(",", "")) * 12.0 if rent_match else 0.0
    imagenes = IMAGE_RE.findall(markdown)[:15]
    ubicacion = str(metadata.get("title") or metadata.get("ogTitle") or source_url).strip()

    return PropiedadNormalizadaV2(
        job_id=job_id,
        id_plataforma_origen=source_url or f"job:{job_id}",
        ubicacion=ubicacion,
        precio_usd=precio_usd,
        ingreso_anual_estimado=ingreso_anual,
        imagenes=imagenes,
        condado=str(metadata.get("county") or "desconocido"),
        descripcion_cruda=markdown[:2000],
        fuente_extraccion="markdown_fallback",
    )


class ResultsStreamConsumer:
    """Consumidor de Redis Streams con drenaje de pendientes, OTel y DLQ."""

    def __init__(
        self,
        redis_client: Any,
        on_property: Callable[[PropiedadNormalizadaV2], Awaitable[None]],
        *,
        consumer_name: str = "results-worker-1",
        stream_name: str = RESULTS_STREAM,
        dlq_stream: str = RESULTS_DLQ_STREAM,
        group_name: str = CONSUMER_GROUP,
        max_price_prefilter: float = 150_000.0,
    ) -> None:
        self._redis = redis_client
        self._on_property = on_property
        self._consumer_name = consumer_name
        self._stream_name = stream_name
        self._dlq_stream = dlq_stream
        self._group_name = group_name
        self._max_price_prefilter = max_price_prefilter
        self._pending_drained = False

    async def asegurar_grupo(self) -> None:
        try:
            await self._redis.xgroup_create(
                self._stream_name, self._group_name, id="0", mkstream=True
            )
        except Exception:
            pass  # El grupo ya existe

    async def _enviar_a_dlq(self, message_id: str, fields: dict[str, str], error: str) -> None:
        await self._redis.xadd(
            name=self._dlq_stream,
            fields={
                "source_message_id": message_id,
                "job_id": fields.get("job_id", "unknown"),
                "error": error[:500],
                "raw_payload": fields.get("payload", "")[:4000],
            },
            maxlen=DLQ_MAXLEN,
            approximate=True,
        )

    async def procesar_mensaje(self, message_id: str, raw_fields: dict[Any, Any]) -> str:
        fields = _decodificar_campos(raw_fields)
        job_id = fields.get("job_id", "unknown")

        with iniciar_span_openclaw(
            "worker.results.process",
            job_id=job_id,
            parent_fields=raw_fields,
        ) as span:
            try:
                data = json.loads(fields.get("payload", "{}"))
                propiedad = normalizar_payload_firecrawl(job_id, data)
                span.set_attribute("openclaw.extraction_source", propiedad.fuente_extraccion)
                span.set_attribute("openclaw.precio_usd", propiedad.precio_usd)

                if propiedad.precio_usd > self._max_price_prefilter:
                    await self._redis.xack(self._stream_name, self._group_name, message_id)
                    return "descartado_prefiltro"

                await self._on_property(propiedad)
                await self._redis.xack(self._stream_name, self._group_name, message_id)
                return "procesado"

            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                logger.warning("Payload inválido en mensaje %s (job %s): %s", message_id, job_id, exc)
                await self._enviar_a_dlq(message_id, fields, str(exc))
                await self._redis.xack(self._stream_name, self._group_name, message_id)
                return "dlq"

    async def ejecutar_ciclo(self, *, count: int = 10, block_ms: int = 2000) -> list[str]:
        """
        Lee primero mensajes pendientes ("0") del consumidor hasta drenarlos;
        solo entonces cambia a leer mensajes nuevos (">").
        """
        cursor = "0" if not self._pending_drained else ">"
        lectura = await self._redis.xreadgroup(
            groupname=self._group_name,
            consumername=self._consumer_name,
            streams={self._stream_name: cursor},
            count=count,
            block=None if cursor == "0" else block_ms,
        )

        resultados: list[str] = []
        mensajes_en_lote = 0

        for _, entries in lectura or []:
            for raw_id, raw_fields in entries:
                mensajes_en_lote += 1
                msg_id = raw_id.decode("utf-8") if isinstance(raw_id, bytes) else str(raw_id)
                resultados.append(await self.procesar_mensaje(msg_id, raw_fields))

        if cursor == "0" and mensajes_en_lote == 0:
            self._pending_drained = True

        return resultados

    async def iniciar_bucle(self, stop_event: asyncio.Event | None = None) -> None:
        await self.asegurar_grupo()
        while stop_event is None or not stop_event.is_set():
            try:
                await self.ejecutar_ciclo()
            except Exception as exc:
                logger.error("Error en bucle de resultados: %s", exc)
                await asyncio.sleep(2)
