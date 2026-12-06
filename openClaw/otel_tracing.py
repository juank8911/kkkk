"""Instrumentación OpenTelemetry para trazabilidad distribuida E2E en OpenClaw.

Propaga el contexto W3C (`traceparent`) desde el API Gateway (FastAPI) a través
de Redis Streams hasta los workers asíncronos y el receptor de webhooks de Firecrawl.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Any, Iterator

logger = logging.getLogger("OpenClaw.Telemetry.OTel")

try:
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.propagate import extract, inject
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    OTEL_AVAILABLE = True
except ImportError:  # pragma: no cover - fallback seguro si OTel no está instalado
    OTEL_AVAILABLE = False
    trace = None  # type: ignore[assignment]


class _NoOpSpan:
    def set_attribute(self, key: str, value: Any) -> None:
        return None

    def record_exception(self, exc: BaseException) -> None:
        return None


def configurar_opentelemetry(
    service_name: str = "openclaw-ingestion",
    otlp_endpoint: str | None = None,
) -> bool:
    """Inicializa el TracerProvider OTLP una sola vez. Retorna True si quedó activo."""
    if not OTEL_AVAILABLE:
        logger.warning("OpenTelemetry no instalado; trazabilidad en modo no-op.")
        return False

    endpoint = otlp_endpoint or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "")
    resource = Resource.create(
        {
            "service.name": service_name,
            "deployment.environment": os.getenv("OPENCLAW_ENV", "production"),
        }
    )
    provider = TracerProvider(resource=resource)

    if endpoint:
        exporter = OTLPSpanExporter(endpoint=f"{endpoint.rstrip('/')}/v1/traces")
        provider.add_span_processor(BatchSpanProcessor(exporter))
        logger.info("OpenTelemetry OTLP activo hacia %s", endpoint)
    else:
        logger.info("OpenTelemetry activo sin endpoint OTLP (solo propagación local).")

    trace.set_tracer_provider(provider)
    return True


def inyectar_contexto_en_stream(fields: dict[str, str]) -> dict[str, str]:
    """Inyecta `traceparent`/`tracestate` en los campos de un mensaje Redis Stream."""
    enriched = dict(fields)
    if not OTEL_AVAILABLE:
        return enriched

    carrier: dict[str, str] = {}
    inject(carrier)
    for key in ("traceparent", "tracestate"):
        if key in carrier:
            enriched[key] = carrier[key]
    return enriched


def extraer_contexto_de_stream(fields: dict[Any, Any]) -> Any:
    """Extrae el contexto de traza padre desde un mensaje Redis Stream (bytes o str)."""
    if not OTEL_AVAILABLE:
        return None

    carrier: dict[str, str] = {}
    for raw_k, raw_v in fields.items():
        k = raw_k.decode("utf-8") if isinstance(raw_k, bytes) else str(raw_k)
        if k in ("traceparent", "tracestate"):
            v = raw_v.decode("utf-8") if isinstance(raw_v, bytes) else str(raw_v)
            carrier[k] = v
    return extract(carrier)


@contextmanager
def iniciar_span_openclaw(
    nombre_span: str,
    *,
    job_id: str | None = None,
    plataforma: str | None = None,
    parent_fields: dict[Any, Any] | None = None,
) -> Iterator[Any]:
    """Context manager unificado para trazar etapas del pipeline con `job_id`."""
    if not OTEL_AVAILABLE:
        yield _NoOpSpan()
        return

    tracer = trace.get_tracer("openclaw.pipeline")
    parent_ctx = extraer_contexto_de_stream(parent_fields) if parent_fields else None

    with tracer.start_as_current_span(nombre_span, context=parent_ctx) as span:
        if job_id:
            span.set_attribute("openclaw.job_id", job_id)
        if plataforma:
            span.set_attribute("openclaw.plataforma", plataforma.lower())
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            raise
