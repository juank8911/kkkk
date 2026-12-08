"""Puente E2E entre `ResultsStreamConsumer` (Firecrawl v2) y el orquestador LangGraph.

Optimizaciones clave:
- Contrato JSON Schema v2 (`FIRECRAWL_PROPERTY_JSON_SCHEMA`) para que Firecrawl v2
  entregue datos tipados directamente y `normalizar_payload_firecrawl` use la ruta
  rápida `json_schema` (0 tokens LLM locales en extracción).
- Deduplicación distribuida en Redis con detección de bajada de precio (`price_drop`):
  si las 9 plataformas devuelven la misma casa, solo se re-evalúa si el precio bajó.
- Compuerta cuantitativa determinista (Regla del 1% / Cap Rate estimado / DSCR) antes
  de invocar visión o agentes pesados de LangGraph.
- Notificador Telegram 100% asíncrono con `httpx.AsyncClient` (sin bloqueos del event loop)
  y continuación de trazas distribuidas OpenTelemetry.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from contextlib import contextmanager
from typing import Any, Awaitable, Callable, Iterator

import httpx
from pydantic import BaseModel, Field

try:
    from app.core.otel_tracing import iniciar_span_openclaw
except ImportError:  # pragma: no cover - fallback en ejecución aislada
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

try:
    from app.workers.results_stream_worker import PropiedadNormalizadaV2
except ImportError:  # pragma: no cover
    from app.v2.results_stream_worker import PropiedadNormalizadaV2  # type: ignore[no-redef]

logger = logging.getLogger("OpenClaw.PipelineBridge")

# Esquema JSON listo para inyectar en Firecrawl v2:
# formats: [{"type": "json", "schema": FIRECRAWL_PROPERTY_JSON_SCHEMA}, "markdown"]
FIRECRAWL_PROPERTY_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "id_plataforma_origen": {"type": "string"},
        "ubicacion": {"type": "string"},
        "precio_usd": {"type": "number"},
        "ingreso_anual_estimado": {"type": "number"},
        "condado": {"type": "string"},
        "imagenes": {"type": "array", "items": {"type": "string"}},
        "latitud": {"type": "number"},
        "longitud": {"type": "number"},
        "descripcion_cruda": {"type": "string"},
    },
    "required": ["ubicacion", "precio_usd"],
}

DEDUP_TTL_SECONDS = 86_400  # 24 horas

_ADDR_ABBREV = {
    r"\bstreet\b": "st",
    r"\bavenue\b": "ave",
    r"\bboulevard\b": "blvd",
    r"\broad\b": "rd",
    r"\bdrive\b": "dr",
    r"\blane\b": "ln",
}


class EvaluacionCuantitativa(BaseModel):
    fingerprint: str
    es_duplicado: bool
    bajada_precio_usd: float = 0.0
    ratio_renta_mensual: float = Field(ge=0.0)
    cap_rate_estimado: float
    dscr_estimado: float
    aprobada_para_grafo: bool
    motivo: str


def generar_fingerprint_propiedad(ubicacion: str, condado: str = "") -> str:
    """Genera un hash canónico resistente a variaciones menores de dirección entre portales."""
    clean = re.sub(r"[^\w\s]", "", ubicacion.lower()).strip()
    clean = re.sub(r"\s+", " ", clean)
    for pattern, repl in _ADDR_ABBREV.items():
        clean = re.sub(pattern, repl, clean)
    base = f"{clean}|{condado.strip().lower()}"
    return hashlib.sha256(base.encode("utf-8")).hexdigest()[:24]


def evaluar_compuerta_cuantitativa(
    propiedad: PropiedadNormalizadaV2,
    *,
    min_rule_of_1pct: float = 0.009,
    min_cap_rate: float = 0.08,
    min_dscr: float = 1.20,
    expense_ratio: float = 0.40,
    annual_debt_constant: float = 0.078,
    ltv: float = 0.75,
) -> tuple[bool, float, float, float, str]:
    """
    Evalúa deterministamente (0 tokens LLM) si la propiedad califica para análisis
    profundo en LangGraph usando Regla del 1%, Cap Rate neto estimado y DSCR.
    """
    precio = propiedad.precio_usd
    renta_anual = propiedad.ingreso_anual_estimado

    # Si el portal no trajo renta estimada, deja pasar al grafo para que el oráculo HUD FMR la resuelva
    if renta_anual <= 0:
        return True, 0.0, 0.0, 0.0, "Sin renta estimada en portal: delegado a oráculo HUD FMR"

    renta_mensual = renta_anual / 12.0
    ratio_1pct = renta_mensual / precio
    noi_anual = renta_anual * (1.0 - expense_ratio)
    cap_rate = noi_anual / precio
    servicio_deuda_anual = (precio * ltv) * annual_debt_constant
    dscr = noi_anual / servicio_deuda_anual if servicio_deuda_anual > 0 else 0.0

    if ratio_1pct < min_rule_of_1pct:
        return (
            False,
            round(ratio_1pct, 4),
            round(cap_rate, 4),
            round(dscr, 2),
            f"Descartada por Regla 1% ({ratio_1pct:.2%} < {min_rule_of_1pct:.2%})",
        )
    if cap_rate < min_cap_rate or dscr < min_dscr:
        return (
            False,
            round(ratio_1pct, 4),
            round(cap_rate, 4),
            round(dscr, 2),
            f"Bajo umbral financiero (Cap {cap_rate:.2%}/{min_cap_rate:.2%}, DSCR {dscr:.2f}/{min_dscr:.2f})",
        )

    return (
        True,
        round(ratio_1pct, 4),
        round(cap_rate, 4),
        round(dscr, 2),
        f"Aprobada para LangGraph (Cap {cap_rate:.2%}, DSCR {dscr:.2f})",
    )


class AsyncTelegramNotifier:
    """Reemplazo asíncrono (httpx) para alertas informativas sin bloquear el worker."""

    def __init__(
        self,
        bot_token: str,
        chat_id: str,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._bot_token = bot_token
        self._chat_id = chat_id
        self._client = client

    async def enviar_alerta(self, mensaje: str) -> bool:
        if not self._bot_token or not self._chat_id:
            return False
        url = f"https://api.telegram.org/bot{self._bot_token}/sendMessage"
        own_client = self._client is None
        client = self._client or httpx.AsyncClient(timeout=8.0)
        try:
            resp = await client.post(
                url,
                json={"chat_id": self._chat_id, "text": mensaje, "parse_mode": "Markdown"},
            )
            resp.raise_for_status()
            return True
        except Exception as exc:
            logger.warning("Fallo enviando alerta Telegram asíncrona: %s", exc)
            return False
        finally:
            if own_client:
                await client.aclose()


class OpenClawPipelineBridge:
    """
    Callback `on_property` listo para inyectarse en `ResultsStreamConsumer`.
    Deduplica entre las 9 plataformas, detecta bajadas de precio, aplica la compuerta
    cuantitativa y despacha únicamente oportunidades reales a LangGraph.
    """

    def __init__(
        self,
        redis_client: Any,
        graph_runner: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
        notifier: AsyncTelegramNotifier | None = None,
        *,
        dedup_ttl_seconds: int = DEDUP_TTL_SECONDS,
    ) -> None:
        self._redis = redis_client
        self._graph_runner = graph_runner
        self._notifier = notifier
        self._dedup_ttl = dedup_ttl_seconds

    @staticmethod
    def _dedup_key(fingerprint: str) -> str:
        return f"openclaw:dedup:prop:{fingerprint}"

    async def _evaluar_duplicado_o_bajada(
        self, propiedad: PropiedadNormalizadaV2
    ) -> tuple[str, bool, float]:
        fp = generar_fingerprint_propiedad(propiedad.ubicacion, propiedad.condado)
        key = self._dedup_key(fp)
        prev_raw = await self._redis.get(key)

        if prev_raw is not None:
            prev_text = prev_raw.decode("utf-8") if isinstance(prev_raw, bytes) else str(prev_raw)
            prev_price = float(prev_text)
            if propiedad.precio_usd >= prev_price:
                return fp, True, 0.0
            bajada = round(prev_price - propiedad.precio_usd, 2)
            await self._redis.set(key, str(propiedad.precio_usd), ex=self._dedup_ttl)
            return fp, False, bajada

        await self._redis.set(key, str(propiedad.precio_usd), ex=self._dedup_ttl)
        return fp, False, 0.0

    async def procesar_propiedad(self, propiedad: PropiedadNormalizadaV2) -> EvaluacionCuantitativa:
        with iniciar_span_openclaw("pipeline.bridge.evaluate", job_id=propiedad.job_id) as span:
            fp, es_duplicado, bajada = await self._evaluar_duplicado_o_bajada(propiedad)
            span.set_attribute("openclaw.fingerprint", fp)
            span.set_attribute("openclaw.is_duplicate", es_duplicado)

            if es_duplicado:
                return EvaluacionCuantitativa(
                    fingerprint=fp,
                    es_duplicado=True,
                    bajada_precio_usd=0.0,
                    ratio_renta_mensual=0.0,
                    cap_rate_estimado=0.0,
                    dscr_estimado=0.0,
                    aprobada_para_grafo=False,
                    motivo="Duplicado multi-plataforma sin mejora de precio",
                )

            aprobada, ratio_1pct, cap_rate, dscr, motivo = evaluar_compuerta_cuantitativa(propiedad)
            span.set_attribute("openclaw.quant_approved", aprobada)

            evaluacion = EvaluacionCuantitativa(
                fingerprint=fp,
                es_duplicado=False,
                bajada_precio_usd=bajada,
                ratio_renta_mensual=ratio_1pct,
                cap_rate_estimado=cap_rate,
                dscr_estimado=dscr,
                aprobada_para_grafo=aprobada,
                motivo=motivo,
            )

            if not aprobada:
                return evaluacion

            estado_inicial = {
                "propiedad_id": fp,
                "job_id": propiedad.job_id,
                "ubicacion": propiedad.ubicacion,
                "precio_usd": propiedad.precio_usd,
                "ingreso_anual_estimado": propiedad.ingreso_anual_estimado,
                "condado": propiedad.condado,
                "imagenes": propiedad.imagenes,
                "url_origen": propiedad.id_plataforma_origen,
                "bajada_precio_usd": bajada,
                "cap_rate_pre_score": cap_rate,
                "dscr_pre_score": dscr,
            }
            resultado_grafo = await self._graph_runner(estado_inicial)

            if self._notifier and resultado_grafo.get("veredicto") == "comprar":
                tag_bajada = f" (📉 -${bajada:,.0f})" if bajada > 0 else ""
                await self._notifier.enviar_alerta(
                    f"🏠 *Oportunidad OpenClaw*{tag_bajada}\n"
                    f"• Ubicación: {propiedad.ubicacion}\n"
                    f"• Precio: ${propiedad.precio_usd:,.0f}\n"
                    f"• Cap Rate est.: {cap_rate:.2%} | DSCR: {dscr:.2f}\n"
                    f"• Fuente: {propiedad.id_plataforma_origen}"
                )

            return evaluacion
