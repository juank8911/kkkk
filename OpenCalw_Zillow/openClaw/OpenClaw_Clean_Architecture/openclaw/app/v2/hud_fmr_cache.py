"""Oráculo HUD FMR (Fair Market Rent) asíncrono con caché en Redis para OpenClaw v2.

Enriquece automáticamente propiedades que llegan sin renta estimada desde las
9 plataformas (`ingreso_anual_estimado <= 0`) antes de entrar a LangGraph:
1. Extrae el código postal (ZIP de 5 dígitos) de `ubicacion` y dormitorios de `descripcion_cruda`.
2. Consulta caché distribuida en Redis (`openclaw:fmr:zip:{zip_code}`, TTL 30 días).
3. En cache miss, consulta la API oficial de HUD (`HUD_API_TOKEN`) usando `httpx.AsyncClient`.
4. Si no hay token o la API externa falla/limita, aplica un respaldo determinista local
   para mercados objetivo sin bloquear el pipeline ni gastar tokens LLM.
"""

from __future__ import annotations

import json
import logging
import os
import re
from contextlib import contextmanager
from typing import Any, Iterator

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

logger = logging.getLogger("OpenClaw.HudFmrOracle")

FMR_CACHE_TTL_SECONDS = 30 * 86_400  # 30 días (HUD actualiza FMR anualmente)
HUD_FMR_ZIP_ENDPOINT = "https://www.huduser.gov/hudapi/public/fmr/data/{zip_code}"

ZIP_RE = re.compile(r"\b(\d{5})(?:-\d{4})?\b")
BEDS_RE = re.compile(r"\b([0-4])\s*(?:bd|bed|beds|br|bedroom|bedrooms)\b", re.IGNORECASE)

# Respaldo local conservador (mensual USD por 0BR..4BR) para mercados objetivo
LOCAL_FMR_BASELINE_BY_ZIP: dict[str, dict[int, float]] = {
    "48201": {0: 950.0, 1: 1120.0, 2: 1380.0, 3: 1710.0, 4: 1920.0},  # Detroit, MI
    "48205": {0: 820.0, 1: 960.0, 2: 1180.0, 3: 1470.0, 4: 1650.0},   # Detroit, MI
    "44102": {0: 840.0, 1: 970.0, 2: 1190.0, 3: 1490.0, 4: 1690.0},   # Cleveland, OH
    "44105": {0: 780.0, 1: 900.0, 2: 1110.0, 3: 1390.0, 4: 1580.0},   # Cleveland, OH
    "33101": {0: 1520.0, 1: 1760.0, 2: 2150.0, 3: 2740.0, 4: 3250.0}, # Miami, FL
    "38109": {0: 870.0, 1: 980.0, 2: 1160.0, 3: 1480.0, 4: 1690.0},   # Memphis, TN
}


class FmrLookupResult(BaseModel):
    zip_code: str | None = None
    bedrooms: int = Field(default=3, ge=0, le=4)
    monthly_fmr_usd: float = Field(default=0.0, ge=0.0)
    annual_fmr_usd: float = Field(default=0.0, ge=0.0)
    source: str = Field(default="not_found")  # redis_cache | hud_api | local_baseline | not_found


def extraer_zip_code(ubicacion: str) -> str | None:
    """Extrae el último código postal estadounidense de 5 dígitos presente en la dirección."""
    matches = ZIP_RE.findall(ubicacion or "")
    return matches[-1] if matches else None


def detectar_dormitorios(descripcion: str, default: int = 3) -> int:
    """Detecta número de habitaciones (0 a 4) desde la descripción cruda sin usar LLM."""
    match = BEDS_RE.search(descripcion or "")
    if not match:
        return max(0, min(4, default))
    return max(0, min(4, int(match.group(1))))


def _extraer_tabla_fmr_desde_hud_json(payload: dict[str, Any]) -> dict[int, float]:
    """Parsea la estructura `data.basicdata` de la API oficial de HUD (SAFMR/FMR)."""
    data = payload.get("data") or {}
    basic = data.get("basicdata")
    record: dict[str, Any] = {}
    if isinstance(basic, list) and basic:
        record = basic[0] if isinstance(basic[0], dict) else {}
    elif isinstance(basic, dict):
        record = basic

    mapping = {
        0: record.get("Efficiency"),
        1: record.get("One-Bedroom"),
        2: record.get("Two-Bedroom"),
        3: record.get("Three-Bedroom"),
        4: record.get("Four-Bedroom"),
    }
    tabla: dict[int, float] = {}
    for beds, raw_val in mapping.items():
        if raw_val is not None:
            try:
                val = float(raw_val)
                if val > 0:
                    tabla[beds] = val
            except (TypeError, ValueError):
                continue
    return tabla


class HudFmrOracle:
    """Oráculo de renta justa (HUD FMR) con caché en Redis y respaldo determinista."""

    def __init__(
        self,
        redis_client: Any,
        *,
        hud_api_token: str | None = None,
        client: httpx.AsyncClient | None = None,
        cache_ttl_seconds: int = FMR_CACHE_TTL_SECONDS,
        baseline_table: dict[str, dict[int, float]] | None = None,
    ) -> None:
        self._redis = redis_client
        self._token = hud_api_token if hud_api_token is not None else os.getenv("HUD_API_TOKEN", "")
        self._client = client
        self._cache_ttl = cache_ttl_seconds
        self._baseline = baseline_table if baseline_table is not None else LOCAL_FMR_BASELINE_BY_ZIP

    @staticmethod
    def _cache_key(zip_code: str) -> str:
        return f"openclaw:fmr:zip:{zip_code}"

    async def _leer_cache(self, zip_code: str) -> dict[int, float] | None:
        raw = await self._redis.get(self._cache_key(zip_code))
        if not raw:
            return None
        text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
        parsed = json.loads(text)
        return {int(k): float(v) for k, v in parsed.items()}

    async def _guardar_cache(self, zip_code: str, tabla: dict[int, float]) -> None:
        payload = json.dumps({str(k): v for k, v in tabla.items()})
        await self._redis.set(self._cache_key(zip_code), payload, ex=self._cache_ttl)

    async def _consultar_api_hud(self, zip_code: str) -> dict[int, float]:
        if not self._token:
            return {}
        url = HUD_FMR_ZIP_ENDPOINT.format(zip_code=zip_code)
        own_client = self._client is None
        client = self._client or httpx.AsyncClient(timeout=8.0)
        try:
            resp = await client.get(url, headers={"Authorization": f"Bearer {self._token}"})
            resp.raise_for_status()
            return _extraer_tabla_fmr_desde_hud_json(resp.json())
        except Exception as exc:
            logger.warning("Fallo consultando HUD API para ZIP %s: %s", zip_code, exc)
            return {}
        finally:
            if own_client:
                await client.aclose()

    async def consultar_fmr(
        self,
        *,
        ubicacion: str,
        descripcion: str = "",
        bedrooms: int | None = None,
        job_id: str | None = None,
    ) -> FmrLookupResult:
        zip_code = extraer_zip_code(ubicacion)
        beds = max(0, min(4, bedrooms)) if bedrooms is not None else detectar_dormitorios(descripcion)

        if not zip_code:
            return FmrLookupResult(zip_code=None, bedrooms=beds, source="not_found")

        with iniciar_span_openclaw("oracle.hud_fmr.lookup", job_id=job_id) as span:
            span.set_attribute("openclaw.zip_code", zip_code)
            span.set_attribute("openclaw.bedrooms", beds)

            # 1. Caché Redis (O(1))
            cached = await self._leer_cache(zip_code)
            if cached and beds in cached:
                monthly = cached[beds]
                span.set_attribute("openclaw.fmr_source", "redis_cache")
                return FmrLookupResult(
                    zip_code=zip_code,
                    bedrooms=beds,
                    monthly_fmr_usd=monthly,
                    annual_fmr_usd=round(monthly * 12.0, 2),
                    source="redis_cache",
                )

            # 2. API oficial HUD (si hay token)
            api_table = await self._consultar_api_hud(zip_code)
            if api_table and beds in api_table:
                await self._guardar_cache(zip_code, api_table)
                monthly = api_table[beds]
                span.set_attribute("openclaw.fmr_source", "hud_api")
                return FmrLookupResult(
                    zip_code=zip_code,
                    bedrooms=beds,
                    monthly_fmr_usd=monthly,
                    annual_fmr_usd=round(monthly * 12.0, 2),
                    source="hud_api",
                )

            # 3. Respaldo determinista local (sin bloquear pipeline)
            local_table = self._baseline.get(zip_code)
            if local_table and beds in local_table:
                await self._guardar_cache(zip_code, local_table)
                monthly = local_table[beds]
                span.set_attribute("openclaw.fmr_source", "local_baseline")
                return FmrLookupResult(
                    zip_code=zip_code,
                    bedrooms=beds,
                    monthly_fmr_usd=monthly,
                    annual_fmr_usd=round(monthly * 12.0, 2),
                    source="local_baseline",
                )

            span.set_attribute("openclaw.fmr_source", "not_found")
            return FmrLookupResult(zip_code=zip_code, bedrooms=beds, source="not_found")

    async def enriquecer_propiedad(self, propiedad: Any) -> tuple[Any, FmrLookupResult]:
        """Si `propiedad.ingreso_anual_estimado <= 0`, la enriquece con FMR anual."""
        if getattr(propiedad, "ingreso_anual_estimado", 0.0) > 0:
            return propiedad, FmrLookupResult(
                zip_code=extraer_zip_code(getattr(propiedad, "ubicacion", "")),
                monthly_fmr_usd=round(propiedad.ingreso_anual_estimado / 12.0, 2),
                annual_fmr_usd=propiedad.ingreso_anual_estimado,
                source="portal_provided",
            )

        lookup = await self.consultar_fmr(
            ubicacion=getattr(propiedad, "ubicacion", ""),
            descripcion=getattr(propiedad, "descripcion_cruda", ""),
            job_id=getattr(propiedad, "job_id", None),
        )
        if lookup.annual_fmr_usd > 0 and hasattr(propiedad, "model_copy"):
            propiedad = propiedad.model_copy(
                update={"ingreso_anual_estimado": lookup.annual_fmr_usd}
            )
        return propiedad, lookup
