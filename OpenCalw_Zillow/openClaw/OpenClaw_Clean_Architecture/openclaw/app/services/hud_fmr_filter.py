"""Filtro y evaluador de viabilidad Section 8 (HUD Fair Market Rent) por ZIP Code.

Permite descartar o priorizar propiedades antes de enviar alertas a Telegram verificando:
1. Renta mensual estimada HUD FMR según código postal (ZIP) y número de habitaciones.
2. Cuota mensual estimada de Seller Financing (plazo 25 años, inicial 15% con tope USD 20.000).
3. Flujo libre mensual esperado >= USD 300/mes tras cuota, reserva y gastos operativos.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from app.core.config import settings
from app.core.redis_client import redis_client

logger = logging.getLogger("OpenClaw.HudFmrFilter")

_STATE_ZIP_RE = re.compile(r"\b[A-Z]{2}\s+(\d{5})(?:-\d{4})?\b")
_ZIP_RE = re.compile(r"\b(\d{5})(?:-\d{4})?\b")
_FMR_CACHE_PREFIX = "openclaw:hud:fmr:"
_FMR_CACHE_TTL_SEC = 7 * 86400

_DEFAULT_FMR_BY_BEDS: dict[int, float] = {
    0: 820.0,
    1: 930.0,
    2: 1120.0,
    3: 1450.0,
    4: 1680.0,
}


@dataclass(frozen=True, slots=True)
class EvaluacionSection8:
    viable: bool
    zip_code: str | None
    habitaciones: int
    down_payment_usd: float
    fmr_mensual_usd: float
    cuota_seller_financing_usd: float
    gastos_operativos_usd: float
    flujo_neto_mensual_usd: float
    ratio_cobertura: float
    motivo: str


def extraer_zip_code(ubicacion: str | None) -> str | None:
    if not ubicacion:
        return None
    m_state = _STATE_ZIP_RE.search(ubicacion)
    if m_state:
        return m_state.group(1)
    matches = _ZIP_RE.findall(ubicacion)
    return matches[-1] if matches else None


def estimar_cuota_mensual_sf(
    precio_usd: float,
    *,
    down_payment_usd: float | None = None,
    tasa_anual: float = 0.065,
    plazo_meses: int = 300,
) -> float:
    """Calcula la cuota mensual amortizable del Seller Financing (25 años por defecto)."""
    tope_dp = float(getattr(settings, "NEGOTIATION_DOWN_PAYMENT_MAX_USD", 20000.0))
    if tope_dp <= 0:
        tope_dp = 20000.0
    dp = (
        down_payment_usd
        if down_payment_usd is not None
        else round(min(max(0.0, precio_usd) * 0.15, tope_dp), 2)
    )
    principal = max(0.0, precio_usd - dp)
    if principal <= 0 or plazo_meses <= 0:
        return 0.0
    if tasa_anual <= 0:
        return round(principal / plazo_meses, 2)
    r = tasa_anual / 12.0
    factor = (1.0 + r) ** plazo_meses
    cuota = principal * (r * factor) / (factor - 1.0)
    return round(cuota, 2)


async def obtener_fmr_mensual(zip_code: str | None, habitaciones: int) -> float:
    """Obtiene el HUD FMR cacheado en Redis para (zip_code, habitaciones) o usa respaldo."""
    beds = max(0, min(4, int(habitaciones)))
    if zip_code:
        try:
            raw = await redis_client.get(f"{_FMR_CACHE_PREFIX}{zip_code}:{beds}")
            if raw is not None:
                val = float(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
                if val > 0:
                    return round(val, 2)
        except Exception as exc:  # noqa: BLE001
            logger.debug("hud_fmr_cache_miss", extra={"zip": zip_code, "error": str(exc)})
    return _DEFAULT_FMR_BY_BEDS[beds]


async def guardar_fmr_mensual(zip_code: str, habitaciones: int, monto_usd: float) -> None:
    """Permite precargar tarifas HUD FMR oficiales por ZIP en Redis."""
    beds = max(0, min(4, int(habitaciones)))
    if monto_usd <= 0:
        raise ValueError("El monto FMR debe ser mayor que 0.")
    await redis_client.set(
        f"{_FMR_CACHE_PREFIX}{zip_code.strip()}:{beds}",
        f"{monto_usd:.2f}",
        ex=_FMR_CACHE_TTL_SEC,
    )


async def evaluar_viabilidad_section8(
    *,
    precio_usd: float,
    ubicacion: str | None,
    habitaciones: int = 3,
    down_payment_usd: float | None = None,
    factor_opex: float = 0.28,
    min_flujo_neto_usd: float = 300.0,
) -> EvaluacionSection8:
    """Evalúa si la propiedad cubre deuda Seller Financing (25 años) + OpEx con >= USD 300/mes libres."""
    zip_code = extraer_zip_code(ubicacion)
    fmr = await obtener_fmr_mensual(zip_code, habitaciones)
    tope_dp = float(getattr(settings, "NEGOTIATION_DOWN_PAYMENT_MAX_USD", 20000.0))
    if tope_dp <= 0:
        tope_dp = 20000.0
    dp = (
        round(down_payment_usd, 2)
        if down_payment_usd is not None
        else round(min(max(0.0, precio_usd) * 0.15, tope_dp), 2)
    )
    cuota_sf = estimar_cuota_mensual_sf(precio_usd, down_payment_usd=dp, plazo_meses=300)
    opex = round(fmr * factor_opex, 2)
    flujo_neto = round(fmr - cuota_sf - opex, 2)
    denominador = max(1.0, cuota_sf + opex)
    cobertura = round(fmr / denominador, 2)

    viable = flujo_neto >= min_flujo_neto_usd and cobertura >= 1.15
    motivo = (
        f"Viable Section 8 (flujo neto +${flujo_neto:,.0f}/mes, cobertura {cobertura:.2f}x)"
        if viable
        else f"Flujo insuficiente Section 8 (${flujo_neto:,.0f}/mes < ${min_flujo_neto_usd:,.0f}/mes)"
    )
    return EvaluacionSection8(
        viable=viable,
        zip_code=zip_code,
        habitaciones=max(0, min(4, int(habitaciones))),
        down_payment_usd=dp,
        fmr_mensual_usd=fmr,
        cuota_seller_financing_usd=cuota_sf,
        gastos_operativos_usd=opex,
        flujo_neto_mensual_usd=flujo_neto,
        ratio_cobertura=cobertura,
        motivo=motivo,
    )
