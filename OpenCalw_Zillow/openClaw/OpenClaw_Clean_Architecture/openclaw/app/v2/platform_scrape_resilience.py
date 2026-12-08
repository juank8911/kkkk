"""Adaptador de extracción resiliente para las 9 plataformas de OpenClaw (`platform_scrape_resilience.py`).

Coordina la extracción por lote de las 9 plataformas (`zillow`, `realtor`, `redfin`,
`trulia`, `loopnet`, `craigslist`, `century21`, `coldwell`, `remax`) integrando:
- Semáforo de salud de fuentes y rotación ordenada hacia fuentes disponibles
  cuando una plataforma entra en cooldown, rate-limit o bloqueo.
- Reintentos con backoff exponencial acotado y jitter determinista ante fallos
  transitorios, manteniendo trazabilidad de telemetría por plataforma.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

PLATAFORMAS_CATALOGO: tuple[str, ...] = (
    "zillow",
    "realtor",
    "redfin",
    "trulia",
    "loopnet",
    "craigslist",
    "century21",
    "coldwell",
    "remax",
)

ScrapeFn = Callable[[str, str, int], Awaitable[dict[str, Any]]]


@dataclass
class PlatformScrapeOutcome:
    plataforma: str
    estado: str  # "ok" | "skipped_unavailable" | "failed_transient" | "failed_blocked"
    items_count: int = 0
    intentos: int = 0
    motivo: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class MultiPlatformScrapeReport:
    query: str
    plataformas_solicitadas: list[str]
    plataformas_ejecutadas: list[str]
    plataformas_omitidas: list[str]
    total_anuncios: int
    resultados: list[PlatformScrapeOutcome]


class ResilientPlatformScraper:
    """Ejecutor resiliente de extracciones por lote sobre las 9 plataformas."""

    def __init__(
        self,
        scrape_fn: ScrapeFn,
        *,
        health_manager: Any | None = None,
        max_retries: int = 2,
        base_backoff_sec: float = 0.05,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._scrape_fn = scrape_fn
        self._health_manager = health_manager
        self._max_retries = max(0, max_retries)
        self._base_backoff_sec = max(0.0, base_backoff_sec)
        self._sleep_fn = sleep_fn
        self._logger = logging.getLogger("OpenClaw.ResilientScraper")

    def _normalizar_plataformas(self, plataformas: list[str] | None) -> list[str]:
        candidatas = plataformas if plataformas else list(PLATAFORMAS_CATALOGO)
        limpias: list[str] = []
        vistas: set[str] = set()
        for p in candidatas:
            clave = p.strip().lower()
            if clave not in PLATAFORMAS_CATALOGO:
                raise ValueError(
                    f"Plataforma no soportada: '{p}'. Catálogo válido: {list(PLATAFORMAS_CATALOGO)}"
                )
            if clave not in vistas:
                vistas.add(clave)
                limpias.append(clave)
        return limpias

    def _puede_consultar(self, plataforma: str) -> tuple[bool, str | None]:
        if self._health_manager is None:
            return True, None
        if hasattr(self._health_manager, "puede_consultar") and not self._health_manager.puede_consultar(plataforma):
            snap = None
            if hasattr(self._health_manager, "obtener_estado"):
                snap = self._health_manager.obtener_estado(plataforma)
            estado_txt = getattr(snap, "estado", None)
            estado_val = getattr(estado_txt, "value", estado_txt) or "no_disponible"
            motivo = getattr(snap, "ultimo_motivo", None) or f"fuente_{estado_val}"
            return False, str(motivo)
        return True, None

    def _jitter_determinista(self, plataforma: str, intento: int) -> float:
        digest = hashlib.sha256(f"{plataforma}:{intento}".encode("utf-8")).digest()
        fraccion = digest[0] / 255.0
        return round((self._base_backoff_sec * (2**intento)) + (fraccion * 0.01), 6)

    async def ejecutar_lote(
        self,
        *,
        query: str,
        plataformas: list[str] | None = None,
        max_resultados: int = 20,
    ) -> MultiPlatformScrapeReport:
        solicitadas = self._normalizar_plataformas(plataformas)
        ejecutadas: list[str] = []
        omitidas: list[str] = []
        resultados: list[PlatformScrapeOutcome] = []
        total_anuncios = 0

        for plat in solicitadas:
            permitida, motivo_bloqueo = self._puede_consultar(plat)
            if not permitida:
                omitidas.append(plat)
                resultados.append(
                    PlatformScrapeOutcome(
                        plataforma=plat,
                        estado="skipped_unavailable",
                        items_count=0,
                        intentos=0,
                        motivo=motivo_bloqueo,
                    )
                )
                continue

            ejecutadas.append(plat)
            intento = 0
            while True:
                intento += 1
                try:
                    data = await self._scrape_fn(plat, query, max_resultados)
                    items = data.get("items") if isinstance(data, dict) else None
                    count = len(items) if isinstance(items, list) else int(data.get("count", 0) or 0)
                    total_anuncios += count
                    if self._health_manager is not None and hasattr(self._health_manager, "registrar_exito"):
                        self._health_manager.registrar_exito(plat)
                    resultados.append(
                        PlatformScrapeOutcome(
                            plataforma=plat,
                            estado="ok",
                            items_count=count,
                            intentos=intento,
                            payload=data if isinstance(data, dict) else {"data": data},
                        )
                    )
                    break
                except Exception as exc:  # noqa: BLE001
                    mensaje = str(exc)
                    es_bloqueo = any(token in mensaje.lower() for token in ("403", "429", "captcha", "blocked", "waf"))
                    if es_bloqueo:
                        if self._health_manager is not None and hasattr(self._health_manager, "registrar_bloqueo"):
                            self._health_manager.registrar_bloqueo(plat, motivo=mensaje)
                        resultados.append(
                            PlatformScrapeOutcome(
                                plataforma=plat,
                                estado="failed_blocked",
                                items_count=0,
                                intentos=intento,
                                motivo=mensaje,
                            )
                        )
                        break

                    if self._health_manager is not None and hasattr(self._health_manager, "registrar_fallo_transitorio"):
                        self._health_manager.registrar_fallo_transitorio(plat, motivo=mensaje)

                    if intento <= self._max_retries:
                        espera = self._jitter_determinista(plat, intento - 1)
                        self._logger.warning(
                            "Reintentando %s (intento %s/%s) tras fallo: %s",
                            plat,
                            intento,
                            self._max_retries,
                            mensaje,
                        )
                        await self._sleep_fn(espera)
                        continue

                    resultados.append(
                        PlatformScrapeOutcome(
                            plataforma=plat,
                            estado="failed_transient",
                            items_count=0,
                            intentos=intento,
                            motivo=mensaje,
                        )
                    )
                    break

        return MultiPlatformScrapeReport(
            query=query,
            plataformas_solicitadas=solicitadas,
            plataformas_ejecutadas=ejecutadas,
            plataformas_omitidas=omitidas,
            total_anuncios=total_anuncios,
            resultados=resultados,
        )
