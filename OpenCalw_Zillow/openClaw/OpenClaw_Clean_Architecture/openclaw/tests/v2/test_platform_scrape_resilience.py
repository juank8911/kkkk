"""Pruebas unitarias sin red para `ResilientPlatformScraper`."""

from __future__ import annotations

import asyncio
import pytest

from app.v2.platform_scrape_resilience import PLATAFORMAS_CATALOGO, ResilientPlatformScraper


class _FakeHealthManager:
    def __init__(self, blocked: set[str] | None = None) -> None:
        self.blocked = set(blocked or set())
        self.successes: list[str] = []
        self.transient_errors: list[tuple[str, str]] = []
        self.blocks: list[tuple[str, str]] = []

    def puede_consultar(self, plataforma: str) -> bool:
        return plataforma not in self.blocked

    def obtener_estado(self, plataforma: str):
        class _Snap:
            def __init__(self, est: str) -> None:
                self.estado = est
                self.ultimo_motivo = f"estado:{est}"

        return _Snap("bloqueada" if plataforma in self.blocked else "disponible")

    def registrar_exito(self, plataforma: str) -> None:
        self.successes.append(plataforma)

    def registrar_fallo_transitorio(self, plataforma: str, motivo: str = "") -> None:
        self.transient_errors.append((plataforma, motivo))

    def registrar_bloqueo(self, plataforma: str, motivo: str = "") -> None:
        self.blocked.add(plataforma)
        self.blocks.append((plataforma, motivo))


async def _noop_sleep(_: float) -> None:
    return None


@pytest.mark.asyncio
async def test_lote_nueve_plataformas_omite_bloqueadas_y_reintenta_fallo_transitorio():
    health = _FakeHealthManager(blocked={"craigslist"})
    llamadas: dict[str, int] = {}

    async def fake_scrape(plat: str, query: str, max_res: int):
        llamadas[plat] = llamadas.get(plat, 0) + 1
        if plat == "zillow" and llamadas[plat] == 1:
            raise TimeoutError("transient timeout")
        if plat == "loopnet":
            raise RuntimeError("HTTP 403 rate limited")
        return {"items": [{"plat": plat, "query": query, "n": max_res}]}

    scraper = ResilientPlatformScraper(
        fake_scrape,
        health_manager=health,
        max_retries=2,
        sleep_fn=_noop_sleep,
    )
    reporte = await scraper.ejecutar_lote(query="Cleveland, OH", max_resultados=10)

    assert len(reporte.plataformas_solicitadas) == len(PLATAFORMAS_CATALOGO)
    assert "craigslist" in reporte.plataformas_omitidas
    assert "zillow" in reporte.plataformas_ejecutadas
    assert llamadas["zillow"] == 2
    assert reporte.total_anuncios == 7  # 9 - 1 omitida - 1 bloqueada(403)
    assert any(r.plataforma == "loopnet" and r.estado == "failed_blocked" for r in reporte.resultados)
