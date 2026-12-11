"""Script CLI para precargar tarifas oficiales HUD Fair Market Rent (FMR) en Redis.

Permite importar un archivo CSV oficial del HUD (con columnas de ZIP Code y tarifas 0BR-4BR)
o cargar tarifas puntuales para los mercados objetivo de Section 8 en OpenClaw.

Ejemplos de uso:
    python scripts/cargar_hud_fmr.py --csv data/FY2026_FMRs.csv --zip-filter 482,485
    python scripts/cargar_hud_fmr.py --zip 48205 --fmr 950 1050 1280 1620 1850
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import logging
from pathlib import Path

from app.services.hud_fmr_filter import guardar_fmr_mensual

logger = logging.getLogger("OpenClaw.CargarHudFmr")

_ZIP_COLUMNS = ("zip", "zip_code", "zipcode", "zcta", "zcta5")
_BED_COLUMNS: dict[int, tuple[str, ...]] = {
    0: ("fmr_0", "fmr0", "efficiency", "0br", "studio"),
    1: ("fmr_1", "fmr1", "1br", "one_bedroom"),
    2: ("fmr_2", "fmr2", "2br", "two_bedroom"),
    3: ("fmr_3", "fmr3", "3br", "three_bedroom"),
    4: ("fmr_4", "fmr4", "4br", "four_bedroom"),
}


def _resolver_columna(headers: list[str], candidatos: tuple[str, ...]) -> str | None:
    lower_map = {h.strip().lower(): h for h in headers}
    for cand in candidatos:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _limpiar_monto(raw: str | None) -> float | None:
    if not raw:
        return None
    limpio = raw.strip().replace("$", "").replace(",", "")
    if not limpio:
        return None
    try:
        val = float(limpio)
        return val if val > 0 else None
    except ValueError:
        return None


async def importar_csv_hud_fmr(
    ruta_csv: Path,
    *,
    prefijos_zip: tuple[str, ...] = (),
) -> tuple[int, int]:
    """Lee un CSV de tarifas HUD FMR y guarda en Redis cada par (zip_code, habitaciones)."""
    if not ruta_csv.is_file():
        raise FileNotFoundError(f"No se encontró el archivo CSV: {ruta_csv}")

    zips_procesados = 0
    registros_guardados = 0

    with ruta_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        headers = list(reader.fieldnames or [])
        col_zip = _resolver_columna(headers, _ZIP_COLUMNS)
        if not col_zip:
            raise ValueError(
                f"El CSV no contiene una columna de ZIP válida. Encabezados: {headers}"
            )

        cols_beds = {
            beds: _resolver_columna(headers, cands)
            for beds, cands in _BED_COLUMNS.items()
        }
        if not any(cols_beds.values()):
            raise ValueError(
                f"El CSV no contiene columnas FMR (fmr_0..fmr_4). Encabezados: {headers}"
            )

        for row in reader:
            raw_zip = (row.get(col_zip) or "").strip()
            zip_5 = raw_zip.split("-")[0].zfill(5) if raw_zip else ""
            if len(zip_5) != 5 or not zip_5.isdigit():
                continue
            if prefijos_zip and not zip_5.startswith(prefijos_zip):
                continue

            guardado_en_zip = False
            for beds, col_name in cols_beds.items():
                if not col_name:
                    continue
                monto = _limpiar_monto(row.get(col_name))
                if monto is not None:
                    await guardar_fmr_mensual(zip_5, beds, monto)
                    registros_guardados += 1
                    guardado_en_zip = True

            if guardado_en_zip:
                zips_procesados += 1

    return zips_procesados, registros_guardados


async def cargar_tarifa_puntual(zip_code: str, montos: list[float]) -> int:
    """Carga manualmente tarifas FMR para 0BR..4BR en un ZIP específico."""
    zip_limpio = zip_code.strip().split("-")[0]
    if len(zip_limpio) != 5 or not zip_limpio.isdigit():
        raise ValueError(f"ZIP Code inválido: {zip_code}")
    if len(montos) > 5:
        raise ValueError("Se permiten máximo 5 montos (0BR, 1BR, 2BR, 3BR, 4BR).")

    guardados = 0
    for beds, monto in enumerate(montos):
        await guardar_fmr_mensual(zip_limpio, beds, monto)
        guardados += 1
    return guardados


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Precarga tarifas HUD Fair Market Rent (FMR) por ZIP en Redis."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        help="Ruta al archivo CSV con tarifas HUD FMR (columnas zip, fmr_0..fmr_4).",
    )
    parser.add_argument(
        "--zip-filter",
        type=str,
        default="",
        help="Prefijos de ZIP separados por coma para filtrar la importación (ej: 482,485).",
    )
    parser.add_argument(
        "--zip",
        type=str,
        help="Código postal de 5 dígitos para carga puntual manual.",
    )
    parser.add_argument(
        "--fmr",
        type=float,
        nargs="+",
        help="Montos mensuales USD en orden 0BR 1BR 2BR 3BR 4BR (requiere --zip).",
    )
    return parser


async def _async_main(args: argparse.Namespace) -> int:
    if args.csv:
        prefijos = tuple(
            p.strip() for p in args.zip_filter.split(",") if p.strip()
        )
        zips, regs = await importar_csv_hud_fmr(args.csv, prefijos_zip=prefijos)
        print(f"Importación HUD FMR completada: {zips} ZIPs, {regs} tarifas en Redis.")
        return 0

    if args.zip and args.fmr:
        regs = await cargar_tarifa_puntual(args.zip, args.fmr)
        print(f"ZIP {args.zip}: {regs} tarifas HUD FMR guardadas en Redis.")
        return 0

    raise SystemExit("Debes indicar --csv <archivo> o --zip <código> --fmr <montos...>.")


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = _build_parser()
    args = parser.parse_args()
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()
