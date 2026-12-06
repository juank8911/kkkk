"""
OpenClaw HFT Real Estate System — Worker Asíncrono de Ingestión (Refactorizado)
Mejoras aplicadas:
- Redis Consumer Groups (xgroup_create, xreadgroup, xack) para escalado horizontal sin duplicados.
- Control de concurrencia con asyncio.Semaphore y aislamiento de errores (return_exceptions=True).
- Persistencia de resultados en Redis Stream de salida (openclaw_scraping_results con maxlen).
- Deduplicación por hash (plataforma + query) con TTL para ahorrar créditos de Firecrawl.
- Sanitización segura de URLs con urllib.parse.quote.
"""

import asyncio
import hashlib
import json
import logging
import os
import signal
import socket
from datetime import datetime, timezone
from urllib.parse import quote

from firecrawl import FirecrawlApp
from redis.exceptions import ResponseError

from app.core.redis_client import redis_client
from app.core.waf_circuit_breaker import (
    obtener_perfil_evasion,
    registrar_resultado_waf,
)

logger = logging.getLogger("OpenClaw.Worker")

# Configuración vía variables de entorno
INPUT_STREAM = os.getenv("OPENCLAW_INPUT_STREAM", "openclaw_scraping_queue")
OUTPUT_STREAM = os.getenv("OPENCLAW_OUTPUT_STREAM", "openclaw_scraping_results")
OUTPUT_STREAM_MAXLEN = int(os.getenv("OPENCLAW_OUTPUT_MAXLEN", "10000"))
TELEMETRY_CHANNEL = os.getenv("OPENCLAW_TELEMETRY_CHANNEL", "openclaw_live_telemetry")

CONSUMER_GROUP = os.getenv("OPENCLAW_CONSUMER_GROUP", "openclaw_workers")
CONSUMER_NAME = os.getenv(
    "OPENCLAW_CONSUMER_NAME", f"worker-{socket.gethostname()}-{os.getpid()}"
)
MAX_CONCURRENCY = int(os.getenv("OPENCLAW_MAX_CONCURRENCY", "3"))
DEDUP_TTL_SECONDS = int(os.getenv("OPENCLAW_DEDUP_TTL", "3600"))

firecrawl = FirecrawlApp(api_key=os.getenv("FIRECRAWL_API_KEY"))

PLATAFORMAS_MAP: dict[str, str] = {
    "zillow": "https://www.zillow.com/homes/{query}_rb/",
    "realtor": "https://www.realtor.com/realestateandhomes-search/{query}",
    "redfin": "https://www.redfin.com/city/{query}",
    "trulia": "https://www.trulia.com/{query}",
    "loopnet": "https://www.loopnet.com/search/commercial-real-estate/{query}/for-sale/",
    "craigslist": "https://{query}.craigslist.org/search/rea",
    "century21": "https://www.century21.com/real-estate/{query}/",
    "coldwell": "https://www.coldwellbankerhomes.com/{query}/",
    "remax": "https://www.remax.com/homes-for-sale/{query}",
}


def _construir_url(plataforma: str, query: str) -> str:
    """Construye una URL segura evitando inyecciones o caracteres inválidos."""
    url_base = PLATAFORMAS_MAP[plataforma]
    query_limpia = "-".join(query.strip().split())
    query_segura = quote(query_limpia, safe="-_")
    return url_base.format(query=query_segura)


def _clave_dedup(plataforma: str, query: str) -> str:
    digest = hashlib.sha256(f"{plataforma}:{query.strip().lower()}".encode("utf-8")).hexdigest()
    return f"openclaw:dedup:{digest}"


async def _publicar_telemetria(evento: dict) -> None:
    try:
        evento.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        await redis_client.publish(TELEMETRY_CHANNEL, json.dumps(evento))
    except Exception as exc:
        logger.warning("No se pudo publicar telemetría: %s", exc)


async def asegurar_consumer_group() -> None:
    """Crea el Consumer Group en Redis Streams si aún no existe."""
    try:
        await redis_client.xgroup_create(
            name=INPUT_STREAM,
            groupname=CONSUMER_GROUP,
            id="0",
            mkstream=True,
        )
        logger.info("Consumer Group '%s' creado en '%s'.", CONSUMER_GROUP, INPUT_STREAM)
    except ResponseError as exc:
        if "BUSYGROUP" in str(exc):
            logger.info("Consumer Group '%s' ya existe.", CONSUMER_GROUP)
        else:
            raise


async def procesar_plataforma(
    plataforma: str,
    query: str,
    semaforo: asyncio.Semaphore,
    forzar: bool = False,
) -> dict:
    plat = plataforma.strip().lower()
    if plat not in PLATAFORMAS_MAP:
        return {"plataforma": plat, "estado": "NO_SOPORTADA", "data": None}

    # Deduplicación para evitar re-escaneos recientes y ahorrar créditos de Firecrawl
    clave_dedup = _clave_dedup(plat, query)
    if not forzar and await redis_client.exists(clave_dedup):
        await _publicar_telemetria(
            {"plataforma": plat, "estado": "OMITIDA_POR_DEDUP", "query": query}
        )
        return {"plataforma": plat, "estado": "OMITIDA_POR_DEDUP", "data": None}

    params_evasion = await obtener_perfil_evasion(plat)
    if params_evasion is None:
        return {"plataforma": plat, "estado": "OMITIDA_POR_CIRCUIT_BREAKER", "data": None}

    url_target = _construir_url(plat, query)

    async with semaforo:
        await _publicar_telemetria(
            {"plataforma": plat, "estado": "ATACANDO_WAF", "query": query, "url": url_target}
        )
        try:
            resultado = await asyncio.to_thread(
                firecrawl.scrape_url,
                url_target,
                params=params_evasion,
            )
            await registrar_resultado_waf(plat, exito=True)
            await redis_client.set(clave_dedup, "1", ex=DEDUP_TTL_SECONDS)

            salida = {
                "plataforma": plat,
                "query": query,
                "url": url_target,
                "estado": "OK",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "data": resultado,
            }

            # Persistencia en stream de salida con límite de memoria
            await redis_client.xadd(
                name=OUTPUT_STREAM,
                fields={"payload": json.dumps(salida, default=str)},
                maxlen=OUTPUT_STREAM_MAXLEN,
                approximate=True,
            )

            await _publicar_telemetria(
                {
                    "plataforma": plat,
                    "estado": "BRECHA_CONFIRMADA",
                    "bytes": len(str(resultado)),
                }
            )
            return salida

        except Exception as exc:
            await registrar_resultado_waf(plat, exito=False)
            await _publicar_telemetria(
                {"plataforma": plat, "estado": "BLOQUEO_WAF", "error": str(exc)}
            )
            logger.error("[%s] Error en scraping (%s): %s", plat, url_target, exc)
            return {"plataforma": plat, "estado": "ERROR", "error": str(exc), "data": None}


async def _procesar_mensaje(msg_id: bytes | str, msg_data: dict, semaforo: asyncio.Semaphore) -> None:
    raw_payload = msg_data.get(b"payload") or msg_data.get("payload")
    if isinstance(raw_payload, bytes):
        raw_payload = raw_payload.decode("utf-8")

    payload = json.loads(raw_payload)
    query = payload.get("query", "").strip()
    plataformas = payload.get("plataformas", [])
    forzar = bool(payload.get("forzar", False))

    if not query or not plataformas:
        logger.warning("Mensaje %s inválido (sin query o plataformas). Se confirma ACK.", msg_id)
        await redis_client.xack(INPUT_STREAM, CONSUMER_GROUP, msg_id)
        return

    tareas = [procesar_plataforma(p, query, semaforo, forzar=forzar) for p in plataformas]
    resultados = await asyncio.gather(*tareas, return_exceptions=True)

    exitos = sum(1 for r in resultados if isinstance(r, dict) and r.get("estado") == "OK")
    logger.info(
        "Mensaje %s procesado (%d/%d plataformas OK).",
        msg_id,
        exitos,
        len(plataformas),
    )

    # Confirmar procesamiento en el Consumer Group
    await redis_client.xack(INPUT_STREAM, CONSUMER_GROUP, msg_id)


async def consumir_cola() -> None:
    await asegurar_consumer_group()
    semaforo = asyncio.Semaphore(MAX_CONCURRENCY)
    detener = asyncio.Event()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, detener.set)
        except NotImplementedError:
            pass

    logger.info(
        "Worker '%s' iniciado en grupo '%s' (concurrencia máx=%d).",
        CONSUMER_NAME,
        CONSUMER_GROUP,
        MAX_CONCURRENCY,
    )

    while not detener.is_set():
        try:
            mensajes = await redis_client.xreadgroup(
                groupname=CONSUMER_GROUP,
                consumername=CONSUMER_NAME,
                streams={INPUT_STREAM: ">"},
                count=1,
                block=5000,
            )
            if not mensajes:
                continue

            for _stream, msgs in mensajes:
                for msg_id, msg_data in msgs:
                    await _procesar_mensaje(msg_id, msg_data, semaforo)

        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.error("Error crítico en Worker '%s': %s", CONSUMER_NAME, exc)
            await asyncio.sleep(5)

    logger.info("Worker '%s' detenido limpiamente.", CONSUMER_NAME)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    asyncio.run(consumir_cola())
