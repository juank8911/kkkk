"""Gateway de ingesta endurecido para OpenClaw (Fases 110–117)."""

from __future__ import annotations

import json
import logging
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.api.middleware.security import validar_acceso_zero_trust
from app.core.redis_client import redis_client

logger = logging.getLogger("OpenClaw.Ingestion")
router = APIRouter(prefix="/v1/openclaw", tags=["Ingestion"])

STREAM_QUEUE = "openclaw_scraping_queue"


class BarridoRequest(BaseModel):
    query: str = Field(..., min_length=1)
    plataformas: list[str] = Field(..., min_length=1)


@router.post("/iniciar-barrido", dependencies=[Depends(validar_acceso_zero_trust)])
async def encolar_peticion_scraping(payload: BarridoRequest) -> dict[str, str]:
    query = payload.query.strip()
    plataformas = [p.strip().lower() for p in payload.plataformas if p.strip()]
    if not query or not plataformas:
        logger.warning("Peticion rechazada: query o plataformas vacias.")
        raise HTTPException(
            status_code=400,
            detail="Se requiere 'query' y al menos una plataforma en 'plataformas'.",
        )

    mensaje = {"query": query, "plataformas": plataformas}
    try:
        await redis_client.xadd(
            name=STREAM_QUEUE,
            fields={"payload": json.dumps(mensaje)},
        )
        logger.info("Vector de extraccion encolado para %d plataformas.", len(plataformas))
        return {
            "status": "Autorizado y Encolado",
            "mensaje": "Coordenadas enviadas al enjambre Firecrawl.",
        }
    except Exception as exc:
        logger.error("Fallo critico al conectar con Redis: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="Error interno de orquestacion.",
        ) from exc
