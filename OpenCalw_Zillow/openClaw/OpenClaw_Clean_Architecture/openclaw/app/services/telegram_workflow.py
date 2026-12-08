"""Flujo interactivo de aprobación, rechazo y negociación supervisada en Telegram.

Optimizaciones aplicadas (2026-12-07):
- Búsqueda directa de ofertas por prefijo UUID en SQL (CAST(Oferta.id AS TEXT) LIKE 'prefijo%')
  en lugar de traer 100 filas a memoria y filtrar en Python.
- Validación de longitud mínima (>= 6 caracteres) y detección explícita de ambigüedad en /msg.
- Caché corto en Redis para resolución instantánea de referencias activas de oferta.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any
from uuid import UUID

from sqlalchemy import String, cast, select

from app.core.config import settings
from app.core.redis_client import redis_client
from app.db.models import Decision, Oferta, OfertaEvento, Propiedad
from app.db.offers_repository import RepositorioOfertas
from app.db.uow import unidad_de_trabajo
from app.models.offers import OfertaEstado
from app.orchestrator.nodes.telegram_alert import (
    TelegramNotifierAdapter,
    extraer_contacto_vendedor,
)
from app.services.inbound_model_agent import iniciar_comunicacion_aprobada
from app.services.negotiation_reporter import (
    construir_correo_etapa_vendedor,
    construir_respuesta_ingles_vendedor,
    consultar_negociaciones_y_generar_reporte,
    estrategia_seller_financing_resumen,
)

logger = logging.getLogger("OpenClaw.TelegramWorkflow")

PENDING_NEG_PREFIX = "openclaw:tg:pending_neg:"
OFFER_REF_CACHE_PREFIX = "openclaw:tg:offer_ref:"
PENDING_NEG_TTL_SEGUNDOS = 1800
OFFER_REF_CACHE_TTL_SEGUNDOS = 3600
MIN_REF_LEN = 6

_SIN_CONDICIONES_FRASES: frozenset[str] = frozenset(
    {
        "",
        "ninguna",
        "ninguno",
        "sin condiciones",
        "sin condicion",
        "como esta",
        "como está",
        "tal cual",
        "continuar",
        "iniciar",
        "ok",
        "si",
        "sí",
        "no",
        "-",
    }
)

_PRECIO_INSTRUCCION_RE = re.compile(
    r"\$\s*([\d,]+(?:\.\d+)?)\s*([Kk])?|\b(\d{2,3})\s*[Kk]\b"
)
_HEX_PREFIX_RE = re.compile(r"^[0-9a-f-]{6,36}$")


def parsear_instrucciones_negociacion(
    texto: str | None,
    *,
    precio_publicado_usd: float,
) -> tuple[float, str, bool]:
    """Interpreta instrucciones devolviendo `(precio_oferta, condiciones_extra, sin_condiciones)`."""
    limpio = " ".join((texto or "").strip().split())
    dp_min = settings.NEGOTIATION_DOWN_PAYMENT_MIN_USD
    dp_max = settings.NEGOTIATION_DOWN_PAYMENT_MAX_USD
    bonus_m = settings.NEGOTIATION_BONUS_EXTRA_MONTHS
    estrategia_base = (
        f"Seller Financing (low down payment target ${dp_min:,.0f}-${dp_max:,.0f} USD, "
        f"bonus of {bonus_m} extra monthly payments after full loan payoff; English outreach)."
    )

    if limpio.lower() in _SIN_CONDICIONES_FRASES:
        return round(precio_publicado_usd, 2), estrategia_base, True

    precio_objetivo = precio_publicado_usd
    m = _PRECIO_INSTRUCCION_RE.search(limpio)
    if m:
        if m.group(1):
            val = float(m.group(1).replace(",", ""))
            if (m.group(2) or "").lower() == "k":
                val *= 1_000.0
            if 5_000.0 <= val <= 25_000_000.0:
                precio_objetivo = val
        elif m.group(3):
            val = float(m.group(3)) * 1_000.0
            if 5_000.0 <= val <= 25_000_000.0:
                precio_objetivo = val

    return round(precio_objetivo, 2), limpio[:600], False


def construir_borrador_negociacion(
    *,
    ubicacion: str,
    url_origen: str,
    precio_publicado_usd: float,
    precio_oferta_usd: float,
    condiciones: str,
    contacto_vendedor: str,
    sin_condiciones: bool = True,
) -> str:
    """Genera el primer mensaje de contacto (Etapa 1: apertura sin oferta prematura)."""
    _, cuerpo = construir_correo_etapa_vendedor(
        etapa=1,
        ubicacion=ubicacion,
        url_origen=url_origen,
        contacto_vendedor=contacto_vendedor,
        precio_publicado_usd=precio_publicado_usd,
        precio_oferta_usd=precio_oferta_usd,
        condiciones_extra=None if sin_condiciones else condiciones,
    )
    return cuerpo


async def _cargar_propiedad(propiedad_id: UUID) -> Propiedad | None:
    async with unidad_de_trabajo() as unidad:
        return await unidad.sesion.get(Propiedad, propiedad_id)


async def _guardar_pendiente(chat_id: str, datos: dict[str, Any]) -> None:
    await redis_client.set(
        f"{PENDING_NEG_PREFIX}{chat_id}",
        json.dumps(datos),
        ex=PENDING_NEG_TTL_SEGUNDOS,
    )


async def _leer_pendiente(chat_id: str) -> dict[str, Any] | None:
    crudo = await redis_client.get(f"{PENDING_NEG_PREFIX}{chat_id}")
    if crudo is None:
        return None
    texto = crudo.decode("utf-8") if isinstance(crudo, bytes) else str(crudo)
    try:
        data = json.loads(texto)
        return data if isinstance(data, dict) else None
    except ValueError:
        return None


async def _limpiar_pendiente(chat_id: str) -> None:
    await redis_client.delete(f"{PENDING_NEG_PREFIX}{chat_id}")


async def _registrar_rechazo_humano(
    propiedad_id: UUID, *, chat_id: str
) -> Propiedad | None:
    async with unidad_de_trabajo() as unidad:
        prop = await unidad.sesion.get(Propiedad, propiedad_id)
        if prop is None:
            return None
        decision = Decision(
            propiedad_id=prop.id,
            veredicto="descartar",
            motivo="RECHAZADO_HUMANO_TELEGRAM",
            detalle={
                "estado": "RECHAZADO_HUMANO",
                "actor": f"telegram:{chat_id}",
                "origen": "boton_telegram",
            },
        )
        await unidad.decisiones.registrar(decision)
        await unidad.eventos.registrar(
            "propiedad.rechazada_telegram",
            f"Propiedad {prop.ubicacion} rechazada por operador en Telegram",
            job_id=prop.job_id,
            nivel="info",
            payload={"propiedad_id": str(prop.id), "chat_id": chat_id},
        )
        await unidad.confirmar()
        return prop


async def _iniciar_negociacion_propiedad(
    propiedad_id: UUID,
    *,
    chat_id: str,
    instrucciones: str | None,
) -> tuple[Oferta, Propiedad, str, str, bool] | None:
    async with unidad_de_trabajo() as unidad:
        prop = await unidad.sesion.get(Propiedad, propiedad_id)
        if prop is None:
            return None

        precio_pub = float(prop.precio_usd)
        precio_oferta, condiciones, sin_condiciones = parsear_instrucciones_negociacion(
            instrucciones,
            precio_publicado_usd=precio_pub,
        )
        contacto = extraer_contacto_vendedor(prop.descripcion_cruda) or (
            f"Seller / listing agent ({prop.plataforma})"
        )

        repo_ofertas = RepositorioOfertas(unidad.sesion)
        oferta = Oferta(
            propiedad_id=prop.id,
            estado=OfertaEstado.PROPUESTA.value,
            importe_usd=precio_oferta,
            notas=(
                f"Strategy: Seller Financing (${settings.NEGOTIATION_DOWN_PAYMENT_MIN_USD:,.0f}-"
                f"${settings.NEGOTIATION_DOWN_PAYMENT_MAX_USD:,.0f} down + "
                f"{settings.NEGOTIATION_BONUS_EXTRA_MONTHS} extra monthly payments bonus) | "
                f"Contact: {contacto} | Terms: {condiciones}"
            ),
            actor_ultima_actualizacion=f"telegram:{chat_id}",
        )
        guardada = await repo_ofertas.crear(
            oferta,
            notas_evento=(
                "Negociación Seller Financing (EN) iniciada desde Telegram "
                f"({'tal cual' if sin_condiciones else 'con instrucciones'}): {condiciones}"
            ),
        )
        await unidad.eventos.registrar(
            "negociacion.iniciada_telegram",
            f"Negociación Seller Financing iniciada para {prop.ubicacion} por ${precio_oferta:,.0f}",
            job_id=prop.job_id,
            nivel="info",
            payload={
                "oferta_id": str(guardada.id),
                "propiedad_id": str(prop.id),
                "precio_publicado_usd": precio_pub,
                "precio_oferta_usd": precio_oferta,
                "sin\_condiciones": sin_condiciones,
                "idioma\_vendedor": settings.NEGOTIATION_LANGUAGE,
                "down\_payment\_min\_usd": settings.NEGOTIATION_DOWN_PAYMENT_MIN_USD,
                "down\_payment\_max\_usd": settings.NEGOTIATION_DOWN_PAYMENT_MAX_USD,
                "bonus\_extra\_months": settings.NEGOTIATION_BONUS_EXTRA_MONTHS,
                "contacto\_vendedor": contacto,
                "url\_origen": prop.url_origen,
                "condiciones": condiciones,
            },
        )
        await unidad.confirmar()

        # Indexar prefijo corto en Redis para resolución O(1) en /msg
        short_id = str(guardada.id)[:8].lower()
        try:
            await redis_client.set(
                f"{OFFER_REF_CACHE_PREFIX}{short_id}",
                str(guardada.id),
                ex=OFFER_REF_CACHE_TTL_SEGUNDOS,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("offer_ref_cache_skip", extra={"error": str(exc)})

        return guardada, prop, condiciones, contacto, sin_condiciones


async def _buscar_oferta_por_ref(
    sesion: Any, oferta_ref: str
) -> tuple[Oferta, Propiedad] | str | None:
    """Resuelve una oferta por UUID exacto, caché Redis o prefijo SQL indexado.

    Devuelve:
    - `(Oferta, Propiedad)` si hay coincidencia única.
    - `"ambigua"` si existen múltiples ofertas con el mismo prefijo corto.
    - `None` si la referencia es inválida o no existe.
    """
    ref_limpia = oferta_ref.strip().lower()
    if len(ref_limpia) < MIN_REF_LEN or not _HEX_PREFIX_RE.match(ref_limpia):
        return None

    # 1. Intentar UUID completo directamente
    try:
        full_uuid = UUID(ref_limpia)
        res = await sesion.execute(
            select(Oferta, Propiedad)
            .join(Propiedad, Propiedad.id == Oferta.propiedad_id)
            .where(Oferta.id == full_uuid)
        )
        row = res.first()
        return (row[0], row[1]) if row else None
    except ValueError:
        pass

    # 2. Intentar resolución rápida en Redis para prefijos de 8 chars
    if len(ref_limpia) == 8:
        try:
            cached = await redis_client.get(f"{OFFER_REF_CACHE_PREFIX}{ref_limpia}")
            if cached:
                uid_str = cached.decode("utf-8") if isinstance(cached, bytes) else str(cached)
                res = await sesion.execute(
                    select(Oferta, Propiedad)
                    .join(Propiedad, Propiedad.id == Oferta.propiedad_id)
                    .where(Oferta.id == UUID(uid_str))
                )
                row = res.first()
                if row:
                    return row[0], row[1]
        except Exception:  # noqa: BLE001
            pass

    # 3. Consulta SQL acotada por prefijo (máx. 2 filas para detectar ambigüedad)
    res = await sesion.execute(
        select(Oferta, Propiedad)
        .join(Propiedad, Propiedad.id == Oferta.propiedad_id)
        .where(cast(Oferta.id, String).ilike(f"{ref_limpia}%"))
        .order_by(Oferta.actualizada_en.desc())
        .limit(2)
    )
    filas = res.all()
    if not filas:
        return None
    if len(filas) > 1:
        return "ambigua"
    return filas[0][0], filas[0][1]


async def registrar_comunicacion_vendedor(
    oferta_ref: str,
    mensaje_vendedor: str,
    *,
    chat_id: str,
) -> tuple[Oferta, Propiedad, str, dict[str, object]] | str | None:
    """Registra una comunicación del vendedor, actualiza contraoferta y redacta respuesta EN."""
    if not oferta_ref.strip() or not mensaje_vendedor.strip():
        return None

    async with unidad_de_trabajo() as unidad:
        encontrada = await _buscar_oferta_por_ref(unidad.sesion, oferta_ref)
        if encontrada is None or encontrada == "ambigua":
            return encontrada

        oferta, prop = encontrada
        borrador_en, analisis = construir_respuesta_ingles_vendedor(
            ubicacion=prop.ubicacion,
            mensaje_vendedor=mensaje_vendedor,
            precio_oferta_actual_usd=float(oferta.importe_usd),
        )
        repo_ofertas = RepositorioOfertas(unidad.sesion)
        precio_vendedor = analisis.get("precio_solicitado_usd")
        if (
            isinstance(precio_vendedor, int | float)
            and oferta.estado == OfertaEstado.PROPUESTA.value
        ):
            await repo_ofertas.cambiar_estado(
                oferta,
                OfertaEstado.CONTRAOFERTA,
                actor="vendedor",
                notas=f"mensaje_vendedor: {mensaje_vendedor[:500]}",
                importe_contraoferta_usd=float(precio_vendedor),
            )
        else:
            unidad.sesion.add(
                OfertaEvento(
                    oferta_id=oferta.id,
                    estado_anterior=oferta.estado,
                    estado_nuevo=oferta.estado,
                    actor="vendedor",
                    notas=f"mensaje_vendedor: {mensaje_vendedor[:500]}",
                )
            )
            await unidad.sesion.flush()

        await unidad.eventos.registrar(
            "negociacion.mensaje_vendedor",
            f"Comunicación del vendedor registrada en oferta {str(oferta.id)[:8]}",
            job_id=prop.job_id,
            nivel="info",
            payload={
                "oferta_id": str(oferta.id),
                "propiedad_id": str(prop.id),
                "chat_id": chat_id,
                "analisis": analisis,
            },
        )
        await unidad.confirmar()
        return oferta, prop, borrador_en, analisis


async def _manejar_comando_texto(
    chat_id: str,
    texto: str,
    *,
    bot: TelegramNotifierAdapter,
) -> dict[str, Any] | None:
    """Procesa comandos de monitoreo: `/reporte`, `/negociaciones`, `/msg` y `/vendedor`."""
    partes = texto.split(maxsplit=2)
    cmd = partes[0].lower().split("@", 1)[0]

    if cmd in ("/reporte", "/negociaciones"):
        reporte = await consultar_negociaciones_y_generar_reporte()
        await bot.send_message(chat_id, reporte)
        return {"status": "reporte_enviado"}

    if cmd in ("/msg", "/vendedor"):
        if len(partes) < 3:
            await bot.send_message(
                chat_id,
                "Uso: /msg <ID_oferta_8_chars> <mensaje del vendedor>\n"
                "Ejemplo: /msg a1b2c3d4 Seller asks $10,000 down and $54,000 price.",
            )
            return {"status": "msg_uso_invalido"}

        oferta_ref, msg_vendedor = partes[1], partes[2]
        reg = await registrar_comunicacion_vendedor(oferta_ref, msg_vendedor, chat_id=chat_id)
        if reg == "ambigua":
            await bot.send_message(
                chat_id,
                f"Hay más de una oferta que empieza por '{oferta_ref}'. Envía más caracteres del ID.",
            )
            return {"status": "oferta_ambigua"}
        if reg is None:
            await bot.send_message(
                chat_id,
                f"No encontré ninguna oferta activa con referencia '{oferta_ref}' (mín. 6 caracteres hex). Usa /reporte.",
            )
            return {"status": "oferta_no_encontrada"}

        oferta, prop, borrador_en, analisis = reg
        precio_det = analisis.get("precio_solicitado_usd")
        resumen_det = (
            f"Precio detectado del vendedor: ${precio_det:,.0f} USD\n"
            if isinstance(precio_det, int | float)
            else ""
        )
        await bot.send_message(
            chat_id,
            f"📩 Mensaje registrado en oferta {str(oferta.id)[:8]} ({prop.ubicacion})\n"
            f"Estado actual: {oferta.estado}\n"
            f"{resumen_det}\n"
            f"✉️ Borrador recomendado (EN):\n{borrador_en}",
        )
        return {"status": "comunicacion_vendedor_registrada", "oferta_id": str(oferta.id)}

    return None


async def procesar_interaccion_telegram(
    update: dict[str, Any],
    *,
    bot: TelegramNotifierAdapter | None = None,
) -> dict[str, Any]:
    """Punto de entrada unificado para callbacks y mensajes de texto en Telegram."""
    notifier = bot or TelegramNotifierAdapter()

    callback = update.get("callback_query")
    if isinstance(callback, dict):
        cb_data = str(callback.get("data") or "")
        msg = callback.get("message") or {}
        chat_id = str((msg.get("chat") or {}).get("id") or "")
        if not chat_id:
            return {"status": "sin_chat_id"}

        if cb_data.startswith("rechazar_prop:"):
            raw_id = cb_data.split(":", 1)[1]
            prop = await _registrar_rechazo_humano(UUID(raw_id), chat_id=chat_id)
            await notifier.send_message(
                chat_id,
                f"❌ Propiedad descartada: {prop.ubicacion if prop else raw_id}",
            )
            return {"status": "rechazada"}

        if cb_data.startswith("aprobar_prop:"):
            raw_id = cb_data.split(":", 1)[1]
            prop = await _cargar_propiedad(UUID(raw_id))
            if prop is None:
                await notifier.send_message(chat_id, "Propiedad no encontrada.")
                return {"status": "no_encontrada"}

            await _guardar_pendiente(
                chat_id,
                {"propiedad_id": str(prop.id), "ubicacion": prop.ubicacion},
            )
            await notifier.send_message(
                chat_id,
                f"✍️ Escribe instrucciones para {prop.ubicacion} "
                "(ej. '$65k' o 'tal cual' para aplicar Seller Financing por defecto):\n"
                f"{estrategia_seller_financing_resumen()}",
            )
            return {"status": "esperando_instrucciones"}

        return {"status": "callback_ignorado"}

    mensaje = update.get("message") or {}
    chat_id = str((mensaje.get("chat") or {}).get("id") or "")
    texto = str(mensaje.get("text") or "").strip()
    if not chat_id or not texto:
        return {"status": "ignorado"}

    if texto.startswith("/"):
        res_cmd = await _manejar_comando_texto(chat_id, texto, bot=notifier)
        if res_cmd is not None:
            return res_cmd

    pendiente = await _leer_pendiente(chat_id)
    if pendiente and pendiente.get("propiedad_id"):
        prop_uuid = UUID(str(pendiente["propiedad_id"]))
        creada = await _iniciar_negociacion_propiedad(
            prop_uuid, chat_id=chat_id, instrucciones=texto
        )
        await _limpiar_pendiente(chat_id)
        if creada is None:
            await notifier.send_message(chat_id, "No se pudo iniciar la negociación.")
            return {"status": "no_encontrada"}

        oferta, prop, condiciones, contacto, sin_cond = creada
        borrador = construir_borrador_negociacion(
            ubicacion=prop.ubicacion,
            url_origen=prop.url_origen,
            precio_publicado_usd=float(prop.precio_usd),
            precio_oferta_usd=float(oferta.importe_usd),
            condiciones=condiciones,
            contacto_vendedor=contacto,
            sin_condiciones=sin_cond,
        )
        await iniciar_comunicacion_aprobada(
            oferta_id=oferta.id,
            propiedad_id=prop.id,
            contacto=contacto,
            mensaje_inicial=borrador,
        )
        await notifier.send_message(
            chat_id,
            f"✅ Negociación iniciada (ID: {str(oferta.id)[:8]}) para {prop.ubicacion}\n"
            f"• Oferta: ${float(oferta.importe_usd):,.0f} USD\n"
            f"• Contacto: {contacto}\n\n"
            f"✉️ Mensaje inicial (EN):\n{borrador}",
        )
        return {"status": "negociacion_iniciada", "oferta_id": str(oferta.id)}

    return {"status": "ignorado"}
