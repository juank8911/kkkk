"""Estrategia Seller Financing en inglés (EE. UU.) y reporte diario 11:00 AM de negociaciones.

Reglas de negocio:
- Toda comunicación dirigida a vendedores/agentes en EE. UU. se redacta en inglés.
- Estrategia por defecto: solicitar Seller Financing con cuota inicial baja objetivo
  de $5,000 a $7,000 USD, ofreciendo como incentivo un bono de 6 cuotas mensuales
  adicionales pagadas después de completar el pago total del crédito.
- Monitoreo de comunicaciones con el vendedor en `oferta_eventos` y reporte diario
  automático a las 11:00 AM (hora configurada en `NEGOTIATION_REPORT_TZ`).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from sqlalchemy import select

from app.core.config import settings
from app.core.redis_client import redis_client
from app.db.models import Oferta, OfertaEvento, Propiedad
from app.db.uow import unidad_de_trabajo
from app.orchestrator.nodes.telegram_alert import (
    TelegramNotifierAdapter,
    extraer_contacto_vendedor,
)
from app.services.negotiation_assistant import extraer_datos_comerciales_mensaje

logger = logging.getLogger("OpenClaw.NegotiationReporter")

DAILY_REPORT_KEY_PREFIX = "openclaw:neg-report:last-day:"

_ESTADOS_ACTIVOS = frozenset({"propuesta", "contraoferta", "aceptada"})


def resolver_zona_horaria(tz_name: str | None = None) -> tzinfo:
    """Resuelve la zona horaria IANA con respaldo seguro a UTC-5 si falta tzdata."""
    nombre = (tz_name or settings.NEGOTIATION_REPORT_TZ or "America/New_York").strip()
    try:
        return ZoneInfo(nombre)
    except ZoneInfoNotFoundError:
        if any(tok in nombre.lower() for tok in ("new_york", "bogota", "lima", "est", "eastern")):
            return timezone(timedelta(hours=-5))
        return UTC


def estrategia_seller_financing_resumen() -> str:
    """Resumen en español de la estrategia activa para el operador."""
    dp_min = settings.NEGOTIATION_DOWN_PAYMENT_MIN_USD
    dp_max = settings.NEGOTIATION_DOWN_PAYMENT_MAX_USD
    bonus_m = settings.NEGOTIATION_BONUS_EXTRA_MONTHS
    return (
        f"Seller Financing · Cuota inicial objetivo ${dp_min:,.0f}–${dp_max:,.0f} USD · "
        f"Bono de +{bonus_m} cuotas mensuales adicionales al finalizar el pago del crédito · "
        "Comunicación al vendedor en inglés (EE. UU.)."
    )


def _firma_contacto_vendedor(correo_contacto: str | None = None) -> list[str]:
    """Construye el bloque de firma en inglés con el correo empresarial de adquisiciones."""
    email = (
        correo_contacto
        if correo_contacto is not None
        else settings.NEGOTIATION_CONTACT_EMAIL
    ).strip()
    if email:
        return ["Best regards,", f"Acquisitions Team | {email}"]
    return ["Best regards,"]


def calcular_cuota_inicial_objetivo_usd(
    precio_usd: float,
    *,
    pct: float | None = None,
    tope_usd: float | None = None,
) -> float:
    """Calcula la cuota inicial de referencia (15% del precio, máximo $20,000 USD)."""
    ratio = pct if pct is not None else settings.NEGOTIATION_DOWN_PAYMENT_PCT
    cap = tope_usd if tope_usd is not None else settings.NEGOTIATION_DOWN_PAYMENT_CAP_USD
    if precio_usd <= 0:
        return 0.0
    return round(min(precio_usd * ratio, cap), 2)


ETAPAS_COMUNICACION_VENDEDOR: tuple[str, ...] = (
    "apertura",
    "estado_y_ocupacion",
    "habitabilidad_y_section8",
    "oferta_seller_financing",
)


def construir_correo_etapa_vendedor(
    *,
    etapa: int,
    ubicacion: str,
    url_origen: str = "",
    contacto_vendedor: str | None = None,
    precio_publicado_usd: float | None = None,
    precio_oferta_usd: float | None = None,
    down_payment_min_usd: float | None = None,
    down_payment_max_usd: float | None = None,
    descuento_down_payment_usd: float | None = None,
    bonus_extra_months: int | None = None,
    condiciones_extra: str | None = None,
    correo_contacto: str | None = None,
) -> tuple[str, str]:
    """Genera el asunto y cuerpo en inglés según la etapa de relación con el vendedor.

    Etapas:
    1. apertura: primer contacto cordial sin oferta económica.
    2. estado_y_ocupacion: consulta condición física, si está arrendada o vacía y situación.
    3. habitabilidad_y_section8: consulta tiempo para estar habitable y propone avanzar con Section 8.
    4. oferta_seller_financing: presenta oferta con cuota inicial baja y bono extra post-pago.
    """
    if etapa not in (1, 2, 3, 4):
        raise ValueError(f"Etapa inválida: {etapa}. Debe ser 1, 2, 3 o 4.")

    saludo = f"Hello {contacto_vendedor}," if contacto_vendedor else "Hello,"
    dp_min = (
        down_payment_min_usd
        if down_payment_min_usd is not None
        else settings.NEGOTIATION_DOWN_PAYMENT_MIN_USD
    )
    dp_max = (
        down_payment_max_usd
        if down_payment_max_usd is not None
        else settings.NEGOTIATION_DOWN_PAYMENT_MAX_USD
    )
    bonus_m = (
        bonus_extra_months
        if bonus_extra_months is not None
        else settings.NEGOTIATION_BONUS_EXTRA_MONTHS
    )
    ref_url = f" ({url_origen})" if url_origen else ""

    if etapa == 1:
        asunto = f"Question regarding {ubicacion}"
        lineas = [
            saludo,
            "",
            f"I came across your property at {ubicacion}{ref_url} and wanted to reach out directly.",
            "Before getting into numbers, could you confirm if the property is still available and if the seller is open to a brief conversation?",
            "",
            *_firma_contacto_vendedor(correo_contacto),
        ]
        return asunto, "\n".join(lineas)

    if etapa == 2:
        asunto = f"Re: {ubicacion} - Property condition & occupancy"
        lineas = [
            saludo,
            "",
            f"Thank you for getting back to me about {ubicacion}.",
            "To better understand the property before putting anything in writing, could you share a bit more about its current situation?",
            "- What is the overall physical condition of the home (roof, HVAC, plumbing, electrical)?",
            "- Is the property currently tenant-occupied (and if so, what is the current rent/lease status) or vacant?",
            "- Is there any particular timeline or reason for selling that we should keep in mind?",
            "",
            *_firma_contacto_vendedor(correo_contacto),
        ]
        return asunto, "\n".join(lineas)

    if etapa == 3:
        asunto = f"Re: {ubicacion} - Rent-ready timeline, Section 8 & Seller Financing"
        lineas = [
            saludo,
            "",
            f"I appreciate the details on {ubicacion}.",
            "How long do you estimate it would take for the home to be fully habitable and rent-ready?",
            (
                "One advantage on our side is that if we reach an agreement, we can immediately "
                "submit and enroll the property into the Section 8 (Housing Choice Voucher) program "
                "right away so we save time on inspections and paperwork while closing."
            ),
            (
                "Also, before preparing an offer, would the seller be open to selling on direct "
                "installments (Seller Financing) instead of an all-cash transaction? If so, what is "
                "the maximum repayment term (how many years maximum) you would consider for the financing?"
            ),
            "",
            *_firma_contacto_vendedor(correo_contacto),
        ]
        return asunto, "\n".join(lineas)

    # etapa == 4: oferta formal con desglose numérico exacto
    asunto = f"Offer Proposal (Seller Financing): {ubicacion}"
    precio_val = precio_oferta_usd if precio_oferta_usd is not None else 100000.0
    dp_std = (
        dp_min + descuento_down_payment_usd
        if descuento_down_payment_usd is not None
        else calcular_cuota_inicial_objetivo_usd(precio_val)
    )
    dp_std = min(dp_std, settings.NEGOTIATION_DOWN_PAYMENT_CAP_USD)
    dp_low = min(dp_min, dp_std)
    bono_extra = max(0.0, dp_std - dp_low)
    saldo_financiado = max(0.0, precio_val - dp_low)
    total_vendedor = dp_low + saldo_financiado + bono_extra
    lista_txt = f" (listed at ${precio_publicado_usd:,.0f})" if precio_publicado_usd is not None else ""
    lineas = [
        saludo,
        "",
        f"Thank you for taking the time to walk me through the details on {ubicacion}{lista_txt}.",
        "Now that we understand the property's condition, timeline, and openness to Seller Financing, here is our exact offer breakdown so the seller never loses:",
        f"- Purchase Price: ${precio_val:,.0f} USD",
        f"- Standard Down Payment: ${dp_std:,.0f} USD -> Lowered at Closing to: ${dp_low:,.0f} USD (a ${bono_extra:,.0f} USD reduction)",
        f"- Financed Balance Owed: ${saldo_financiado:,.0f} USD (${precio_val:,.0f} - ${dp_low:,.0f})",
        f"- Post-Payoff Bonus: ${bono_extra:,.0f} USD paid in full after the ${saldo_financiado:,.0f} USD balance is paid off (plus up to {bonus_m} extra monthly bonus payments if applicable)",
        f"- Total Payout to Seller: ${total_vendedor:,.0f} USD in principal + bonus (${dp_low:,.0f} down + ${saldo_financiado:,.0f} financed + ${bono_extra:,.0f} bonus) PLUS all normal interest over the financing term",
        "- Preferred Term: 15 to 20-year term with the option to make extra principal payments and early payoff without prepayment penalty",
        "",
        "In short, you earn the full value of the house, plus the extra bonus, plus the normal interest. How much you choose to lower the initial down payment is completely your decision and directly matches the extra bonus you want to earn at the end.",
    ]
    if condiciones_extra and condiciones_extra.strip():
        lineas.append(f"Additional notes: {condiciones_extra.strip()}")
    lineas.extend(
        [
            "",
            "If this structure works for the seller, please let me know and I will send over a non-binding Letter of Intent for review.",
            "",
            *_firma_contacto_vendedor(correo_contacto),
            "[Non-binding inquiry draft generated by OpenClaw — subject to formal written agreement and inspection]",
        ]
    )
    return asunto, "\n".join(lineas)


async def redactar_respuesta_contextual_ia(
    *,
    remitente: str,
    asunto: str,
    mensaje_entrante: str,
    ubicacion: str = "",
    precio_usd: float | None = None,
) -> tuple[str, str]:
    """Adapta la respuesta en inglés al contexto real del correo usando Ollama como guía."""
    _, guia_etapa2 = construir_correo_etapa_vendedor(
        etapa=2,
        ubicacion=ubicacion or asunto or "the property",
    )
    asunto_resp = asunto if asunto.lower().startswith("re:") else f"Re: {asunto}"

    base_url = settings.OLLAMA_BASE_URL.strip().rstrip("/")
    api_key = settings.OLLAMA_API_KEY.strip()
    if not base_url or not api_key or not mensaje_entrante.strip():
        return asunto_resp, guia_etapa2

    dp_ref = (
        calcular_cuota_inicial_objetivo_usd(precio_usd)
        if precio_usd and precio_usd > 0
        else None
    )
    dp_regla = (
        f"Target down payment is 15% capped at $20,000 USD max (for ${precio_usd:,.0f} -> ${dp_ref:,.0f} USD)."
        if dp_ref is not None
        else "Target down payment is 15% of the purchase price, never exceeding $20,000 USD."
    )
    system_prompt = (
        "You are an acquisitions specialist at JeiKeiSolutions LLC replying in English to a US property "
        "seller or listing agent. Use our 4-stage strategy ONLY as a guide and adapt directly to what they wrote:\n"
        "1) Acknowledge and answer whatever they asked.\n"
        "2) Before making an offer, clarify property condition, occupancy (tenant-occupied vs vacant), "
        "rent-ready timeline, whether they are open to Seller Financing (direct payments with the owner), "
        "and maximum repayment term in years.\n"
        "3) Mention we can enroll the property in Section 8 immediately upon agreement to save closing time.\n"
        f"4) {dp_regla} Any reduction the seller grants on the down payment is their choice and is paid back "
        "as an extra bonus after full payoff (so they earn property value + bonus + normal interest), "
        "preferring a 15-20 year term with early payoff / principal curtailment flexibility.\n"
        "Sign as: Acquisitions Team | " + settings.NEGOTIATION_CONTACT_EMAIL + "\n"
        "Return ONLY valid JSON with keys \"subject\" and \"body\"."
    )
    user_prompt = (
        f"From: {remitente}\n"
        f"Subject: {asunto}\n"
        f"Property: {ubicacion or '(see subject/message)'}\n"
        f"Incoming message:\n{mensaje_entrante[:3000]}"
    )

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{base_url}/api/chat",
                headers={"X-API-Key": api_key, "Content-Type": "application/json"},
                json={
                    "model": settings.OLLAMA_MODEL,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                    "format": "json",
                },
            )
            resp.raise_for_status()
            content = resp.json().get("message", {}).get("content", "")
            parsed = json.loads(content)
            subj = str(parsed.get("subject") or "").strip() or asunto_resp
            body = str(parsed.get("body") or "").strip() or guia_etapa2
            return subj, body
    except Exception as exc:
        logger.warning("ollama_contextual_reply_fallback", extra={"error": str(exc)})
        return asunto_resp, guia_etapa2


def construir_mensaje_ingles_vendedor(
    *,
    ubicacion: str,
    url_origen: str,
    precio_publicado_usd: float,
    precio_oferta_usd: float,
    condiciones_extra: str | None = None,
    contacto_vendedor: str | None = None,
    down_payment_min_usd: float | None = None,
    down_payment_max_usd: float | None = None,
    bonus_extra_months: int | None = None,
    correo_contacto: str | None = None,
) -> str:
    """Redacta el mensaje inicial en inglés para el vendedor/agente en EE. UU."""
    dp_min = (
        down_payment_min_usd
        if down_payment_min_usd is not None
        else settings.NEGOTIATION_DOWN_PAYMENT_MIN_USD
    )
    dp_max = (
        down_payment_max_usd
        if down_payment_max_usd is not None
        else settings.NEGOTIATION_DOWN_PAYMENT_MAX_USD
    )
    bonus_m = (
        bonus_extra_months
        if bonus_extra_months is not None
        else settings.NEGOTIATION_BONUS_EXTRA_MONTHS
    )
    saludo = f"Hello {contacto_vendedor}," if contacto_vendedor else "Hello,"
    lineas = [
        saludo,
        "",
        f"I am interested in purchasing the property at {ubicacion} ({url_origen}).",
        (
            f"Based on the listed price of ${precio_publicado_usd:,.0f}, I would like to propose "
            f"a purchase price of ${precio_oferta_usd:,.0f} structured with Seller Financing."
        ),
        (
            f"To make this a smooth, win-win transaction, I am looking for a low down payment "
            f"in the range of ${dp_min:,.0f} to ${dp_max:,.0f} USD."
        ),
        (
            f"In exchange for the lower down payment and seller-financed terms, I am willing to "
            f"offer an additional bonus of {bonus_m} extra monthly payments paid after the full "
            "payoff of the seller-financed note."
        ),
    ]
    if condiciones_extra and condiciones_extra.strip():
        lineas.append(f"Additional terms / notes: {condiciones_extra.strip()}")

    lineas.extend(
        [
            "",
            (
                "Would the seller be open to discussing seller financing terms and reviewing a "
                "non-binding Letter of Intent? Please let me know the best way to connect."
            ),
            "",
            *_firma_contacto_vendedor(correo_contacto),
            "[Non-binding inquiry draft generated by OpenClaw — subject to formal written agreement and inspection]",
        ]
    )
    return "\n".join(lineas)


def construir_respuesta_ingles_vendedor(
    *,
    ubicacion: str,
    mensaje_vendedor: str,
    precio_oferta_actual_usd: float,
    down_payment_min_usd: float | None = None,
    down_payment_max_usd: float | None = None,
    bonus_extra_months: int | None = None,
    correo_contacto: str | None = None,
) -> tuple[str, dict[str, object]]:
    """Analiza un mensaje del vendedor y redacta un borrador de respuesta en inglés."""
    dp_min = (
        down_payment_min_usd
        if down_payment_min_usd is not None
        else settings.NEGOTIATION_DOWN_PAYMENT_MIN_USD
    )
    dp_max = (
        down_payment_max_usd
        if down_payment_max_usd is not None
        else settings.NEGOTIATION_DOWN_PAYMENT_MAX_USD
    )
    bonus_m = (
        bonus_extra_months
        if bonus_extra_months is not None
        else settings.NEGOTIATION_BONUS_EXTRA_MONTHS
    )

    extraccion = extraer_datos_comerciales_mensaje(mensaje_vendedor)
    texto_low = (mensaje_vendedor or "").lower()
    menciona_sf = any(
        tok in texto_low
        for tok in ("seller financ", "owner financ", "carry", "note", "installment", "terms")
    )
    menciona_down = any(tok in texto_low for tok in ("down payment", "downpayment", "down", "cash"))

    precio_ref = extraccion.precio_solicitado_usd or precio_oferta_actual_usd
    bloques = [
        f"Hello, thank you for your reply regarding {ubicacion}.",
    ]
    if extraccion.precio_solicitado_usd is not None:
        bloques.append(
            f"We reviewed your price indication of ${extraccion.precio_solicitado_usd:,.0f} "
            f"alongside our current offer of ${precio_oferta_actual_usd:,.0f}."
        )
    if menciona_sf:
        bloques.append("We appreciate your openness to discussing seller financing terms.")
    else:
        bloques.append(
            "We would still love to explore a Seller Financing structure that maximizes total "
            "long-term payout for the seller while keeping closing simple and fast."
        )
    if menciona_down:
        bloques.append(
            f"Our goal is to keep the initial down payment between ${dp_min:,.0f} and "
            f"${dp_max:,.0f} USD. To compensate the seller for accepting a lower down payment, "
            f"we include a contractual bonus of {bonus_m} additional monthly payments payable "
            "after full payoff of the note (subject to written agreement and legal/tax review)."
        )
    else:
        bloques.append(
            f"Specifically, we are proposing ${dp_min:,.0f}–${dp_max:,.0f} USD down at closing "
            f"plus a bonus of {bonus_m} extra monthly payments after the loan is paid off "
            f"(target price: ${precio_ref:,.0f})."
        )
    if extraccion.dias_cierre_solicitados is not None:
        bloques.append(
            f"We can work toward your requested {extraccion.dias_cierre_solicitados}-day closing timeline."
        )

    bloques.append(
        "Please let us know what monthly payment and interest rate structure would work best for "
        "the seller so we can prepare a non-binding written Letter of Intent."
    )
    bloques.append("\n".join(_firma_contacto_vendedor(correo_contacto)))
    bloques.append(
        "[Non-binding reply draft in English — review and send manually to the seller/agent]"
    )

    analisis: dict[str, object] = {
        "precio_solicitado_usd": extraccion.precio_solicitado_usd,
        "dias_cierre_solicitados": extraccion.dias_cierre_solicitados,
        "menciona_as_is": extraccion.menciona_as_is,
        "menciona_inspeccion": extraccion.menciona_inspeccion,
        "menciona_seller_financing": menciona_sf,
        "menciona_down_payment": menciona_down,
        "confianza_extraccion": extraccion.confianza_extraccion,
        "atributos_protegidos_ignorados": extraccion.atributos_protegidos_ignorados,
    }
    return "\n\n".join(bloques), analisis


def generar_reporte_negociaciones(
    filas: Sequence[tuple[Oferta, Propiedad, Sequence[OfertaEvento]]],
    *,
    fecha_local: datetime,
) -> str:
    """Construye el reporte diario de estado de negociaciones para el operador."""
    activas = [f for f in filas if f[0].estado in _ESTADOS_ACTIVOS]
    cerradas = [f for f in filas if f[0].estado not in _ESTADOS_ACTIVOS]
    total_mensajes_vendedor = sum(
        sum(1 for ev in eventos if ev.actor == "vendedor") for _, _, eventos in filas
    )

    lineas = [
        f"📊 REPORTE DIARIO DE NEGOCIACIONES — {fecha_local.strftime('%Y-%m-%d %H:%M %Z').strip()}",
        f"Estrategia activa: {estrategia_seller_financing_resumen()}",
        (
            f"Resumen: {len(activas)} activas | {len(cerradas)} cerradas/rechazadas | "
            f"{total_mensajes_vendedor} comunicaciones del vendedor registradas"
        ),
    ]

    if not activas:
        lineas.extend(
            [
                "",
                "No hay negociaciones activas en este momento.",
                "Aprueba una propiedad en Telegram con ✅ Aprobar / Negociar para iniciar una.",
            ]
        )
        return "\n".join(lineas)

    lineas.append("")
    for idx, (oferta, prop, eventos) in enumerate(activas, start=1):
        prefijo = str(oferta.id)[:8]
        contacto = extraer_contacto_vendedor(prop.descripcion_cruda) or (
            f"Vendedor/agente ({prop.plataforma})"
        )
        msgs_vendedor = [ev for ev in eventos if ev.actor == "vendedor"]
        ultimo_ev = eventos[0] if eventos else None
        ultimo_txt = (
            f"{ultimo_ev.actor}: {(ultimo_ev.notas or ultimo_ev.estado_nuevo)[:110]}"
            if ultimo_ev is not None
            else "Sin comunicaciones registradas aún"
        )
        contra_txt = (
            f" | Contraoferta: ${float(oferta.importe_contraoferta_usd):,.0f}"
            if oferta.importe_contraoferta_usd is not None
            else ""
        )
        lineas.append(
            f"{idx}. [{oferta.estado.upper()}] {prop.ubicacion}\n"
            f"   ID: {prefijo} | Oferta: ${float(oferta.importe_usd):,.0f}{contra_txt}\n"
            f"   Contacto: {contacto} | Publicación: {prop.url_origen}\n"
            f"   Comunicaciones vendedor: {len(msgs_vendedor)} | Último: {ultimo_txt}"
        )

    lineas.extend(
        [
            "",
            "Comandos: /msg <ID_8_chars> <mensaje del vendedor> para registrar y generar respuesta en inglés · /reporte para actualizar ahora.",
        ]
    )
    return "\n".join(lineas)


async def consultar_negociaciones_y_generar_reporte(
    *,
    fecha_local: datetime | None = None,
) -> str:
    """Consulta PostgreSQL y construye el reporte consolidado de negociaciones."""
    tz = resolver_zona_horaria()
    ahora = fecha_local if fecha_local is not None else datetime.now(tz)

    async with unidad_de_trabajo() as unidad:
        res_ofertas = await unidad.sesion.execute(
            select(Oferta, Propiedad)
            .join(Propiedad, Propiedad.id == Oferta.propiedad_id)
            .order_by(Oferta.actualizada_en.desc())
            .limit(50)
        )
        pares = list(res_ofertas.all())
        oferta_ids = [of.id for of, _ in pares]

        eventos_por_oferta: dict[object, list[OfertaEvento]] = {}
        if oferta_ids:
            res_ev = await unidad.sesion.execute(
                select(OfertaEvento)
                .where(OfertaEvento.oferta_id.in_(oferta_ids))
                .order_by(OfertaEvento.ocurrido_en.desc())
            )
            for ev in res_ev.scalars().all():
                eventos_por_oferta.setdefault(ev.oferta_id, []).append(ev)

    filas = [(of, prop, eventos_por_oferta.get(of.id, [])) for of, prop in pares]
    return generar_reporte_negociaciones(filas, fecha_local=ahora)


async def enviar_reporte_diario_si_corresponde(
    *,
    now_utc: datetime | None = None,
    force: bool = False,
    notifier: TelegramNotifierAdapter | None = None,
) -> bool:
    """Envía el reporte diario por Telegram a partir de las 11:00 AM (1 vez por día)."""
    tz = resolver_zona_horaria()
    ahora_utc = now_utc if now_utc is not None else datetime.now(UTC)
    ahora_local = ahora_utc.astimezone(tz)

    objetivo_min = settings.NEGOTIATION_REPORT_HOUR * 60 + settings.NEGOTIATION_REPORT_MINUTE
    actual_min = ahora_local.hour * 60 + ahora_local.minute
    if not force and actual_min < objetivo_min:
        return False

    dia_clave = f"{DAILY_REPORT_KEY_PREFIX}{ahora_local.date().isoformat()}"
    if not force:
        reclamado = await redis_client.set(dia_clave, "1", nx=True, ex=172800)
        if not reclamado:
            return False

    chat_id = str(settings.TG_CHAT_ID or "").strip()
    if not chat_id:
        logger.warning("reporte_diario_sin_chat_id")
        return False

    reporte = await consultar_negociaciones_y_generar_reporte(fecha_local=ahora_local)
    bot = notifier if notifier is not None else TelegramNotifierAdapter()
    ok, err = await bot.send_message(chat_id, reporte)
    if not ok:
        if not force:
            await redis_client.delete(dia_clave)
        logger.warning("reporte_diario_error_envio", extra={"error": err})
        return False

    logger.info(
        "reporte_diario_negociaciones_enviado",
        extra={"fecha_local": ahora_local.isoformat(), "force": force},
    )
    return True
