"""Webhook de comandos de Telegram endurecido con confirmación en 2 pasos (S2-05).

Capas de seguridad antes de ejecutar cualquier retiro:
1. Autenticación: secret_token de Telegram o API key táctica.
2. Allowlist estricta de chats (TG_ALLOWED_CHAT_IDS) — fail-closed obligatoria.
3. Deduplicación de update_id en Redis (fail-closed).
4. Cero montos ni destinos hardcodeados: exige /buy <monto_usdt> <destino> validado contra env.
5. Confirmación en 2 pasos por Telegram (botones inline) con token de un solo uso y TTL.
6. Modo sandbox obligatorio (BUY_MODE=sandbox) e Idempotency-Key hacia UAO_SCALPING_API.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import secrets
import uuid
from typing import Annotated, Any

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, status

from app.core.config import settings
from app.core.redis_client import redis_client
from app.core.security import CABECERA_API_KEY, hash_api_key
from app.services.telegram_workflow import procesar_interaccion_telegram

logger = logging.getLogger("OpenClaw.Comandos")

router = APIRouter(prefix="/v1/webhook", tags=["comandos"])

CABECERA_SECRETO = "X-Telegram-Bot-Api-Secret-Token"
PREFIJO_DEDUPE = "openclaw:tg:update:"
PREFIJO_BUY_PENDING = "openclaw:tg:buy_pending:"

BUY_CONFIRM_PREFIX = "buy_confirm:"
BUY_CANCEL_PREFIX = "buy_cancel:"

# Configuración por variables de entorno (sin destinos ni montos fijos en código)
BUY_CONFIRM_TTL_SEGUNDOS = int(os.getenv("BUY_CONFIRM_TTL_SEGUNDOS", "120"))
MAX_BUY_AMOUNT_USDT = float(os.getenv("MAX_BUY_AMOUNT_USDT", "0"))
ALLOWED_DESTINATIONS = {
    d.strip()
    for d in os.getenv("BUY_ALLOWED_DESTINATIONS", "").split(",")
    if d.strip()
}


def _clave_tactica_valida(valor: str | None) -> bool:
    esperada = settings.api_key_hash
    if not esperada or not valor:
        return False
    return hmac.compare_digest(hash_api_key(valor), esperada)


def _tg_bot_token() -> str:
    token = getattr(settings, "TG_BOT_TOKEN", None) or os.getenv("TG_BOT_TOKEN", "")
    return str(token).strip()


async def _tg_api_post(metodo: str, payload: dict[str, Any]) -> None:
    token = _tg_bot_token()
    if not token:
        logger.error("tg_bot_token_no_configurado")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="TG_BOT_TOKEN no esta configurado para confirmaciones",
        )
    url = f"https://api.telegram.org/bot{token}/{metodo}"
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(url, json=payload)
        resp.raise_for_status()


async def _responder_callback(callback_id: str, texto: str) -> None:
    if not callback_id:
        return
    try:
        await _tg_api_post(
            "answerCallbackQuery",
            {"callback_query_id": callback_id, "text": texto, "show_alert": False},
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("tg_answer_callback_error", extra={"error": str(exc)})


async def _editar_mensaje_tg(chat_id: int, message_id: int | None, texto: str) -> None:
    if not message_id:
        return
    try:
        await _tg_api_post(
            "editMessageText",
            {"chat_id": chat_id, "message_id": message_id, "text": texto},
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("tg_edit_message_error", extra={"error": str(exc)})


async def autorizar_webhook(
    x_telegram_bot_api_secret_token: Annotated[
        str | None, Header(alias=CABECERA_SECRETO)
    ] = None,
    x_openclaw_tactical_key: Annotated[
        str | None, Header(alias=CABECERA_API_KEY)
    ] = None,
) -> str:
    """Acepta el secret_token de Telegram o, en su defecto, la API key tactica."""
    esperado = settings.TG_WEBHOOK_SECRET.strip()

    if esperado and x_telegram_bot_api_secret_token:
        if hmac.compare_digest(x_telegram_bot_api_secret_token, esperado):
            return "telegram"
        logger.warning("webhook_secreto_invalido")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="El secret_token del webhook no es valido",
        )

    if _clave_tactica_valida(x_openclaw_tactical_key):
        return "api_key"

    if not esperado:
        if settings.APP_ENV == "prod":
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="El webhook no tiene secret_token configurado",
            )
        return "sin_secreto_dev"

    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Credenciales del webhook invalidas",
    )


async def _update_es_nuevo(update_id: int) -> bool:
    """Marca el update como visto; False si ya se proceso antes."""
    clave = f"{PREFIJO_DEDUPE}{update_id}"
    try:
        creado = await redis_client.set(
            clave, "1", nx=True, ex=settings.TG_DEDUPE_TTL_SEGUNDOS
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("dedupe_no_disponible", extra={"error": str(exc)})
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No se puede verificar la idempotencia del update",
        ) from exc
    return bool(creado)


def _validar_chat_autorizado(chat_id: int | None) -> int:
    """Restringe el webhook exclusivamente a TG_ALLOWED_CHAT_IDS (fail-closed)."""
    autorizados = settings.chats_autorizados
    if not autorizados:
        logger.error("webhook_rechazado_sin_allowlist")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="TG_ALLOWED_CHAT_IDS debe estar configurado para operar el webhook",
        )
    if chat_id is None or chat_id not in autorizados:
        logger.warning("chat_no_autorizado", extra={"chat_id": str(chat_id)})
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Chat no autorizado para comandos",
        )
    return int(chat_id)


def _parsear_comando_buy(texto: str) -> tuple[float, str]:
    """Formato obligatorio: /buy <monto_usdt> <destino> (sin valores hardcodeados)."""
    if MAX_BUY_AMOUNT_USDT <= 0:
        raise ValueError("MAX_BUY_AMOUNT_USDT no esta configurado en el entorno")
    if not ALLOWED_DESTINATIONS:
        raise ValueError("BUY_ALLOWED_DESTINATIONS no esta configurado en el entorno")

    partes = texto.split()
    if len(partes) != 3:
        raise ValueError("Uso obligatorio: /buy <monto_usdt> <destino>")

    try:
        monto = float(partes[1])
    except ValueError as exc:
        raise ValueError("El monto debe ser numerico") from exc

    if monto <= 0 or monto > MAX_BUY_AMOUNT_USDT:
        raise ValueError(
            f"Monto fuera de rango (debe ser > 0 y <= {MAX_BUY_AMOUNT_USDT:.2f} USDT)"
        )

    destino = partes[2].strip()
    if destino not in ALLOWED_DESTINATIONS:
        raise ValueError(f"Destino no permitido: {destino}")

    return monto, destino


async def _solicitar_confirmacion_buy(
    chat_id: int,
    user_id: int | None,
    monto: float,
    destino: str,
) -> dict[str, str]:
    token = secrets.token_urlsafe(12)
    orden = {
        "token": token,
        "chat_id": chat_id,
        "user_id": user_id,
        "asset": "USDT",
        "amount": monto,
        "destination": destino,
        "urgency": "high",
        "idempotency_key": str(uuid.uuid4()),
        "mode": settings.BUY_MODE,
    }

    clave = f"{PREFIJO_BUY_PENDING}{token}"
    await redis_client.set(clave, json.dumps(orden), ex=BUY_CONFIRM_TTL_SEGUNDOS)

    resumen = (
        f"⚠️ Confirmación requerida ({settings.BUY_MODE})\n"
        f"• Monto: {monto:,.2f} USDT\n"
        f"• Destino: {destino}\n"
        f"• Expira en: {BUY_CONFIRM_TTL_SEGUNDOS}s\n\n"
        f"¿Confirmas ejecutar este retiro?"
    )
    teclado = {
        "inline_keyboard": [
            [
                {
                    "text": "✅ Confirmar retiro",
                    "callback_data": f"{BUY_CONFIRM_PREFIX}{token}",
                },
                {
                    "text": "❌ Cancelar",
                    "callback_data": f"{BUY_CANCEL_PREFIX}{token}",
                },
            ]
        ]
    }

    await _tg_api_post(
        "sendMessage",
        {"chat_id": chat_id, "text": resumen, "reply_markup": teclado},
    )

    logger.info(
        "buy_pendiente_confirmacion",
        extra={"chat_id": str(chat_id), "amount": monto, "destination": destino},
    )
    return {"status": "Pendiente de confirmacion por Telegram"}


async def _consumir_orden_pendiente(token: str) -> dict[str, Any] | None:
    """Lee y borra atomicamente la orden pendiente para impedir doble ejecucion."""
    clave = f"{PREFIJO_BUY_PENDING}{token}"
    pipe = redis_client.pipeline()
    pipe.get(clave)
    pipe.delete(clave)
    raw, _deleted = await pipe.execute()
    if not raw:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    return json.loads(raw)


async def _procesar_callback_buy(callback: dict[str, Any]) -> dict[str, str]:
    data = str(callback.get("data") or "")
    callback_id = str(callback.get("id") or "")
    msg = callback.get("message") or {}
    chat_id = _validar_chat_autorizado((msg.get("chat") or {}).get("id"))
    message_id = msg.get("message_id")
    user_id = (callback.get("from") or {}).get("id")

    if data.startswith(BUY_CANCEL_PREFIX):
        token = data.removeprefix(BUY_CANCEL_PREFIX)
        await redis_client.delete(f"{PREFIJO_BUY_PENDING}{token}")
        await _responder_callback(callback_id, "Operación cancelada")
        await _editar_mensaje_tg(
            chat_id, message_id, "❌ Retiro cancelado por el usuario."
        )
        logger.info(
            "buy_cancelado", extra={"chat_id": str(chat_id), "user_id": str(user_id)}
        )
        return {"status": "Compra cancelada"}

    token = data.removeprefix(BUY_CONFIRM_PREFIX)
    orden = await _consumir_orden_pendiente(token)
    if not orden:
        await _responder_callback(callback_id, "Solicitud expirada o ya procesada")
        await _editar_mensaje_tg(
            chat_id, message_id, "⏱️ Solicitud expirada o ya procesada."
        )
        return {"status": "Solicitud expirada o ya procesada"}

    if orden.get("chat_id") != chat_id:
        logger.warning("buy_confirm_chat_mismatch", extra={"chat_id": str(chat_id)})
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="El chat no coincide con la solicitud original",
        )

    if settings.BUY_MODE != "sandbox":
        await _responder_callback(callback_id, "BUY_MODE no está en sandbox")
        await _editar_mensaje_tg(
            chat_id, message_id, "🚫 Bloqueado: BUY_MODE no está en sandbox."
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Compra deshabilitada: BUY_MODE no esta en modo sandbox",
        )

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{settings.UAO_SCALPING_API}/request-withdrawal",
                headers={"Idempotency-Key": orden["idempotency_key"]},
                json={
                    "asset": orden["asset"],
                    "amount": orden["amount"],
                    "urgency": orden["urgency"],
                    "destination": orden["destination"],
                },
            )
            resp.raise_for_status()
    except httpx.HTTPError as exc:
        logger.error(
            "buy_error_servicio_liquidez",
            extra={"error": str(exc), "idempotency_key": orden["idempotency_key"]},
        )
        await _responder_callback(
            callback_id, "Error al contactar el servicio de liquidez"
        )
        await _editar_mensaje_tg(
            chat_id, message_id, "⚠️ Error al ejecutar el retiro. Revisa los logs."
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Error al ejecutar solicitud en UAO_SCALPING_API",
        ) from exc

    logger.warning(
        "compra_confirmada_enviada",
        extra={
            "modo": settings.BUY_MODE,
            "amount": orden["amount"],
            "destination": orden["destination"],
            "idempotency_key": orden["idempotency_key"],
            "confirmed_by": str(user_id),
        },
    )
    await _responder_callback(callback_id, "Retiro confirmado y enviado")
    await _editar_mensaje_tg(
        chat_id,
        message_id,
        f"✅ Retiro confirmado ({settings.BUY_MODE})\n"
        f"• Monto: {orden['amount']:,.2f} {orden['asset']}\n"
        f"• Destino: {orden['destination']}\n"
        f"• ID: {orden['idempotency_key']}",
    )
    return {"status": "Ejecutando Liquidacion UAO_Grid (confirmado por Telegram)"}


@router.post(
    "/telegram-comando",
    summary="Procesa un comando de Telegram",
    responses={
        403: {"description": "Chat no autorizado o credenciales invalidas"},
        502: {"description": "Error en servicio externo de liquidez"},
        503: {"description": "Deduplicacion o bot no disponible"},
    },
)
async def procesar_comando_telegram(
    update: dict[str, Any],
    identidad: Annotated[str, Depends(autorizar_webhook)],
) -> dict[str, str]:
    update_id = update.get("update_id")
    if isinstance(update_id, int) and not await _update_es_nuevo(update_id):
        logger.info("update_duplicado", extra={"update_id": update_id, "via": identidad})
        return {"status": "Update duplicado ignorado"}

    callback = update.get("callback_query")
    if isinstance(callback, dict):
        cb_data = str(callback.get("data") or "")
        if cb_data.startswith((BUY_CONFIRM_PREFIX, BUY_CANCEL_PREFIX)):
            return await _procesar_callback_buy(callback)

        cb_chat_id = ((callback.get("message") or {}).get("chat") or {}).get("id")
        _validar_chat_autorizado(cb_chat_id)
        resultado = await procesar_interaccion_telegram(update)
        return {"status": str(resultado.get("status") or "ok")}

    mensaje = update.get("message") or {}
    chat_id = _validar_chat_autorizado((mensaje.get("chat") or {}).get("id"))

    texto = str(mensaje.get("text", "")).strip()
    if not texto.startswith("/buy"):
        cmd = texto.split(maxsplit=1)[0].lower().split("@", 1)[0] if texto else ""
        if cmd in ("/msg", "/vendedor", "/reporte", "/negociaciones") or (
            texto and not texto.startswith("/")
        ):
            resultado = await procesar_interaccion_telegram(update)
            estado_res = str(resultado.get("status") or "")
            if estado_res in (
                "negociacion_iniciada",
                "comunicacion_vendedor_registrada",
                "reporte_enviado",
            ):
                return {"status": estado_res}
        return {"status": "Comando ignorado"}

    # Paso 1 de /buy: validar modo sandbox y argumentos; enviar botones de confirmacion
    if settings.BUY_MODE != "sandbox":
        logger.warning("compra_rechazada", extra={"motivo": "buy_mode_disabled"})
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Compra deshabilitada: BUY_MODE no esta en modo sandbox",
        )

    try:
        monto, destino = _parsear_comando_buy(texto)
    except ValueError as exc:
        await _tg_api_post("sendMessage", {"chat_id": chat_id, "text": f"❌ {exc}"})
        return {"status": "Argumentos de /buy invalidos"}

    user_id = (mensaje.get("from") or {}).get("id")
    return await _solicitar_confirmacion_buy(chat_id, user_id, monto, destino)
