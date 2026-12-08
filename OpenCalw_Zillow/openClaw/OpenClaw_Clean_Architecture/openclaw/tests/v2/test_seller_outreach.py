"""Suite pytest sin red para `seller_outreach.py` (Email corporativo, WhatsApp, Telegram y Llamadas)."""

from __future__ import annotations

import os
import pytest

from app.services.outreach import (
    CorporateIdentityConfig,
    PropertyOutreachBrief,
    SellerContact,
    SellerOutreachGuard,
)


def _sample_seller() -> SellerContact:
    return SellerContact(
        nombre="Marcus Vance",
        email="mvance@detroitrealtygroup.com",
        telefono_e164="+13135550199",
        telegram_target="@mvance_detroit",
        rol="listing_agent",
    )


def _sample_property() -> PropertyOutreachBrief:
    return PropertyOutreachBrief(
        propiedad_id="fp-detroit-901",
        direccion="1420 Oak St",
        ciudad_estado="Detroit, MI 48201",
        precio_listado_usd=98_000.0,
        oferta_objetivo_usd=84_000.0,
        renta_hud_fmr_mensual=1_380.0,
        estrategia="seller_finance_or_cash",
    )


@pytest.mark.asyncio
async def test_cuatro_canales_en_sandbox_con_correo_empresarial_y_2fa():
    os.environ["OPENCLAW_OUTREACH_MODE"] = "sandbox"
    os.environ["OPENCLAW_TELEGRAM_ALLOWED_CHAT_IDS"] = "990011"
    os.environ["OPENCLAW_CORP_EMAIL"] = "acquisitions@jeikeisolutions.com"
    os.environ["OPENCLAW_CORP_COMPANY"] = "JeiKeiSolutions LLC"

    guard = SellerOutreachGuard()
    seller = _sample_seller()
    prop = _sample_property()

    for canal in ("email", "whatsapp", "telegram", "call"):
        pend = await guard.solicitar_contacto(
            canal=canal,
            vendedor=seller,
            propiedad=prop,
            chat_id="990011",
        )
        assert pend["status"] == "pending_2fa"
        assert "acquisitions@jeikeisolutions.com" in pend["remitente_corporativo"]
        token = pend["confirm_command"].split()[1]

        res = await guard.confirmar_contacto(token=token, chat_id="990011")
        assert res.estado == "simulated_sandbox"
        assert res.contacted_external is False
        assert res.canal == canal

    assert len(guard.listar_auditoria()) == 4


@pytest.mark.asyncio
async def test_modo_live_ejecuta_transporte_y_bloquea_chat_no_autorizado():
    os.environ["OPENCLAW_OUTREACH_MODE"] = "live"
    os.environ["OPENCLAW_TELEGRAM_ALLOWED_CHAT_IDS"] = "990011"

    enviados: list[str] = []

    async def fake_email_transport(req):
        enviados.append(f"{req.remitente_corporativo}->{req.vendedor.email}")
        return {"message_id": "msg_corp_777"}

    guard = SellerOutreachGuard(
        identity=CorporateIdentityConfig(
            sender_email="deals@jeikeisolutions.com",
            company_name="JeiKeiSolutions LLC",
        ),
        transports={"email": fake_email_transport},
    )

    with pytest.raises(PermissionError):
        await guard.solicitar_contacto(
            canal="email",
            vendedor=_sample_seller(),
            propiedad=_sample_property(),
            chat_id="hacker_999",
        )

    pend = await guard.solicitar_contacto(
        canal="email",
        vendedor=_sample_seller(),
        propiedad=_sample_property(),
        chat_id="990011",
    )
    token = pend["confirm_command"].split()[1]
    res = await guard.confirmar_contacto(token=token, chat_id="990011")

    assert res.estado == "dispatched"
    assert res.contacted_external is True
    assert res.provider_message_id == "msg_corp_777"
    assert enviados == ["Juan Guzman | Acquisitions <deals@jeikeisolutions.com>->mvance@detroitrealtygroup.com"]
