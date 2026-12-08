"""Pruebas unitarias del transporte SMTP en `seller_outreach.py`."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services.outreach import (  # noqa: E402
    CorporateIdentityConfig,
    PropertyOutreachBrief,
    SellerContact,
    SellerOutreachComposer,
    SellerOutreachGuard,
)


class TestSellerOutreachSmtp(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.vendedor = SellerContact(
            nombre="Jane Agent",
            email="agent@example.com",
            rol="listing_agent",
        )
        self.propiedad = PropertyOutreachBrief(
            propiedad_id="prop-001",
            direccion="2055 Burnham Ave",
            ciudad_estado="Memphis, TN 38127",
            precio_listado_usd=54000.0,
            oferta_objetivo_usd=48000.0,
            renta_hud_fmr_mensual=1150.0,
        )

    async def test_live_email_requires_smtp_host_and_password(self) -> None:
        env = {
            "OPENCLAW_OUTREACH_MODE": "live",
            "OPENCLAW_TELEGRAM_ALLOWED_CHAT_IDS": "12345",
            "SMTP_HOST": "",
            "SMTP_PASSWORD": "",
        }
        with patch.dict(os.environ, env, clear=False):
            guard = SellerOutreachGuard()
            req = await guard.solicitar_contacto(
                canal="email",
                vendedor=self.vendedor,
                propiedad=self.propiedad,
                chat_id="12345",
            )
            token = req["confirm_command"].split()[-1]
            with self.assertRaises(RuntimeError) as ctx:
                await guard.confirmar_contacto(token=token, chat_id="12345")
            self.assertIn("SMTP_HOST", str(ctx.exception))

    async def test_live_email_dispatches_via_smtp_ssl(self) -> None:
        env = {
            "OPENCLAW_OUTREACH_MODE": "live",
            "OPENCLAW_TELEGRAM_ALLOWED_CHAT_IDS": "12345",
            "OPENCLAW_CORP_EMAIL": "acquisitions@jeikeisolutions.com",
            "SMTP_HOST": "smtp.example.com",
            "SMTP_PORT": "465",
            "SMTP_USER": "acquisitions@jeikeisolutions.com",
            "SMTP_PASSWORD": "super-secret-password",
            "SMTP_USE_SSL": "true",
        }
        smtp_instance = MagicMock()
        smtp_cm = MagicMock()
        smtp_cm.__enter__.return_value = smtp_instance
        smtp_cm.__exit__.return_value = False

        with (
            patch.dict(os.environ, env, clear=False),
            patch("seller_outreach.smtplib.SMTP_SSL", return_value=smtp_cm) as mock_ssl,
        ):
            guard = SellerOutreachGuard()
            req = await guard.solicitar_contacto(
                canal="email",
                vendedor=self.vendedor,
                propiedad=self.propiedad,
                chat_id="12345",
            )
            token = req["confirm_command"].split()[-1]
            result = await guard.confirmar_contacto(token=token, chat_id="12345")

        self.assertEqual(result.estado, "dispatched")
        self.assertTrue(result.contacted_external)
        self.assertEqual(result.destino, "agent@example.com")
        self.assertIn("acquisitions@jeikeisolutions.com", result.remitente)
        self.assertTrue(result.provider_message_id)

        mock_ssl.assert_called_once()
        smtp_instance.login.assert_called_once_with(
            "acquisitions@jeikeisolutions.com",
            "super-secret-password",
        )
        smtp_instance.send_message.assert_called_once()
        sent_msg = smtp_instance.send_message.call_args[0][0]
        self.assertEqual(sent_msg["To"], "agent@example.com")
        self.assertEqual(sent_msg["Reply-To"], "acquisitions@jeikeisolutions.com")
        self.assertIn("acquisitions@jeikeisolutions.com", sent_msg["From"])

    def test_email_sequence_4_stages_relationship_before_offer(self) -> None:
        composer = SellerOutreachComposer(CorporateIdentityConfig())
        s1_subj, s1_body = composer.construir_borrador(
            canal="email", vendedor=self.vendedor, propiedad=self.propiedad, etapa=1
        )
        self.assertIn("still available", s1_body)
        self.assertNotIn("48,000", s1_body)
        self.assertIn("Question regarding", s1_subj)

        _, s2_body = composer.construir_borrador(
            canal="email", vendedor=self.vendedor, propiedad=self.propiedad, etapa=2
        )
        self.assertIn("tenant-occupied", s2_body)
        self.assertIn("vacant", s2_body)
        self.assertIn("physical condition", s2_body)

        _, s3_body = composer.construir_borrador(
            canal="email", vendedor=self.vendedor, propiedad=self.propiedad, etapa=3
        )
        self.assertIn("habitable and rent-ready", s3_body)
        self.assertIn("Section 8", s3_body)
        self.assertIn("Seller Financing", s3_body)
        self.assertIn("maximum repayment term", s3_body)

        prop_100k = PropertyOutreachBrief(
            propiedad_id="prop-100k",
            direccion="2055 Burnham Ave",
            ciudad_estado="Memphis, TN 38127",
            precio_listado_usd=100000.0,
            oferta_objetivo_usd=100000.0,
            renta_hud_fmr_mensual=1200.0,
        )
        s4_subj, s4_body = composer.construir_borrador(
            canal="email",
            vendedor=self.vendedor,
            propiedad=prop_100k,
            etapa=4,
            down_payment_estandar_usd=15000.0,
            down_payment_propuesto_usd=5000.0,
        )
        self.assertIn("Acquisition Offer", s4_subj)
        self.assertIn("$100,000 USD", s4_body)
        self.assertIn("$15,000 USD", s4_body)
        self.assertIn("$5,000 USD", s4_body)
        self.assertIn("$95,000 USD", s4_body)
        self.assertIn("$10,000 USD", s4_body)
        self.assertIn("$110,000 USD", s4_body)
        self.assertIn("completely your decision", s4_body)
        self.assertIn("15 to 20-year term", s4_body)
        self.assertIn("early payoff", s4_body)
        self.assertIn("plus the normal interest", s4_body)

    async def test_adaptar_mensaje_con_ia_usa_contexto_y_tiene_fallback(self) -> None:
        composer = SellerOutreachComposer(CorporateIdentityConfig())
        historial = [
            {"role": "seller", "content": "The roof is new and I live in the house right now."}
        ]

        # Sin configuración de Ollama -> fallback seguro a la guía
        with patch.dict(os.environ, {"OLLAMA_BASE_URL": "", "OLLAMA_API_KEY": ""}, clear=False):
            subj_fb, body_fb = await composer.adaptar_mensaje_con_ia(
                canal="email",
                vendedor=self.vendedor,
                propiedad=self.propiedad,
                historial_conversacion=historial,
                etapa_sugerida=3,
            )
        self.assertIn("Section 8", body_fb)
        self.assertTrue(subj_fb)

        # Con respuesta de IA -> devuelve mensaje adaptado al contexto
        fake_resp = MagicMock()
        fake_resp.read.return_value = (
            b'{"message": {"content": "{\\"subject\\": \\"Re: 2055 Burnham Ave\\", '
            b'\\"body\\": \\"Hi Jane, glad to hear the roof is new. Would you consider Seller Financing?\\"}"}}'
        )
        fake_cm = MagicMock()
        fake_cm.__enter__.return_value = fake_resp
        fake_cm.__exit__.return_value = False

        with (
            patch.dict(
                os.environ,
                {"OLLAMA_BASE_URL": "https://ollama.example.com", "OLLAMA_API_KEY": "test-key"},
                clear=False,
            ),
            patch("seller_outreach.urllib.request.urlopen", return_value=fake_cm),
        ):
            subj_ai, body_ai = await composer.adaptar_mensaje_con_ia(
                canal="email",
                vendedor=self.vendedor,
                propiedad=self.propiedad,
                historial_conversacion=historial,
                etapa_sugerida=3,
            )
        self.assertEqual(subj_ai, "Re: 2055 Burnham Ave")
        self.assertIn("roof is new", body_ai)

    def test_cuota_inicial_15_porciento_con_tope_20000_usd(self) -> None:
        composer = SellerOutreachComposer(CorporateIdentityConfig())
        prop_200k = PropertyOutreachBrief(
            propiedad_id="prop-200k",
            direccion="100 Main St",
            ciudad_estado="Memphis, TN 38104",
            precio_listado_usd=200000.0,
            oferta_objetivo_usd=200000.0,
            renta_hud_fmr_mensual=1800.0,
        )
        # 15% de $200,000 = $30,000 -> tope máximo $20,000 USD
        _, body = composer.construir_borrador(
            canal="email",
            vendedor=self.vendedor,
            propiedad=prop_200k,
            etapa=4,
            down_payment_propuesto_usd=5000.0,
        )
        self.assertIn("Standard Down Payment: $20,000 USD", body)
        self.assertIn("Lowered at Closing to: $5,000 USD", body)
        self.assertIn("Post-Payoff Bonus: $15,000 USD", body)

    async def test_live_whatsapp_dispatches_via_meta_cloud_api(self) -> None:
        vendedor_wa = SellerContact(
            nombre="Laura Agent",
            telefono_e164="+18105550123",
            rol="listing_agent",
        )
        env = {
            "OPENCLAW_OUTREACH_MODE": "live",
            "OPENCLAW_TELEGRAM_ALLOWED_CHAT_IDS": "12345",
            "WHATSAPP_PHONE_NUMBER_ID": "1476603612207341",
            "WHATSAPP_ACCESS_TOKEN": "test-wa-token",
        }
        fake_resp = MagicMock()
        fake_resp.read.return_value = b'{"messages": [{"id": "wamid.HBgLMQ=="}]}'
        fake_cm = MagicMock()
        fake_cm.__enter__.return_value = fake_resp
        fake_cm.__exit__.return_value = False

        with (
            patch.dict(os.environ, env, clear=False),
            patch("seller_outreach.urllib.request.urlopen", return_value=fake_cm) as mock_open,
        ):
            guard = SellerOutreachGuard()
            req = await guard.solicitar_contacto(
                canal="whatsapp",
                vendedor=vendedor_wa,
                propiedad=self.propiedad,
                chat_id="12345",
            )
            token = req["confirm_command"].split()[-1]
            res = await guard.confirmar_contacto(token=token, chat_id="12345")

        self.assertEqual(res.estado, "dispatched")
        self.assertTrue(res.contacted_external)
        self.assertEqual(res.provider_message_id, "wamid.HBgLMQ==")
        mock_open.assert_called_once()
