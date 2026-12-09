"""Configuración del microservicio WhatsApp Gateway multi-servicio."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


def _default_services() -> list[dict]:
    raw = os.getenv("DEFAULT_SERVICES_JSON", "").strip()
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return parsed
        except ValueError:
            pass
    return [
        {
            "service_id": "accountari",
            "name": "Adquisiciones - Accountari",
            "description": "Compra de propiedades y financiamiento con vendedor",
            "api_token": os.getenv("ACCOUNTARI_API_TOKEN", "jk-svc-accountari-dev-token"),
            "webhook_url": os.getenv(
                "ACCOUNTARI_WEBHOOK_URL",
                "http://accontari-api-1:8000/panel/api/whatsapp/webhook",
            ),
            "webhook_secret": os.getenv("ACCOUNTARI_WEBHOOK_SECRET", ""),
            "menu_option": "1",
            "keywords": ["1", "accountari", "adquisiciones", "propiedad", "casa", "real estate"],
            "active": True,
        },
        {
            "service_id": "seo_geo_ai",
            "name": "SEO - GEO AI",
            "description": "Posicionamiento SEO, GEO e inteligencia artificial",
            "api_token": os.getenv("SEO_GEO_API_TOKEN", "jk-svc-seogeo-dev-token"),
            "webhook_url": os.getenv("SEO_GEO_WEBHOOK_URL", ""),
            "webhook_secret": os.getenv("SEO_GEO_WEBHOOK_SECRET", ""),
            "menu_option": "2",
            "keywords": ["2", "seo", "geo", "ai", "marketing"],
            "active": True,
        },
    ]


@dataclass
class Settings:
    """Parámetros de entorno del gateway."""

    APP_NAME: str = "JeiKei WhatsApp Gateway"
    GATEWAY_API_KEY: str = os.getenv("GATEWAY_API_KEY", "jk-wa-gw-dev-key")
    EVOLUTION_WEBHOOK_SECRET: str = os.getenv("EVOLUTION_WEBHOOK_SECRET", "")
    REDIS_URL: str = os.getenv("REDIS_URL", "redis://redis:6379/3")

    EVOLUTION_API_URL: str = os.getenv("EVOLUTION_API_URL", "http://accontari-evolution-1:8080")
    EVOLUTION_API_KEY: str = os.getenv("EVOLUTION_API_KEY", "")
    EVOLUTION_INSTANCE: str = os.getenv("EVOLUTION_INSTANCE", "jeikei_wa")

    SMTP_HOST: str = os.getenv("SMTP_HOST", "")
    SMTP_PORT: int = int(os.getenv("SMTP_PORT", "465"))
    SMTP_USER: str = os.getenv("SMTP_USER", "")
    SMTP_PASSWORD: str = os.getenv("SMTP_PASSWORD", "")
    SMTP_USE_SSL: bool = os.getenv("SMTP_USE_SSL", "true").lower() in {"1", "true", "yes"}
    SMTP_USE_TLS: bool = os.getenv("SMTP_USE_TLS", "false").lower() in {"1", "true", "yes"}
    SMTP_FROM_NAME: str = os.getenv("SMTP_FROM_NAME", "JeiKeiSolutions")

    MENU_HEADER: str = os.getenv(
        "MENU_HEADER",
        "¡Hola! Gracias por comunicarte con JeiKeiSolutions.\n¿Con qué área deseas hablar? Responde con el número:",
    )
    MENU_FOOTER: str = os.getenv(
        "MENU_FOOTER",
        "También puedes escribir *menu* en cualquier momento para cambiar de área.",
    )
    CHAT_TTL_SECONDS: int = int(os.getenv("CHAT_TTL_SECONDS", str(60 * 60 * 24 * 30)))
    DEFAULT_SERVICES: list[dict] = field(default_factory=_default_services)


settings = Settings()
