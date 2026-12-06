import logging
from typing import Any

import httpx

logger = logging.getLogger("OpenClaw.FirecrawlBatch")

FIRECRAWL_BATCH_URL = "https://api.firecrawl.dev/v2/batch/scrape"


class FirecrawlBatchAdapter:
    """Despacha las 9 plataformas en un único lote asíncrono con webhook y caché."""

    def __init__(
        self,
        api_key: str,
        webhook_url: str,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._webhook_url = webhook_url
        self._client = client

    async def iniciar_lote_plataformas(
        self,
        *,
        job_id: str,
        urls: list[str],
        max_concurrency: int = 5,
        max_age_ms: int = 21_600_000,
    ) -> dict[str, Any]:
        payload = {
            "urls": urls,
            "maxConcurrency": max_concurrency,
            "ignoreInvalidURLs": True,
            "formats": ["markdown"],
            "onlyMainContent": True,
            "proxy": "auto",
            "maxAge": max_age_ms,
            "checkPromptInjection": True,
            "webhook": {
                "url": f"{self._webhook_url}?job_id={job_id}",
                "events": ["page", "completed", "failed"],
            },
        }

        own_client = self._client is None
        client = self._client or httpx.AsyncClient(timeout=20.0)
        try:
            resp = await client.post(
                FIRECRAWL_BATCH_URL,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            logger.info("Lote Firecrawl v2 iniciado para job %s (%d URLs)", job_id, len(urls))
            return data
        finally:
            if own_client:
                await client.aclose()
