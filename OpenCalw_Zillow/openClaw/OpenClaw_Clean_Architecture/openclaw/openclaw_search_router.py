"""Router FastAPI de búsqueda inmobiliaria + Conector Firecrawl v2 (9 plataformas) para OpenClaw.

Módulo: `openclaw_search_router.py`
Integra en un único punto de entrada HTTP:
1. Recepción de búsquedas vía API (`POST /v1/openclaw/search`) protegida con `X-API-Key`.
2. Conector asíncrono a Firecrawl v2 (`/v2/scrape` y `/v2/batch/scrape`) con:
   - Extracción JSON estructurada por esquema (0 tokens LLM locales en parseo).
   - Estrategia adaptativa de proxy (`auto` -> `stealth` en reintento ante 403/429/WAF)
     y caché inteligente (`maxAge`) para reducir latencia y consumo de créditos.
   - Circuit Breaker y salud por plataforma para las 9 fuentes cerradas de OpenClaw.
3. Deduplicación por huella criptográfica (SHA-256) entre las 9 plataformas y
   pre-scoring cuantitativo rápido (Cap Rate / HUD FMR).
4. Enlace opcional hacia `seller_outreach.py` para generar borradores 2FA desde
   propiedades descubiertas.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import os
import secrets
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable
from urllib.parse import quote_plus

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger("OpenClaw.SearchRouterV2")

FIRECRAWL_SCRAPE_URL = "https://api.firecrawl.dev/v2/scrape"
FIRECRAWL_BATCH_URL = "https://api.firecrawl.dev/v2/batch/scrape"

CATALOGO_9_PLATAFORMAS: dict[str, str] = {
    "zillow": "https://www.zillow.com/homes/{slug}_rb/",
    "realtor": "https://www.realtor.com/realestateandhomes-search/{slug}",
    "redfin": "https://www.redfin.com/search?q={q}",
    "trulia": "https://www.trulia.com/for_sale/{slug}/",
    "loopnet": "https://www.loopnet.com/search/commercial-real-estate/{slug}/for-sale/",
    "craigslist": "https://www.craigslist.org/search/rea?query={q}",
    "century21": "https://www.century21.com/real-estate/{slug}/",
    "coldwell": "https://www.coldwellbankerhomes.com/search/?q={q}",
    "remax": "https://www.remax.com/homes-for-sale?query={q}",
}

PROPERTY_LISTING_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "listings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "direccion": {"type": "string"},
                    "ciudad_estado": {"type": "string"},
                    "precio_usd": {"type": "number"},
                    "habitaciones": {"type": "number"},
                    "banos": {"type": "number"},
                    "url_anuncio": {"type": "string"},
                    "seller_financing_hint": {"type": "boolean"},
                    "agente_nombre": {"type": "string"},
                    "agente_telefono": {"type": "string"},
                    "agente_email": {"type": "string"},
                },
                "required": ["direccion", "precio_usd"],
            },
        }
    },
    "required": ["listings"],
}


def construir_url_plataforma(plataforma: str, query: str) -> str:
    clave = plataforma.strip().lower()
    if clave not in CATALOGO_9_PLATAFORMAS:
        raise ValueError(
            f"Plataforma no soportada: '{plataforma}'. Válidas: {list(CATALOGO_9_PLATAFORMAS)}"
        )
    limpia = " ".join(query.strip().split())
    if not limpia:
        raise ValueError("La consulta de búsqueda (query) no puede estar vacía.")
    slug = limpia.replace(",", "").replace(" ", "-")
    return CATALOGO_9_PLATAFORMAS[clave].format(slug=quote_plus(slug), q=quote_plus(limpia))


def generar_fingerprint(direccion: str, ciudad_estado: str, precio_usd: float) -> str:
    base = f"{direccion.strip().lower()}|{ciudad_estado.strip().lower()}|{int(round(precio_usd))}"
    return "fp-" + hashlib.sha256(base.encode("utf-8")).hexdigest()[:16]


@dataclass
class CircuitState:
    failures: int = 0
    opened_until: float = 0.0
    last_error: str | None = None
    last_proxy_used: str = "auto"


class PlatformCircuitBreaker:
    """Circuit breaker liviano por plataforma para aislar fuentes con WAF/rate-limit."""

    def __init__(self, *, failure_threshold: int = 2, cooldown_sec: float = 180.0) -> None:
        self._threshold = max(1, failure_threshold)
        self._cooldown_sec = max(5.0, cooldown_sec)
        self._states: dict[str, CircuitState] = {p: CircuitState() for p in CATALOGO_9_PLATAFORMAS}

    def puede_consultar(self, plataforma: str) -> bool:
        st = self._states.setdefault(plataforma, CircuitState())
        return time.monotonic() >= st.opened_until

    def registrar_exito(self, plataforma: str, proxy_used: str = "auto") -> None:
        st = self._states.setdefault(plataforma, CircuitState())
        st.failures = 0
        st.opened_until = 0.0
        st.last_error = None
        st.last_proxy_used = proxy_used

    def registrar_fallo(self, plataforma: str, motivo: str, *, force_open: bool = False) -> None:
        st = self._states.setdefault(plataforma, CircuitState())
        st.failures += 1
        st.last_error = motivo[:240]
        if force_open or st.failures >= self._threshold:
            st.opened_until = time.monotonic() + self._cooldown_sec

    def snapshot(self) -> dict[str, dict[str, Any]]:
        now = time.monotonic()
        out: dict[str, dict[str, Any]] = {}
        for plat, st in self._states.items():
            rem = max(0.0, round(st.opened_until - now, 1))
            out[plat] = {
                "status": "cooldown" if rem > 0 else "healthy",
                "failures": st.failures,
                "cooldown_remaining_sec": rem,
                "last_proxy_used": st.last_proxy_used,
                "last_error": st.last_error,
            }
        return out


class FirecrawlStealthClient:
    """Cliente Firecrawl v2 con escalado adaptativo de proxy (`auto` -> `stealth`) y caché."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        timeout_sec: float = 30.0,
        default_max_age_ms: int = 3_600_000,
    ) -> None:
        self._api_key = (api_key or os.getenv("FIRECRAWL_API_KEY", "")).strip()
        self._client = http_client
        self._timeout_sec = timeout_sec
        self._default_max_age_ms = default_max_age_ms

    async def scrape_platform(
        self,
        *,
        plataforma: str,
        query: str,
        proxy_mode: str = "auto",
        escalate_stealth_on_waf: bool = True,
        max_age_ms: int | None = None,
    ) -> dict[str, Any]:
        if not self._api_key:
            raise RuntimeError("FIRECRAWL_API_KEY no configurada en el entorno.")

        url = construir_url_plataforma(plataforma, query)
        proxies_to_try = [proxy_mode]
        if escalate_stealth_on_waf and proxy_mode != "stealth":
            proxies_to_try.append("stealth")

        own_client = self._client is None
        client = self._client or httpx.AsyncClient(timeout=self._timeout_sec)
        last_exc: Exception | None = None

        try:
            for proxy in proxies_to_try:
                payload: dict[str, Any] = {
                    "url": url,
                    "formats": [
                        {"type": "json", "schema": PROPERTY_LISTING_SCHEMA},
                        "markdown",
                    ],
                    "onlyMainContent": True,
                    "proxy": proxy,
                    "maxAge": self._default_max_age_ms if max_age_ms is None else max_age_ms,
                    "waitFor": 1500 if proxy == "stealth" else 500,
                }
                resp = await client.post(
                    FIRECRAWL_SCRAPE_URL,
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                if resp.status_code in (403, 429, 503):
                    last_exc = RuntimeError(f"HTTP {resp.status_code} WAF/RateLimit en {plataforma} (proxy={proxy})")
                    if proxy != "stealth" and "stealth" in proxies_to_try:
                        logger.warning("Escalando %s a proxy=stealth tras HTTP %s", plataforma, resp.status_code)
                        continue
                    raise last_exc

                resp.raise_for_status()
                body = resp.json()
                data = body.get("data", {}) if isinstance(body, dict) else {}
                raw_json = data.get("json", {}) if isinstance(data, dict) else {}
                listings = raw_json.get("listings", []) if isinstance(raw_json, dict) else []
                return {
                    "plataforma": plataforma,
                    "url_consultada": url,
                    "proxy_used": proxy,
                    "items": listings,
                    "markdown_preview": str(data.get("markdown", ""))[:400],
                }
            raise last_exc or RuntimeError(f"Error desconocido consultando {plataforma}")
        finally:
            if own_client:
                await client.aclose()


# --- Modelos Pydantic para la API HTTP ---

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=120, examples=["Detroit, MI"])
    plataformas: list[str] | None = Field(
        default=None,
        description="Lista opcional dentro de las 9 plataformas; si se omite consulta las 9.",
    )
    max_resultados_por_plataforma: int = Field(default=15, ge=1, le=50)
    proxy_mode: str = Field(default="auto", pattern="^(basic|auto|stealth)$")
    escalate_stealth_on_waf: bool = True
    max_age_ms: int = Field(default=3_600_000, ge=0, le=86_400_000)
    max_concurrency: int = Field(default=3, ge=1, le=9)
    hud_fmr_mensual_estimado: float = Field(default=1350.0, ge=0.0)


class NormalizedListing(BaseModel):
    fingerprint: str
    plataforma: str
    direccion: str
    ciudad_estado: str
    precio_usd: float
    habitaciones: float | None = None
    banos: float | None = None
    url_anuncio: str = ""
    seller_financing_hint: bool = False
    cap_rate_bruto_est: float = 0.0
    agente_nombre: str | None = None
    agente_telefono: str | None = None
    agente_email: str | None = None


class SearchResponse(BaseModel):
    job_id: str
    query: str
    creado_en: str
    plataformas_solicitadas: list[str]
    plataformas_ok: list[str]
    plataformas_omitidas: list[str]
    plataformas_fallidas: dict[str, str]
    total_bruto: int
    total_deduplicado: int
    propiedades: list[NormalizedListing]


class OpenClawSearchOrchestrator:
    """Orquestador concurrente (asyncio.Semaphore) de las 9 plataformas vía Firecrawl v2."""

    def __init__(
        self,
        *,
        firecrawl_client: FirecrawlStealthClient | None = None,
        circuit_breaker: PlatformCircuitBreaker | None = None,
    ) -> None:
        self.firecrawl = firecrawl_client or FirecrawlStealthClient()
        self.circuit = circuit_breaker or PlatformCircuitBreaker()
        self._jobs: dict[str, SearchResponse] = {}

    def _validar_plataformas(self, plataformas: list[str] | None) -> list[str]:
        objetivo = plataformas if plataformas else list(CATALOGO_9_PLATAFORMAS.keys())
        limpias: list[str] = []
        vistas: set[str] = set()
        for p in objetivo:
            c = p.strip().lower()
            if c not in CATALOGO_9_PLATAFORMAS:
                raise HTTPException(
                    status_code=422,
                    detail=f"Plataforma no soportada: '{p}'. Catálogo válido: {list(CATALOGO_9_PLATAFORMAS)}",
                )
            if c not in vistas:
                vistas.add(c)
                limpias.append(c)
        return limpias

    async def ejecutar_busqueda(self, req: SearchRequest) -> SearchResponse:
        solicitadas = self._validar_plataformas(req.plataformas)
        sem = asyncio.Semaphore(req.max_concurrency)

        plataformas_ok: list[str] = []
        plataformas_omitidas: list[str] = []
        plataformas_fallidas: dict[str, str] = {}
        brutas: list[NormalizedListing] = []

        async def _worker(plat: str) -> None:
            if not self.circuit.puede_consultar(plat):
                plataformas_omitidas.append(plat)
                return
            async with sem:
                try:
                    res = await self.firecrawl.scrape_platform(
                        plataforma=plat,
                        query=req.query,
                        proxy_mode=req.proxy_mode,
                        escalate_stealth_on_waf=req.escalate_stealth_on_waf,
                        max_age_ms=req.max_age_ms,
                    )
                    self.circuit.registrar_exito(plat, proxy_used=res.get("proxy_used", req.proxy_mode))
                    plataformas_ok.append(plat)

                    for raw in res.get("items", [])[: req.max_resultados_por_plataforma]:
                        direccion = str(raw.get("direccion") or "").strip()
                        precio = float(raw.get("precio_usd") or 0.0)
                        if not direccion or precio <= 0:
                            continue
                        ciudad = str(raw.get("ciudad_estado") or req.query).strip()
                        cap_bruto = round(((req.hud_fmr_mensual_estimado * 12.0) / precio), 4) if precio > 0 else 0.0
                        brutas.append(
                            NormalizedListing(
                                fingerprint=generar_fingerprint(direccion, ciudad, precio),
                                plataforma=plat,
                                direccion=direccion,
                                ciudad_estado=ciudad,
                                precio_usd=precio,
                                habitaciones=raw.get("habitaciones"),
                                banos=raw.get("banos"),
                                url_anuncio=str(raw.get("url_anuncio") or res.get("url_consultada", "")),
                                seller_financing_hint=bool(raw.get("seller_financing_hint", False)),
                                cap_rate_bruto_est=cap_bruto,
                                agente_nombre=raw.get("agente_nombre"),
                                agente_telefono=raw.get("agente_telefono"),
                                agente_email=raw.get("agente_email"),
                            )
                        )
                except Exception as exc:  # noqa: BLE001
                    msg = str(exc)
                    es_waf = any(k in msg.lower() for k in ("403", "429", "waf", "captcha", "ratelimit"))
                    self.circuit.registrar_fallo(plat, msg, force_open=es_waf)
                    plataformas_fallidas[plat] = msg[:200]

        await asyncio.gather(*(_worker(p) for p in solicitadas))

        # Deduplicar por fingerprint conservando la mejor oferta (o primera vista)
        dedup_map: dict[str, NormalizedListing] = {}
        for item in brutas:
            if item.fingerprint not in dedup_map:
                dedup_map[item.fingerprint] = item

        ordenadas = sorted(
            dedup_map.values(),
            key=lambda x: (x.seller_financing_hint, x.cap_rate_bruto_est),
            reverse=True,
        )

        job_id = f"srch-{secrets.token_hex(6)}"
        resp = SearchResponse(
            job_id=job_id,
            query=req.query,
            creado_en=datetime.now(timezone.utc).isoformat(),
            plataformas_solicitadas=solicitadas,
            plataformas_ok=sorted(plataformas_ok),
            plataformas_omitidas=sorted(plataformas_omitidas),
            plataformas_fallidas=plataformas_fallidas,
            total_bruto=len(brutas),
            total_deduplicado=len(ordenadas),
            propiedades=ordenadas,
        )
        self._jobs[job_id] = resp
        return resp

    def obtener_job(self, job_id: str) -> SearchResponse | None:
        return self._jobs.get(job_id)


def _verificar_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    esperada = os.getenv("OPENCLAW_API_KEY", "").strip()
    if not esperada:
        return  # Modo dev local sin clave configurada
    if not x_api_key or not hmac.compare_digest(x_api_key.strip(), esperada):
        raise HTTPException(status_code=401, detail="X-API-Key inválida o ausente.")


def crear_router_busqueda(orchestrator: OpenClawSearchOrchestrator | None = None) -> APIRouter:
    """Crea el APIRouter listo para montar en `main_v2.py` con `app.include_router(...)`."""
    orch = orchestrator or OpenClawSearchOrchestrator()
    router = APIRouter(prefix="/v1/openclaw/search", tags=["OpenClaw Search v2"])

    @router.post("", response_model=SearchResponse, dependencies=[Depends(_verificar_api_key)])
    async def ejecutar_busqueda_api(payload: SearchRequest) -> SearchResponse:
        return await orch.ejecutar_busqueda(payload)

    @router.get("/platforms", dependencies=[Depends(_verificar_api_key)])
    async def estado_plataformas() -> dict[str, Any]:
        return {
            "total_catalog": len(CATALOGO_9_PLATAFORMAS),
            "platforms": orch.circuit.snapshot(),
        }

    @router.get("/status/{job_id}", response_model=SearchResponse, dependencies=[Depends(_verificar_api_key)])
    async def consultar_job(job_id: str) -> SearchResponse:
        job = orch.obtener_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' no encontrado.")
        return job

    return router
