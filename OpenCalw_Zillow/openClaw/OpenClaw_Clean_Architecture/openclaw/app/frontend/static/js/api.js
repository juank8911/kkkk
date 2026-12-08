/**
 * Cliente HTTP/WebSocket encapsulado para el panel OpenClaw.
 */

const BASE_PREFIX = window.location.pathname.startsWith("/accountari") ? "/accountari" : "";

async function requestJson(url, options = {}) {
  const resp = await fetch(`${BASE_PREFIX}${url}`, options);
  const data = await resp.json().catch(() => ({ detail: "Respuesta no válida del servidor" }));
  return { ok: resp.ok, status: resp.status, data };
}

export const panelApi = {
  getMarkets: () => requestJson("/panel/api/mercados"),
  getMarketDataSources: () => requestJson("/panel/api/datos-mercado"),
  getRecentJobs: (limit = 50) => requestJson(`/panel/api/barridos?limit=${encodeURIComponent(limit)}`),
  getJobDetail: (jobId) => requestJson(`/panel/api/barridos/${encodeURIComponent(jobId)}`),
  getJobProperties: (jobId) => requestJson(`/panel/api/barridos/${encodeURIComponent(jobId)}/propiedades`),
  createJob: (
    query,
    plataformas = ["zillow", "realtor", "redfin", "trulia", "loopnet", "craigslist", "century21", "coldwell", "remax"]
  ) =>
    requestJson("/panel/api/barridos", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, plataformas }),
    }),
  getWhatsAppState: () => requestJson("/panel/api/whatsapp/estado"),
  getEvolutionQr: () => requestJson("/panel/api/whatsapp/evolution/qr"),
  getWhatsAppDraft: (etapa, ubicacion, precio_usd) =>
    requestJson("/panel/api/whatsapp/borrador", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ etapa, ubicacion, precio_usd }),
    }),
  sendWhatsAppMessage: ({ to, message, property_label, force_live }) =>
    requestJson("/panel/api/whatsapp/enviar", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ to, message, property_label, force_live }),
    }),
  createTelemetrySocket: () => {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return new WebSocket(`${proto}//${window.location.host}${BASE_PREFIX}/v1/openclaw/ws/scraping-feed`);
  },
};
