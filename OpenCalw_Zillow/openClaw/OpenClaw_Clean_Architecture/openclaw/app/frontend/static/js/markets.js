import { panelApi } from "./api.js";
import { byId, el, formatRent, formatUsdK, scoreBadgeClass } from "./dom.js";

export function createMarketsController({ onTelemetry }) {
  let marketsCache = [];
  let selectedMarketQuery = "";

  function updateSelectedMarketSummary(market) {
    const summaryEl = byId("selected-market-summary");
    if (!summaryEl) return;
    if (!market) {
      summaryEl.textContent = "Consulta manual activa · puedes escribir cualquier ciudad o código postal.";
      return;
    }
    summaryEl.textContent =
      `#${market.ranking} ${market.query} (${Number(market.atractivo_pct || 0).toFixed(1)}%) · ` +
      `Compra ${formatUsdK(market.precio_min_usd, market.precio_max_usd)} · ` +
      `Renta ${formatRent(market.renta_min_usd, market.renta_max_usd)} · ` +
      `Yield bruto ${Number(market.yield_bruto_anual_pct || 0).toFixed(1)}% · ${market.categoria}`;
  }

  function renderMarketsTable() {
    const tbody = byId("markets-tbody");
    const filterEl = byId("market-category-filter");
    if (!tbody || !filterEl) return;
    const filterCat = filterEl.value || "all";
    tbody.replaceChildren();

    const filtered = filterCat === "all"
      ? marketsCache
      : marketsCache.filter((m) => m.categoria === filterCat);

    for (const market of filtered) {
      const tr = el("tr", {
        className:
          "cursor-pointer transition-colors hover:bg-slate-800/70 " +
          (market.query === selectedMarketQuery ? "market-row-selected" : ""),
      });
      tr.addEventListener("click", () => selectMarketByQuery(market.query));

      const tdRank = el("td", { className: "font-mono text-xs text-slate-400", text: String(market.ranking) });

      const pct = Number(market.atractivo_pct || 0);
      const tdPct = el("td");
      tdPct.appendChild(
        el("span", {
          className: `badge badge-sm font-bold ${scoreBadgeClass(pct)}`,
          text: `${pct.toFixed(1)}%`,
        })
      );

      const tdMarket = el("td", { className: "font-medium text-slate-100", text: market.query });
      const tdCat = el("td", { className: "text-xs text-slate-300", text: market.categoria });
      const tdPrice = el("td", {
        className: "text-xs text-slate-200 whitespace-nowrap",
        text: formatUsdK(market.precio_min_usd, market.precio_max_usd),
      });
      const tdRent = el("td", {
        className: "text-xs text-slate-200 whitespace-nowrap",
        text: formatRent(market.renta_min_usd, market.renta_max_usd),
      });
      const tdYield = el("td", {
        className: "text-xs font-semibold text-emerald-400",
        text: `${Number(market.yield_bruto_anual_pct || 0).toFixed(1)}%`,
      });
      const tdNotes = el("td", { className: "text-xs text-slate-400 max-w-xs", text: market.notas });

      const tdAction = el("td");
      const btn = el("button", {
        className: "btn btn-xs btn-outline btn-info",
        text: "Seleccionar",
        attrs: { type: "button" },
      });
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        selectMarketByQuery(market.query);
      });
      tdAction.appendChild(btn);

      tr.append(tdRank, tdPct, tdMarket, tdCat, tdPrice, tdRent, tdYield, tdNotes, tdAction);
      tbody.appendChild(tr);
    }
  }

  function selectMarketByQuery(query, { syncSelect = true } = {}) {
    const market = marketsCache.find((m) => m.query === query) || null;
    selectedMarketQuery = market ? market.query : "";
    const queryInput = byId("query-input");
    if (market && queryInput) {
      queryInput.value = market.query;
    }
    const selector = byId("market-selector");
    if (syncSelect && selector) {
      selector.value = market ? market.query : "__custom__";
    }
    updateSelectedMarketSummary(market);
    renderMarketsTable();
  }

  function renderMarketSelector() {
    const selector = byId("market-selector");
    if (!selector) return;
    selector.replaceChildren();

    for (const market of marketsCache) {
      selector.appendChild(
        el("option", {
          text: `#${market.ranking} (${Number(market.atractivo_pct || 0).toFixed(1)}%) ${market.query} — ${market.categoria}`,
          attrs: { value: market.query },
        })
      );
    }
    selector.appendChild(
      el("option", { text: "Otro mercado manual...", attrs: { value: "__custom__" } })
    );

    if (marketsCache.length > 0) {
      selectMarketByQuery(marketsCache[0].query);
    }
  }

  function populateCategoryFilter() {
    const filterEl = byId("market-category-filter");
    if (!filterEl) return;
    const counts = new Map();
    for (const m of marketsCache) {
      counts.set(m.categoria, (counts.get(m.categoria) || 0) + 1);
    }
    filterEl.replaceChildren();
    filterEl.appendChild(
      el("option", { text: `Todas las categorías (${marketsCache.length})`, attrs: { value: "all" } })
    );
    for (const [cat, total] of counts.entries()) {
      filterEl.appendChild(
        el("option", { text: `${cat} (${total})`, attrs: { value: cat } })
      );
    }
  }

  async function loadMarkets() {
    try {
      const { ok, status, data } = await panelApi.getMarkets();
      if (!ok || !Array.isArray(data)) {
        onTelemetry(`Error cargando mercados: HTTP ${status}`);
        return;
      }
      marketsCache = data;
      populateCategoryFilter();
      renderMarketSelector();
      renderMarketsTable();
    } catch (err) {
      onTelemetry(`Error cargando mercados: ${err}`);
    }
  }

  async function loadMarketDataSources() {
    const statusEl = byId("market-data-status");
    try {
      const { ok, status, data } = await panelApi.getMarketDataSources();
      if (statusEl) statusEl.textContent = JSON.stringify(data, null, 2);
      if (!ok) onTelemetry(`Error consultando fuentes directas: HTTP ${status}`);
    } catch (err) {
      if (statusEl) statusEl.textContent = `Error: ${err}`;
      onTelemetry(`Error cargando fuentes directas: ${err}`);
    }
  }

  function bindEvents() {
    byId("market-selector")?.addEventListener("change", (ev) => {
      const val = ev.target.value;
      if (val === "__custom__") {
        selectedMarketQuery = "";
        updateSelectedMarketSummary(null);
        renderMarketsTable();
        byId("query-input")?.focus();
      } else if (val) {
        selectMarketByQuery(val, { syncSelect: false });
      }
    });
    byId("market-category-filter")?.addEventListener("change", renderMarketsTable);
  }

  return {
    bindEvents,
    loadMarkets,
    loadMarketDataSources,
  };
}
