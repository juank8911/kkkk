/**
 * Utilidades seguras de DOM y formateo para OpenClaw Panel.
 * Regla estricta: NO usar innerHTML con datos dinámicos; usar createElement + textContent.
 */

export function byId(id) {
  return document.getElementById(id);
}

export function el(tag, { className = "", text = "", attrs = {} } = {}, children = []) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null && text !== "") {
    node.textContent = String(text);
  }
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) {
      node.setAttribute(k, String(v));
    }
  }
  for (const child of children) {
    if (child !== null && child !== undefined) {
      node.appendChild(child);
    }
  }
  return node;
}

export function formatUsdK(minUsd, maxUsd) {
  const kMin = Math.round(Number(minUsd || 0) / 1000);
  const kMax = Math.round(Number(maxUsd || 0) / 1000);
  return `$${kMin}k–$${kMax}k`;
}

export function formatRent(minUsd, maxUsd) {
  return `$${Number(minUsd || 0).toLocaleString()}–$${Number(maxUsd || 0).toLocaleString()}/mes`;
}

export function formatUsd(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return `$${Math.round(Number(val)).toLocaleString()}`;
}

export function scoreBadgeClass(pct) {
  if (pct >= 85) return "score-high";
  if (pct >= 72) return "score-mid";
  return "score-low";
}

export function createHouseListIcon() {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("width", "15");
  svg.setAttribute("height", "15");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "2");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");

  const roof = document.createElementNS(ns, "path");
  roof.setAttribute("d", "M3 10.5 12 3l9 7.5");
  const house = document.createElementNS(ns, "path");
  house.setAttribute("d", "M5 9.5V20h14V9.5");
  const door = document.createElementNS(ns, "path");
  door.setAttribute("d", "M10 20v-5h4v5");

  svg.append(roof, house, door);
  return svg;
}
