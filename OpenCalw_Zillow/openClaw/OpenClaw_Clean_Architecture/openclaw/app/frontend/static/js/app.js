import { byId } from "./dom.js";
import { createJobsController } from "./jobs.js";
import { createMarketsController } from "./markets.js";
import { createWhatsAppController } from "./whatsapp.js";

const jobs = createJobsController();
const markets = createMarketsController({ onTelemetry: jobs.appendTelemetry });
const whatsapp = createWhatsAppController();

function switchPanelView(viewName) {
  const headerEl = byId("main-header");
  const jobsEl = byId("view-jobs");
  const waEl = byId("view-whatsapp");
  const tabJobs = byId("tab-jobs");
  const tabWa = byId("tab-whatsapp");
  if (!headerEl || !jobsEl || !waEl || !tabJobs || !tabWa) return;

  if (viewName === "whatsapp") {
    headerEl.style.display = "none";
    jobsEl.style.display = "none";
    waEl.style.display = "flex";
    tabJobs.classList.remove("tab-active", "active");
    tabWa.classList.add("tab-active", "active");
    whatsapp.loadState();
  } else {
    headerEl.style.display = "flex";
    waEl.style.display = "none";
    jobsEl.style.display = "block";
    tabWa.classList.remove("tab-active", "active");
    tabJobs.classList.add("tab-active", "active");
  }
}

function init() {
  markets.bindEvents();
  jobs.bindEvents();
  whatsapp.bindEvents();

  byId("tab-jobs")?.addEventListener("click", () => switchPanelView("jobs"));
  byId("tab-whatsapp")?.addEventListener("click", () => switchPanelView("whatsapp"));

  markets.loadMarkets();
  jobs.loadRecentJobs();
  markets.loadMarketDataSources();

  setInterval(() => jobs.loadRecentJobs(), 15000);
  setInterval(() => markets.loadMarketDataSources(), 30000);
  setInterval(() => {
    const waEl = byId("view-whatsapp");
    if (waEl && waEl.style.display !== "none") {
      whatsapp.loadState();
    }
  }, 10000);
}

init();
