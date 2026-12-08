import { panelApi } from "./api.js";
import { byId, createHouseListIcon, el, formatUsd } from "./dom.js";

const MAX_TELEMETRY_EVENTS = 60;

export function createJobsController() {
  const jobsMap = new Map();
  let wsConnection = null;
  let currentSweepProperties = null;
  let activePropertiesFilter = "all";

  function appendTelemetry(line) {
    const list = byId("telemetry-log");
    if (!list) return;
    list.prepend(el("li", { className: "py-0.5 text-slate-300", text: `[${new Date().toISOString()}] ${line}` }));
    while (list.children.length > MAX_TELEMETRY_EVENTS) {
      list.removeChild(list.lastChild);
    }
  }

  function renderSweepPropertiesTabs() {
    const tabsEl = byId("job-properties-tabs");
    if (!tabsEl) return;
    tabsEl.replaceChildren();
    if (!currentSweepProperties) return;
    const r = currentSweepProperties.resumen;
    const defs = [
      { key: "all", label: `Todas (${r.total})` },
      { key: "enviada_aprobacion", label: `Enviadas a aprobación (${r.enviadas_aprobacion})` },
      { key: "rechazada_directamente", label: `Rechazadas directamente (${r.rechazadas_directamente})` },
      { key: "pendiente_analisis", label: `Pendientes (${r.pendientes_analisis})` },
      { key: "error_analisis", label: `Con error (${r.errores_analisis})` },
    ];
    for (const def of defs) {
      const active = def.key === activePropertiesFilter;
      const btn = el("button", {
        className: active
          ? "kpi-tab active btn btn-xs btn-info text-slate-950 font-semibold"
          : "kpi-tab btn btn-xs btn-ghost border border-slate-700 text-slate-300",
        text: def.label,
        attrs: { type: "button" },
      });
      btn.addEventListener("click", () => {
        activePropertiesFilter = def.key;
        renderSweepPropertiesTabs();
        renderSweepPropertiesTable();
      });
      tabsEl.appendChild(btn);
    }
  }

  function renderSweepPropertiesTable() {
    const tbody = byId("job-properties-tbody");
    const statusEl = byId("job-properties-status");
    if (!tbody || !statusEl) return;
    tbody.replaceChildren();
    if (!currentSweepProperties) return;

    const todas = currentSweepProperties.propiedades || [];
    const filtradas = activePropertiesFilter === "all"
      ? todas
      : todas.filter((p) => p.estado_analisis === activePropertiesFilter);

    if (todas.length === 0) {
      statusEl.textContent = "Este barrido aún no tiene propiedades persistidas en PostgreSQL.";
      return;
    }

    statusEl.textContent =
      `Mostrando ${filtradas.length} de ${todas.length} propiedades · ` +
      `Analizadas: ${currentSweepProperties.resumen.analizadas} · ` +
      `Enviadas a aprobación: ${currentSweepProperties.resumen.enviadas_aprobacion} · ` +
      `Rechazadas directamente: ${currentSweepProperties.resumen.rechazadas_directamente}`;

    for (const prop of filtradas) {
      const tr = el("tr", { className: "hover:bg-slate-800/60" });

      const tdEstado = el("td");
      tdEstado.appendChild(
        el("span", {
          className: `badge badge-sm font-semibold prop-${prop.estado_analisis}`,
          text: prop.etiqueta_estado,
        })
      );
      const partesSub = [];
      if (prop.veredicto) partesSub.push(`veredicto: ${prop.veredicto}`);
      if (prop.alerta_telegram_enviada) partesSub.push("Telegram enviado");
      if (partesSub.length > 0) {
        tdEstado.appendChild(
          el("div", { className: "text-xs text-slate-400 mt-1", text: partesSub.join(" · ") })
        );
      }

      const tdProp = el("td");
      tdProp.appendChild(el("div", { className: "font-medium text-slate-100", text: prop.ubicacion }));
      const locParts = [prop.ciudad, prop.codigo_postal].filter(Boolean);
      if (locParts.length > 0) {
        tdProp.appendChild(el("div", { className: "text-xs text-slate-400", text: locParts.join(", ") }));
      }
      if (prop.contacto_vendedor) {
        tdProp.appendChild(
          el("div", { className: "text-xs text-emerald-400/90 mt-0.5", text: `Contacto: ${prop.contacto_vendedor}` })
        );
      }

      const linksWrap = el("div", { className: "flex flex-wrap gap-2 mt-1" });
      if (prop.url_origen && (prop.url_origen.startsWith("https://") || prop.url_origen.startsWith("http://"))) {
        linksWrap.appendChild(
          el("a", {
            className: "link link-info text-xs",
            text: "Ver publicación",
            attrs: { href: prop.url_origen, target: "_blank", rel: "noopener noreferrer" },
          })
        );
      }
      const fotos = Array.isArray(prop.imagenes) ? prop.imagenes.slice(0, 2) : [];
      fotos.forEach((fotoUrl, idx) => {
        if (typeof fotoUrl === "string" && (fotoUrl.startsWith("https://") || fotoUrl.startsWith("http://"))) {
          linksWrap.appendChild(
            el("a", {
              className: "link link-info text-xs",
              text: `Foto ${idx + 1}`,
              attrs: { href: fotoUrl, target: "_blank", rel: "noopener noreferrer" },
            })
          );
        }
      });
      if (linksWrap.childNodes.length > 0) tdProp.appendChild(linksWrap);

      const tdPlat = el("td", { className: "text-xs uppercase text-slate-300", text: prop.plataforma });
      const tdPrecio = el("td", { className: "font-mono text-xs text-slate-100", text: formatUsd(prop.precio_usd) });

      const capTxt = prop.cap_rate_pct !== null && prop.cap_rate_pct !== undefined
        ? `${Number(prop.cap_rate_pct).toFixed(2)}%`
        : "—";
      const capexTxt = prop.capex_estimado !== null && prop.capex_estimado !== undefined
        ? formatUsd(prop.capex_estimado)
        : "—";
      const tdMetrics = el("td", { className: "text-xs text-slate-300", text: `Cap: ${capTxt} · CAPEX: ${capexTxt}` });

      const tdMotivo = el("td", {
        className: "text-xs text-slate-400 max-w-sm",
        text: prop.motivo || (prop.analizada ? "Evaluada sin observaciones adicionales" : "Pendiente de evaluación en orquestador"),
      });

      tr.append(tdEstado, tdProp, tdPlat, tdPrecio, tdMetrics, tdMotivo);
      tbody.appendChild(tr);
    }
  }

  function closeSweepPropertiesModal() {
    byId("job-properties-modal")?.classList.remove("open");
  }

  async function openSweepProperties(job) {
    const modal = byId("job-properties-modal");
    const titleEl = byId("job-properties-title");
    const subtitleEl = byId("job-properties-subtitle");
    const statusEl = byId("job-properties-status");
    const tbody = byId("job-properties-tbody");
    const tabsEl = byId("job-properties-tabs");
    if (!modal || !titleEl || !subtitleEl || !statusEl || !tbody || !tabsEl) return;

    titleEl.textContent = `Propiedades del barrido — ${job.query || job.job_id}`;
    subtitleEl.textContent = `Job ID: ${job.job_id} · Estado: ${job.status || "desconocido"}`;
    statusEl.textContent = "Cargando propiedades analizadas, enviadas a aprobación y rechazadas...";
    tbody.replaceChildren();
    tabsEl.replaceChildren();
    activePropertiesFilter = "all";
    currentSweepProperties = null;
    modal.classList.add("open");

    try {
      const { ok, status, data } = await panelApi.getJobProperties(job.job_id);
      if (!ok) {
        statusEl.textContent = `Error ${status}: ${data.detail || JSON.stringify(data)}`;
        return;
      }
      currentSweepProperties = data;
      renderSweepPropertiesTabs();
      renderSweepPropertiesTable();
    } catch (err) {
      statusEl.textContent = `Error consultando propiedades del barrido: ${err}`;
    }
  }

  function renderJobsTable() {
    const tbody = byId("jobs-tbody");
    if (!tbody) return;
    tbody.replaceChildren();

    for (const job of jobsMap.values()) {
      const tr = el("tr", {
        className: "job-row cursor-pointer transition-colors hover:bg-slate-800/70",
        attrs: { title: "Haz clic para ver el detalle del job" },
      });
      tr.addEventListener("click", () => loadJobDetail(job.job_id));

      const tdId = el("td", { className: "font-mono text-xs text-slate-300", text: job.job_id });
      const tdStatus = el("td");
      tdStatus.appendChild(
        el("span", {
          className: `badge badge-sm font-semibold status-${job.status}`,
          text: job.status,
        })
      );
      const tdQuery = el("td", { className: "text-sm text-slate-100", text: job.query });
      const tdPlatforms = el("td", {
        className: "text-xs text-slate-400",
        text: (job.plataformas || []).join(", "),
      });

      const tdProps = el("td");
      const btnProps = el("button", {
        className: "btn-icon-props btn btn-xs btn-outline btn-info gap-1",
        attrs: {
          type: "button",
          title: "Ver propiedades analizadas, enviadas a aprobación y rechazadas",
          "aria-label": `Ver propiedades del barrido ${job.query || job.job_id}`,
        },
      });
      btnProps.appendChild(createHouseListIcon());
      btnProps.appendChild(el("span", { text: "Ver" }));
      btnProps.addEventListener("click", (ev) => {
        ev.stopPropagation();
        openSweepProperties(job);
      });
      tdProps.appendChild(btnProps);

      tr.append(tdId, tdStatus, tdQuery, tdPlatforms, tdProps);
      tbody.appendChild(tr);
    }
  }

  async function loadRecentJobs() {
    try {
      const { ok, data } = await panelApi.getRecentJobs(50);
      if (ok && Array.isArray(data)) {
        for (const job of data) {
          if (job.job_id) jobsMap.set(job.job_id, job);
        }
        renderJobsTable();
      }
    } catch (err) {
      appendTelemetry(`Error cargando jobs automáticos: ${err}`);
    }
  }

  async function loadJobDetail(jobId) {
    const detailEl = byId("job-detail");
    if (!detailEl) return;
    if (!jobId) {
      detailEl.textContent = "Escribe un job_id o crea un barrido para consultar su detalle.";
      return;
    }
    try {
      const { ok, status, data } = await panelApi.getJobDetail(jobId);
      if (!ok) {
        detailEl.textContent = `Error ${status}: ${JSON.stringify(data, null, 2)}`;
        return;
      }
      if (data.job_id) {
        jobsMap.set(data.job_id, data);
        const lookup = byId("lookup-job-id");
        if (lookup) lookup.value = data.job_id;
        renderJobsTable();
      }
      detailEl.textContent = JSON.stringify(data, null, 2);
    } catch (err) {
      detailEl.textContent = `Error consultando job ${jobId}: ${err}`;
    }
  }

  async function createSweepJob() {
    const query = (byId("query-input")?.value || "").trim();
    const detailEl = byId("job-detail");
    const { ok, data } = await panelApi.createJob(query, [
      "zillow",
      "realtor",
      "redfin",
      "trulia",
      "loopnet",
      "craigslist",
      "century21",
      "coldwell",
      "remax",
    ]);
    if (ok && data.job_id) {
      jobsMap.set(data.job_id, data);
      const lookup = byId("lookup-job-id");
      if (lookup) lookup.value = data.job_id;
      renderJobsTable();
    }
    if (detailEl) detailEl.textContent = JSON.stringify(data, null, 2);
  }

  function connectTelemetryWs() {
    const statusEl = byId("ws-status");
    if (wsConnection) wsConnection.close();
    wsConnection = panelApi.createTelemetrySocket();
    wsConnection.onopen = () => {
      if (statusEl) statusEl.textContent = "Telemetría WS: conectado";
      appendTelemetry("Conectado al feed de telemetría.");
    };
    wsConnection.onmessage = (ev) => appendTelemetry(ev.data);
    wsConnection.onclose = () => {
      if (statusEl) statusEl.textContent = "Telemetría WS: desconectado";
    };
  }

  function bindEvents() {
    byId("btn-create-job")?.addEventListener("click", createSweepJob);
    byId("btn-lookup-job")?.addEventListener("click", () => {
      const id = (byId("lookup-job-id")?.value || "").trim();
      loadJobDetail(id);
    });
    byId("btn-connect-ws")?.addEventListener("click", connectTelemetryWs);
    byId("btn-close-properties-modal")?.addEventListener("click", closeSweepPropertiesModal);
    byId("job-properties-modal")?.addEventListener("click", (ev) => {
      if (ev.target === ev.currentTarget) closeSweepPropertiesModal();
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") closeSweepPropertiesModal();
    });
  }

  return {
    appendTelemetry,
    bindEvents,
    loadRecentJobs,
  };
}
