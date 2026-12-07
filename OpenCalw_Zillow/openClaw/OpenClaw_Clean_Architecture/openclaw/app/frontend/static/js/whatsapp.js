import { panelApi } from "./api.js";
import { byId, el } from "./dom.js";

export function createWhatsAppController() {
  let contactsCache = [];
  let messagesCache = [];
  let selectedKey = "";

  function contactKey(c) {
    return `${c.telefono_e164 || ""}::${c.ubicacion || ""}`;
  }

  function getInitials(c) {
    const raw = (c.agente || c.ubicacion || "W").replace(/[^A-Za-z0-9]/g, "").slice(0, 2);
    return (raw || "WA").toUpperCase();
  }

  function getMessagesForContact(c) {
    if (!c) return [];
    const tel = c.telefono_e164 || "";
    const prop = (c.ubicacion || "").trim();
    const matched = messagesCache.filter((m) => {
      const peerMatch = tel && (m.to === tel || m.from === tel);
      if (!peerMatch) return false;
      if (prop && prop !== "Chat directo / Prueba" && m.property_label) {
        return m.property_label === prop || m.direction === "inbound";
      }
      return true;
    });
    return matched.slice().reverse();
  }

  function findSelectedContact() {
    if (!selectedKey) return null;
    return contactsCache.find((c) => contactKey(c) === selectedKey) || null;
  }

  function renderMessages() {
    const listEl = byId("wa-messages-list");
    if (!listEl) return;
    const c = findSelectedContact();
    const selectedTo = (byId("wa-to")?.value || "").trim();
    const msgs = c
      ? getMessagesForContact(c)
      : (selectedTo
        ? messagesCache.filter((m) => m.to === selectedTo || m.from === selectedTo).slice().reverse()
        : messagesCache.slice().reverse());

    listEl.replaceChildren();
    if (!msgs.length) {
      listEl.appendChild(
        el("div", {
          className: "text-sm text-slate-400 m-auto bg-[#182229] px-4 py-2 rounded-lg border border-[#222e35]",
          text: "Sin mensajes enviados ni recibidos todavía para este contacto.",
        })
      );
      return;
    }

    for (const m of msgs) {
      const isIn = m.direction === "inbound";
      const bubble = el("div", { className: `wa-bubble ${isIn ? "inbound" : "outbound"}` });
      bubble.appendChild(el("div", { text: m.message || "" }));

      if (m.error) {
        bubble.appendChild(el("div", { className: "text-xs text-rose-300 mt-1", text: `Error: ${m.error}` }));
      }

      const hora = (m.timestamp || "").slice(0, 19).replace("T", " ");
      const statusTxt = isIn ? "Recibido" : (m.status === "sent" ? "✓ Enviado" : (m.status || ""));
      const meta = el("div", { className: "wa-bubble-meta" }, [
        el("span", { text: hora }),
        el("span", { text: statusTxt }),
      ]);
      bubble.appendChild(meta);
      listEl.appendChild(bubble);
    }
    listEl.scrollTop = listEl.scrollHeight;
  }

  function renderContactList() {
    const listEl = byId("wa-contact-list");
    if (!listEl) return;
    const query = (byId("wa-contact-search")?.value || "").trim().toLowerCase();
    const filtered = contactsCache.filter((c) => {
      if (!query) return true;
      return (
        (c.ubicacion || "").toLowerCase().includes(query) ||
        (c.agente || "").toLowerCase().includes(query) ||
        (c.telefono_e164 || "").toLowerCase().includes(query)
      );
    });

    listEl.replaceChildren();
    if (!filtered.length) {
      listEl.appendChild(el("div", { className: "text-xs text-slate-400 p-4", text: "Sin contactos que coincidan." }));
      return;
    }

    for (const c of filtered) {
      const key = contactKey(c);
      const isActive = key === selectedKey;
      const item = el("div", { className: `wa-contact-item ${isActive ? "active" : ""}` });
      item.addEventListener("click", () => selectContact(c));

      const avatar = el("div", {
        className: "w-10 h-10 rounded-full bg-[#2a3942] text-emerald-100 font-bold text-xs flex items-center justify-center shrink-0",
        text: getInitials(c),
      });

      const msgs = getMessagesForContact(c);
      const lastMsg = msgs.length ? msgs[msgs.length - 1] : null;
      const preview = lastMsg ? (lastMsg.message || "").slice(0, 52) : (c.agente || "Sin mensajes aún");

      const badge = c.enviado
        ? el("span", { className: "badge badge-xs status-completed font-semibold shrink-0", text: "Enviado" })
        : el("span", { className: "badge badge-xs status-pending font-semibold shrink-0", text: "Pendiente" });

      const topRow = el("div", { className: "flex items-center justify-between gap-2" }, [
        el("span", { className: "text-sm font-semibold text-slate-100 truncate", text: c.ubicacion }),
        badge,
      ]);

      const meta = el("div", { className: "flex-1 min-w-0" }, [
        topRow,
        el("div", {
          className: "text-xs text-slate-400 truncate",
          text: `${c.telefono_e164}${c.agente ? " · " + c.agente : ""}`,
        }),
        el("div", { className: "text-xs text-slate-400/90 truncate mt-0.5", text: preview }),
      ]);

      item.append(avatar, meta);
      listEl.appendChild(item);
    }
  }

  function selectContact(c) {
    if (!c) return;
    selectedKey = contactKey(c);
    const avatarEl = byId("wa-chat-avatar");
    if (avatarEl) avatarEl.textContent = getInitials(c);
    if (byId("wa-to")) byId("wa-to").value = c.telefono_e164 || "";
    if (byId("wa-property")) byId("wa-property").value = c.ubicacion || "";
    if (byId("wa-price")) byId("wa-price").value = String(Math.round(Number(c.precio_usd || 65000)));
    if (byId("wa-chat-title")) byId("wa-chat-title").textContent = c.ubicacion || c.telefono_e164;
    if (byId("wa-chat-subtitle")) {
      byId("wa-chat-subtitle").textContent = `${c.telefono_e164}${c.agente ? " · " + c.agente : ""}`;
    }

    const badgeEl = byId("wa-contact-badge");
    if (badgeEl) {
      badgeEl.replaceChildren(
        c.enviado
          ? el("span", {
              className: "badge badge-sm status-completed font-semibold",
              text: `✅ Enviado (${getMessagesForContact(c).length})`,
            })
          : el("span", {
              className: "badge badge-sm status-pending font-semibold",
              text: "⏳ Pendiente",
            })
      );
    }

    renderContactList();
    renderMessages();
  }

  async function loadState() {
    const statusEl = byId("wa-config-status");
    const summaryEl = byId("wa-contacts-summary");
    try {
      const { ok, status, data } = await panelApi.getWhatsAppState();
      if (!ok) throw new Error(`HTTP ${status}`);
      if (statusEl) statusEl.textContent = `${data.phone_number || ""} · ${data.mode}`;

      contactsCache = data.contactos || [];
      messagesCache = data.mensajes || [];
      const sentCount = contactsCache.filter((c) => c.enviado).length;
      if (summaryEl) summaryEl.textContent = `${contactsCache.length} chats · ${sentCount} enviados`;

      let current = findSelectedContact();
      if (!current && contactsCache.length > 0) {
        current = contactsCache.find((c) => c.total_mensajes > 0) || contactsCache[0];
      }
      if (current) {
        selectContact(current);
      } else {
        renderContactList();
        renderMessages();
      }
    } catch (err) {
      if (statusEl) statusEl.textContent = `Error cargando estado de WhatsApp: ${err.message}`;
    }
  }

  async function loadDraft() {
    const etapa = Number(byId("wa-stage")?.value || 1);
    const ubicacion = (byId("wa-property")?.value || "").trim() || "the property";
    const precio = Number(byId("wa-price")?.value || 65000);
    const feedbackEl = byId("wa-send-feedback");
    if (feedbackEl) feedbackEl.textContent = "Generando guía...";
    try {
      const { ok, status, data } = await panelApi.getWhatsAppDraft(etapa, ubicacion, precio);
      if (!ok) throw new Error(`HTTP ${status}`);
      const msgEl = byId("wa-message");
      if (msgEl) msgEl.value = data.mensaje || "";
      if (feedbackEl) feedbackEl.textContent = `Guía de Etapa ${etapa} cargada. Adáptala antes de enviar.`;
    } catch (err) {
      if (feedbackEl) feedbackEl.textContent = `Error generando guía: ${err.message}`;
    }
  }

  async function sendMessage() {
    const to = (byId("wa-to")?.value || "").trim();
    const property_label = (byId("wa-property")?.value || "").trim();
    const msgEl = byId("wa-message");
    const message = (msgEl?.value || "").trim();
    const force_live = Boolean(byId("wa-force-live")?.checked);
    const feedbackEl = byId("wa-send-feedback");
    if (!to || !message) {
      if (feedbackEl) feedbackEl.textContent = "Ingresa el teléfono destino (+1...) y el mensaje.";
      return;
    }
    if (feedbackEl) feedbackEl.textContent = "Enviando...";
    try {
      const { ok, status, data } = await panelApi.sendWhatsAppMessage({
        to,
        message,
        property_label,
        force_live,
      });
      if (!ok) throw new Error(data.detail || `HTTP ${status}`);
      if (data.error) {
        if (feedbackEl) feedbackEl.textContent = `Error Meta (${data.status}): ${data.error}`;
      } else {
        if (msgEl) msgEl.value = "";
        if (feedbackEl) {
          feedbackEl.textContent = `Enviado (${data.status}${data.provider_message_id ? " · " + data.provider_message_id : ""})`;
        }
      }
      await loadState();
    } catch (err) {
      if (feedbackEl) feedbackEl.textContent = `Error al enviar: ${err.message}`;
    }
  }

  function toggleGuideDrawer() {
    byId("wa-guide-drawer")?.classList.toggle("open");
  }

  async function openEvolutionQrModal() {
    const modal = byId("wa-qr-modal");
    const statusEl = byId("wa-qr-status");
    const imgEl = byId("wa-qr-img");
    if (!modal || !statusEl || !imgEl) return;
    modal.classList.add("open");
    statusEl.textContent = "Consultando Evolution API...";
    imgEl.classList.add("hidden");
    try {
      const { ok, data } = await panelApi.getEvolutionQr();
      if (!ok || !data.configured) {
        statusEl.textContent = "Evolution API no configurada.";
        return;
      }
      if (data.state === "open") {
        statusEl.textContent = `✅ Instancia "${data.instance}" conectada y lista para enviar/recibir.`;
        return;
      }
      if (data.qr_base64) {
        imgEl.src = data.qr_base64;
        imgEl.classList.remove("hidden");
        statusEl.textContent = `Escanea este QR en WhatsApp → Dispositivos vinculados (estado: ${data.state}).`;
      } else {
        statusEl.textContent = `Estado: ${data.state}. Pulsa Actualizar QR en unos segundos.`;
      }
    } catch (err) {
      statusEl.textContent = `Error consultando QR: ${err.message}`;
    }
  }

  function closeEvolutionQrModal() {
    byId("wa-qr-modal")?.classList.remove("open");
  }

  function bindEvents() {
    byId("btn-wa-toggle-guide")?.addEventListener("click", toggleGuideDrawer);
    byId("btn-wa-qr")?.addEventListener("click", openEvolutionQrModal);
    byId("btn-refresh-wa-qr")?.addEventListener("click", openEvolutionQrModal);
    byId("btn-close-wa-qr")?.addEventListener("click", closeEvolutionQrModal);
    byId("wa-qr-modal")?.addEventListener("click", (ev) => {
      if (ev.target === ev.currentTarget) closeEvolutionQrModal();
    });
    byId("btn-wa-quick-guide")?.addEventListener("click", toggleGuideDrawer);
    byId("wa-contact-search")?.addEventListener("input", renderContactList);
    byId("btn-wa-refresh")?.addEventListener("click", loadState);
    byId("btn-wa-draft")?.addEventListener("click", loadDraft);
    byId("btn-wa-send")?.addEventListener("click", sendMessage);
    byId("wa-message")?.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.shiftKey) {
        ev.preventDefault();
        sendMessage();
      }
    });
  }

  return {
    bindEvents,
    loadState,
  };
}
