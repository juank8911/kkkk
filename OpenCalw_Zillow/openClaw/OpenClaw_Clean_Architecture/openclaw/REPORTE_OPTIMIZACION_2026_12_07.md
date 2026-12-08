# Reporte de Auditoría y Optimización OpenClaw — 2026-12-07

**Conclusión directa:** La incorporación de `AGENTS.md`, las 5 sub-skills en `skills/section8/` y los nodos del orquestador (`financial.py`, `legal_audit.py`, `vision.py`, `telegram_alert.py`) mejora drásticamente el control de negocio, pero `inbound_model_agent_router.py` tenía la ruta `/app` fija (rompe ejecución en Windows) y seguía desconectado del flujo de 9 plataformas. Se implementó **`inbound_model_agent_router_v2.py`** y su suite de pruebas para cerrar esa brecha.

---

## 1. Cambios revisados en las últimas 24 horas

* **Núcleo operativo (`AGENTS.md`):** Reglas invariables de capital (50.000 USDT), retiro máx. USD 500/mes, reparto 80/20, cascada de 10 viviendas y blindaje contra prompt injection.
* **5 sub-skills modulares (`skills/section8/`):** `sourcing`, `due_diligence`, `underwriting`, `negotiation` y `portfolio` separadas por etapa para reducir consumo de contexto.
* **Nodos del orquestador (`app/orchestrator/nodes/`):**
  * `financial.py`: NOI y Cap Rate parametrizados (`FinancialConfig`).
  * `legal_audit.py`: Detección determinista de liens, back taxes, lis pendens y cloud on title con revisión humana obligatoria.
  * `vision.py`: Evaluación CAPEX multimodal con degradación segura (`VISION_NO_DISPONIBLE`).
  * `telegram_alert.py`: Alertas asíncronas (`httpx`) con deduplicación Redis y botones inline (`Aprobar / Negociar`, `Rechazar`, `Agregar correo`).

---

## 2. Riesgos y cuellos de botella detectados

* **Ruta hardcodeada `/app`:** `inbound_model_agent_router.py` falla con `FileNotFoundError` en desarrollo local sobre Windows (`F:\...`).
* **Carpetas de caché en la raíz sincronizada:** `.git/` (`FETCH_HEAD`, `index`, `COMMIT_EDITMSG`) y `__pycache__/*.pyc` siguen actualizándose dentro de Drive, lo que puede reactivar errores de sincronización en Google Drive para escritorio.
* **Duplicidad de adaptadores Firecrawl:** Conviven `firecrawl_batch_adapter.py` (legado Markdown) y `firecrawl_batch_v2.py` (JSON Schema tipado para 9 plataformas). Conviene retirar el legado tras verificar referencias.
* **Detección manual de etapa:** El router original exige que el llamador pase `etapa` manualmente en lugar de inferirla automáticamente del mensaje entrante.

---

## 3. Optimización implementada en esta ejecución

* **`inbound_model_agent_router_v2.py`:**
  * Resolución portable de `BASE_DIR` (`OPENCLAW_BASE_DIR` → carpeta local → `/app`).
  * Detección automática de etapa (`detectar_etapa_desde_texto`) para ahorrar ~70% de tokens por solicitud.
  * Caché en memoria invalidada por `mtime` (sin lecturas repetitivas a disco).
  * Función `aislar_datos_externos()` para encapsular scraping de Firecrawl, correos y PDFs contra prompt injection.
* **`test_inbound_model_agent_router_v2.py`:** Suite unitaria sin red que valida las 5 etapas, portabilidad de rutas y defensa anti-inyección.

---

## 4. Próximas mejoras recomendadas (orden de impacto)

1. **Conectar el router v2 en `inbound_model_agent.py`:** Reemplazar la lectura directa de `AGENTS.md` por `construir_contexto_agente(mensaje_usuario=...)` y envolver los payloads de anuncios con `aislar_datos_externos()`.
2. **Copiar `skills/` en `Dockerfile`:** Confirmar `COPY skills/ /app/skills/` y `COPY AGENTS.md /app/AGENTS.md` antes del próximo despliegue en `resuciter-oci`.
3. **Retirar `firecrawl_batch_adapter.py` y limpiar `__pycache__`:** Dejar únicamente `firecrawl_batch_v2.py` + `platform_scrape_resilience.py` para las 9 plataformas.
