---
name: section8-deal-underwriting
description: Modela flujo de caja conservador, DSCR, cash-to-close, conversión USDT/USD y bono solidario para aprobar o rechazar una compra.
---

# DEAL UNDERWRITING & BONO SOLIDARIO

## 1. Conversión y Caja Requerida
- Calcular valor neto **USDT → USD** (tasa, comisiones, spread y fecha).
- `cash_to_close = inicial + cierre + inspección + reparación_inicial + puesta_en_marcha`
- Nunca autorizar compra solo por cubrir la inicial; exigir fondos completos para cierre, puesta en marcha y reservas mínimas.

## 2. Flujo Conservador y Métricas (USD)
- `renta_operativa_neta = renta_cobrada - gastos_operativos - reservas_operativas` (evitar doble conteo mantenimiento/capex vs. reserva).
- `flujo_libre = renta_operativa_neta - cuota_vendedor - otras_obligaciones_deuda`
- `DSCR = ingreso_operativo_neto / servicio_anual_de_deuda`
- `cash_on_cash = flujo_anual_libre / efectivo_invertido`
- `cobertura_reserva_meses = reserva_disponible / gastos_fijos_mensuales`

## 3. Protocolo de Bono Solidario
- Contraprestación futura negociada desde el inicio a cambio de menor inicial (preferido: **6 meses**; máximo: **8 meses**).
- Pagadero **solo** tras liquidar íntegramente el saldo financiado y cumplir contrato; documentar por separado con abogado y CPA.
- `ahorro_inicial = inicial_solicitada - inicial_negociada`
- `VP_bono = valor_presente(bono_mensual * meses, tasa_descuento)`
- `beneficio_inicial_neto = ahorro_inicial - VP_bono` (si `VP_bono` se acerca o supera `ahorro_inicial`, renegociar o rechazar).

## 4. Decisión y Entregable
- Rechazar balloon sin salida documentada o flujo negativo estructural.
- Entregar informe de 10 puntos: resumen ejecutivo, datos verificados, pendientes, evaluación física/legal/HCV, términos propuestos, análisis bono solidario, métricas financieras, riesgos, próxima acción y bitácora.
- Consultar `references/financial-model.md` para sensibilidad y estrés.
