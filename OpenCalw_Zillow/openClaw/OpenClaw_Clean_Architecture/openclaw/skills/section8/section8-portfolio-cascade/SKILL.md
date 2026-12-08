---
name: section8-portfolio-cascade
description: Administra el motor de capital de 10 viviendas, retiro mensual, reparto 80/20 y cancelación de deuda en cascada.
---

# PORTFOLIO & DEBT CASCADE ENGINE

## Variables de Estado
`capital_usd_disponible`, `numero_viviendas` (0–10), `fondo_adquisicion`, `retiro_objetivo = 500 USD/mes`, `reservas_por_propiedad`, `saldo_deuda_por_propiedad`, `cuota_contractual_por_propiedad`, `bono_futuro_por_propiedad`, `fase` (`ADQUISICION` | `TRANSICION` | `CANCELACION_CASCADA` | `LIBRE_DE_DEUDA`).

## Ejecución Mensual por Fase

### 1. ADQUISICION (0 a 9 viviendas)
1. Cobrar rentas efectivamente recibidas.
2. Pagar gastos operativos, servicing y cuotas contractuales de todas las viviendas.
3. Reponer reservas mínimas por propiedad y reserva general.
4. Separar hasta **USD 500/mes total** para el usuario solo si hay flujo libre real (nunca desde deuda ni reservas).
5. Repartir excedente restante: **80%** a `fondo_adquisicion` y **20%** a amortización extraordinaria de la vivienda 1 (si no hay vivienda 1 o ya está saldada, 100% a `fondo_adquisicion`).
6. Comprar siguiente unidad solo cuando `fondo_adquisicion` cubra `cash_to_close` + reservas mínimas y pase underwriting conservador.

### 2. TRANSICION Y CANCELACION_CASCADA (Al llegar a 10 viviendas)
1. Bloquear nuevas compras y mantener puntuales las 10 cuotas mínimas.
2. Ordenar prioridad de cancelación: vivienda 1 → 2 → … → 10.
3. Aplicar 100% del excedente libre (tras gastos, cuotas mínimas, reservas y retiro de hasta USD 500) al principal de la deuda prioritaria.
4. Solicitar `payoff statement` antes de liquidar, verificar liberación de lien/título y redirigir la cuota liberada a la siguiente vivienda.

### 3. LIBRE_DE_DEUDA
- Verificar liberación total de gravámenes, mantener reservas, retiro objetivo de hasta USD 500/mes y cumplimiento HCV continuo.

## Entregable Mensual
Reporte consolidado con liquidez USDT/USD, fase, rentas cobradas vs. esperadas, flujo libre, retiro, fondo de adquisición, amortización extra, saldos de deuda, bonos futuros y próxima acción.
