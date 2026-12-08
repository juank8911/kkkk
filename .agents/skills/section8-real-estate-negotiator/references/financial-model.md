# Modelo financiero y algoritmo de cartera

## Principios

- Capital inicial de referencia: 50.000 USDT. Convertir a USD usando cotización verificable, spread, comisiones y fecha, cuidando siempre **no quedar ilíquidos** al sumar el capital total a invertir (`cash_to_close` + reservas).
- La **cuota inicial mínima** se calcula sobre el valor de la vivienda y el análisis de crédito asume un **plazo de 25 años** para estimar la cuota mensual.
- Regla de flujo mínimo por propiedad: `valor_alquiler_section_8 - cuota_mensual_25_anos - reserva_y_gastos >= USD 300/mes` libres.
- Nunca consumir reservas protegidas para completar una inicial.
- Cada vivienda comienza a pagar Seller Financing desde su adquisición.
- Retiro personal hasta USD 500/mes entre todo el portafolio, condicionado a flujo libre.
- Meta inicial realista: comenzar con **2 o 3 viviendas** rentables y líquidas (techo máximo de largo plazo: 10 propiedades, sin fecha límite artificial).
- Adquisición: 80% del excedente posterior a gastos, deuda contractual, reservas y retiro a fondo de adquisición; 20% a amortización extraordinaria de la primera vivienda. Si no hay primera deuda pendiente, el 20% vuelve a adquisición.
- Al llegar a diez: detener compras y usar todo excedente posterior a obligaciones, reservas y retiro para cancelar la deuda prioritaria en orden 1–10.

## Fórmulas

```text
cash_to_close =
    down_payment
  + closing_costs
  + inspection
  + initial_repairs
  + setup_costs
  + initial_reserve

operating_income_net =
    collected_rent
  - property_tax
  - insurance
  - HOA
  - management
  - utilities_owner_paid
  - maintenance
  - vacancy_allowance
  - capex_reserve

free_cash_flow =
    operating_income_net
  - seller_financing_payment
  - other_debt_service

DSCR = NOI / annual_debt_service
cash_on_cash = annual_free_cash_flow / total_cash_invested
reserve_months = liquid_reserve / fixed_monthly_costs

solidarity_bonus_nominal = bonus_monthly_amount * bonus_months
net_down_payment_benefit = down_payment_savings - present_value(bonus_payments)
```

Evitar doble contabilización de reservas: indicar claramente si mantenimiento/capex se resta como provisión mensual o se acumula en una cuenta de reserva.

## Bono solidario

- Se negocia antes de cerrar, a cambio de una inicial inferior.
- Duración objetivo: seis meses; máximo: ocho meses.
- El pago comienza solo después de cancelar totalmente la financiación y cumplir las condiciones escritas.
- El monto mensual se acuerda expresamente. La cuota mensual habitual puede servir como referencia de negociación, no como valor automático.
- Evaluar valor presente, impuestos, obligaciones y capacidad futura.
- Revisión por abogado inmobiliario y asesor fiscal del estado.
- No comprometer un bono que haga inviable el flujo futuro.

## Orden mensual en fase de adquisición

1. Cobrar rentas efectivamente recibidas.
2. Pagar gastos operativos y cuotas contractuales de todas las propiedades.
3. Reponer reservas hasta los mínimos aprobados.
4. Calcular excedente de caja real.
5. Separar hasta USD 500 para el usuario, nunca más de lo disponible.
6. Del excedente posterior: 80% adquisición y 20% amortización de la primera deuda.
7. Comprar solo cuando el fondo cubra cash-to-close, puesta en marcha y reserva sin vaciar el colchón.
8. Repetir hasta diez.

## Orden mensual en cancelación en cascada

1. Cobrar rentas recibidas.
2. Pagar gastos, reservas y cuotas mínimas de todas las deudas.
3. Separar hasta USD 500 de retiro, sujeto a caja.
4. Aplicar el excedente restante a principal de la deuda prioritaria.
5. Obtener payoff statement y confirmar aplicación a principal.
6. Verificar liberación de gravamen y documentos antes de marcar la casa pagada.
7. Pasar a la siguiente vivienda y añadir la cuota liberada al excedente.
8. Nunca dejar de pagar las demás cuotas mínimas.

## Escenarios obligatorios

- Base conservador.
- Vacancia de 1–3 meses y retraso de aprobación HCV.
- Reparación inesperada mayor.
- Seguro/impuestos más altos.
- Renta aprobada por PHA inferior a la estimada.
- Tasa variable, balloon o refinanciación no disponible.
- Retraso en cobro del inquilino o HAP.
- Variación USDT/USD y comisiones de conversión.

No proyectar crecimiento si los escenarios de estrés llevan a incumplir cuotas, consumir reservas o requerir capital no disponible.
