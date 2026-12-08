# SECTION 8 – REAL ESTATE NEGOTIATOR

Skill de OpenClaw para investigar, evaluar y negociar viviendas de alquiler en Estados Unidos mediante Seller Financing y con potencial Housing Choice Voucher (Section 8).

## Contenido

- `SKILL.md`: instrucciones principales del agente.
- `references/financial-model.md`: fórmulas, reglas de caja y fases.
- `references/due-diligence.md`: revisión del inmueble, vendedor, título y HCV.
- `references/negotiation-playbook.md`: guion de descubrimiento y negociación.
- `templates/property-evaluation.json`: plantilla de evaluación.
- `templates/contact-log.csv`: bitácora de contactos.
- `install.ps1`: instalador Windows PowerShell.
- `install.sh`: instalador Linux/macOS.

## Reglas financieras incorporadas

- Capital de referencia: 50.000 USDT, convertido a USD con cotización y comisiones reales.
- Adquisición progresiva hasta diez viviendas, sin fecha límite fija.
- Cada casa paga su financiación desde la compra.
- Durante adquisición: después de obligaciones, reservas y retiro disponible, 80% del excedente al fondo de adquisición y 20% a amortizar la primera casa. Si no hay primera deuda o ya está pagada, ese porcentaje se dirige a adquisición.
- Retiro objetivo: hasta USD 500 mensuales entre todas las casas.
- Bono solidario negociado desde el inicio: seis meses preferidos, ocho meses máximo, pagadero solo después de cancelar la financiación y cumplir las condiciones acordadas.
- Al llegar a diez viviendas: se detienen compras y se cancela en cascada de la 1 a la 10, pagando siempre las cuotas mínimas de las demás.

## Instalación rápida

### Windows PowerShell

1. Extrae el ZIP.
2. Abre PowerShell en la carpeta extraída.
3. Ejecuta:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\install.ps1
```

Si OpenClaw usa un workspace personalizado:

```powershell
.\install.ps1 -Workspace "C:\ruta\a\tu\workspace"
```

### Linux/macOS

```bash
chmod +x ./install.sh
./install.sh
```

O con workspace personalizado:

```bash
./install.sh "/ruta/a/tu/workspace"
```

Los scripts copian la carpeta del skill a `<workspace>/skills/section8-real-estate-negotiator`.

## Verificación

```bash
openclaw skills list
```

Si no aparece, confirma el workspace activo de tu agente. Después reinicia el Gateway o inicia una sesión nueva:

```bash
openclaw gateway restart
```

Invocación:

```text
/skill section8-real-estate-negotiator
```

También puedes pedir en lenguaje natural: “Usa SECTION 8 – REAL ESTATE NEGOTIATOR para analizar esta propiedad”.

## Importante: integraciones

El skill contiene instrucciones y flujos de trabajo, pero no instala por sí solo acceso a Zillow, Realtor.com, MLS, Gmail, WhatsApp, llamadas, SMS, CRM, Google Calendar, registros públicos ni PHA. Esas capacidades requieren herramientas/conectores disponibles y autorizados en tu OpenClaw.

No habilites envío automático de mensajes, pagos, firma de contratos ni transferencia de fondos. El agente debe pedir autorización antes de acciones vinculantes o que revelen datos privados.

## Personalización

Edita `SKILL.md` para modificar las instrucciones. Los documentos de `references/` contienen detalle complementario. Tras editar, inicia una sesión nueva o reinicia Gateway para refrescar la instantánea del skill.
