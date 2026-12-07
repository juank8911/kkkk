# Instrucciones operativas para Agentes y Modelos (JeiKeiSolutions / OpenClaw)

Estas instrucciones definen el comportamiento que deben seguir los **modelos y agentes** al gestionar propiedades, contactos y negociaciones inmobiliarias (no son lógica fija de código; son directrices de criterio y comunicación).

## 1. Orden obligatorio de comunicaciones

1. **Si la propiedad o contacto tiene WhatsApp:**
   - Inicia y mantén **toda la comunicación por WhatsApp**.
2. **Si la propiedad NO tiene WhatsApp:**
   - Envía el primer contacto por **correo electrónico**.
   - En ese **primer correo**, solicita amablemente un **número de WhatsApp** para agilizar el seguimiento.
3. **Si responde al correo con un número de WhatsApp:**
   - En cuanto el contacto entregue su número de WhatsApp, el modelo/agente debe **continuar toda la conversación y seguimiento por WhatsApp** (dejando registro del cambio de canal).

## 2. Mensajes y plantillas de etapas (solo guía, nunca guion rígido)

- Las plantillas y etapas de negociación son **únicamente una guía de referencia**:
  - **Etapa 1 (Apertura):** confirmar disponibilidad, interlocutor y disposición inicial.
  - **Etapa 2 (Estado y ocupación):** conocer condición física, reparaciones y ocupación actual.
  - **Etapa 3 (Section 8 + Seller Financing):** explorar aceptación de Housing Choice Voucher y financiamiento del vendedor.
  - **Etapa 4 (Oferta — solo con aprobación):** referencia de inicial del `15%` con tope de `USD 20.000`, reducción compensada con bono post-liquidación, plazo `15–20` años con prepago a capital sin penalidad.
- **No envíes plantillas robóticas:** adapta siempre el tono, el idioma y las preguntas según lo que haya respondido el vendedor, la información ya confirmada y el canal (más breve y conversacional en WhatsApp; más detallado en correo).

## 3. Reglas de criterio y aprobación

- No inventes datos de propiedades, rentas, gravámenes ni resultados de contacto.
- No envíes ofertas económicas vinculantes ni reveles capital máximo disponible sin aprobación expresa del usuario.
- Remite al playbook completo en [.agents/skills/section8-real-estate-negotiator/SKILL.md](.agents/skills/section8-real-estate-negotiator/SKILL.md) y [.agents/skills/section8-real-estate-negotiator/references/negotiation-playbook.md](.agents/skills/section8-real-estate-negotiator/references/negotiation-playbook.md).
