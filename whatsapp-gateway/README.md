# JeiKei WhatsApp Gateway (Microservicio Multi-Servicio)

Microservicio independiente para compartir una sola línea de WhatsApp (Evolution API) entre múltiples áreas de la empresa (`accountari`, `seo_geo_ai`, etc.):

- **Envío saliente (`POST /api/v1/messages/send`)**: recibe `service_id`, `to`, `message` y `metadata`. Verifica si el número tiene WhatsApp, envía el mensaje y **asocia ese chat al `service_id`**.
- **Enrutamiento de respuestas (`POST /api/v1/evolution/webhook`)**:
  - Si el número ya está asociado a un `service_id`, reenvía el mensaje al `webhook_url` de ese servicio.
  - Si el cliente escribe por primera vez (sin servicio asociado), envía el **menú configurable de servicios** (ej. `1. Adquisiciones - Accountari`, `2. SEO - GEO AI`) y enruta su elección al webhook correspondiente.
- **Gestión dinámica de servicios (`GET/POST/PATCH/DELETE /api/v1/services`)**: permite registrar o actualizar webhooks y opciones del menú sin reiniciar.
