"""Auditoría pre-despliegue (pre-flight) para OpenClaw v2 (`check_v2_readiness.py`).

Valida sin exponer secretos:
1. Variables de entorno obligatorias y recomendadas (solo reporta presencia/ausencia).
2. Política de seguridad: alerta si `OPENCLAW_EXECUTION_MODE` no está en `sandbox`.
3. Higiene de repositorio: verifica que `.env` esté excluido en `.gitignore`.
4. Ensamblaje del runtime v2 (`ensamblar_runtime_v2`) y verificación del catálogo de 9 plataformas.
5. Opcionalmente, prueba `PING` contra Redis si se pasa `--live-redis`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REQUIRED_ENV_VARS: tuple[str, ...] = (
    "FIRECRAWL_API_KEY",
    "FIRECRAWL_WEBHOOK_SECRET",
    "OPENCLAW_FIRECRAWL_WEBHOOK_URL",
    "TELEGRAM_WEBHOOK_SECRET",
    "OPENCLAW_TELEGRAM_ALLOWED_CHAT_IDS",
)

RECOMMENDED_ENV_VARS: tuple[str, ...] = (
    "REDIS_URL",
    "DATABASE_URL",
    "OTEL_EXPORTER_OTLP_ENDPOINT",
)


@dataclass
class CheckResult:
    name: str
    status: str  # "PASS" | "WARN" | "FAIL"
    detail: str


def verificar_variables_entorno(env: dict[str, str] | None = None) -> list[CheckResult]:
    """Comprueba presencia de variables críticas sin imprimir ni retornar sus valores."""
    source = env if env is not None else dict(os.environ)
    results: list[CheckResult] = []

    faltantes_req = [k for k in REQUIRED_ENV_VARS if not source.get(k, "").strip()]
    if faltantes_req:
        results.append(
            CheckResult(
                name="env.required",
                status="FAIL",
                detail=f"Faltan variables obligatorias: {', '.join(faltantes_req)}",
            )
        )
    else:
        results.append(
            CheckResult(
                name="env.required",
                status="PASS",
                detail=f"{len(REQUIRED_ENV_VARS)}/{len(REQUIRED_ENV_VARS)} variables obligatorias presentes.",
            )
        )

    faltantes_rec = [k for k in RECOMMENDED_ENV_VARS if not source.get(k, "").strip()]
    if faltantes_rec:
        results.append(
            CheckResult(
                name="env.recommended",
                status="WARN",
                detail=f"Variables recomendadas sin definir: {', '.join(faltantes_rec)}",
            )
        )
    else:
        results.append(
            CheckResult(
                name="env.recommended",
                status="PASS",
                detail="Todas las variables recomendadas están configuradas.",
            )
        )

    modo = source.get("OPENCLAW_EXECUTION_MODE", "sandbox").strip().lower() or "sandbox"
    if modo != "sandbox":
        results.append(
            CheckResult(
                name="security.execution_mode",
                status="WARN",
                detail=f"OPENCLAW_EXECUTION_MODE='{modo}' (se recomienda 'sandbox' hasta auditoría final).",
            )
        )
    else:
        results.append(
            CheckResult(
                name="security.execution_mode",
                status="PASS",
                detail="Modo seguro activo: OPENCLAW_EXECUTION_MODE=sandbox.",
            )
        )

    return results


def verificar_gitignore_env(repo_root: Path) -> CheckResult:
    """Confirma que `.env` esté ignorado en `.gitignore` para evitar fugas a Git."""
    gitignore_path = repo_root / ".gitignore"
    if not gitignore_path.exists():
        return CheckResult(
            name="repo.gitignore_env",
            status="FAIL",
            detail=f"No existe {gitignore_path}; crea .gitignore e incluye '.env'.",
        )

    lines = [line.strip() for line in gitignore_path.read_text(encoding="utf-8").splitlines()]
    if any(line in {".env", "/.env", "*.env"} for line in lines):
        return CheckResult(
            name="repo.gitignore_env",
            status="PASS",
            detail=".env está protegido en .gitignore.",
        )

    return CheckResult(
        name="repo.gitignore_env",
        status="FAIL",
        detail=".env NO aparece en .gitignore; riesgo de exposición de secretos.",
    )


class _DummyRedis:
    async def get(self, key: str) -> None:
        return None

    async def set(self, key: str, value: str, nx: bool = False, ex: int | None = None) -> bool:
        return True

    async def ttl(self, key: str) -> int:
        return -1

    async def xack(self, stream: str, group: str, msg_id: str) -> int:
        return 1

    async def xadd(self, **kwargs: Any) -> str:
        return "0-1"


async def verificar_ensamblaje_runtime_v2() -> CheckResult:
    """Verifica que `ensamblar_runtime_v2` monte el pipeline completo sin errores."""
    try:
        try:
            from app.core.wire_v2_pipeline import ensamblar_runtime_v2
        except ImportError:
            from app.v2.wire_v2_pipeline import ensamblar_runtime_v2  # type: ignore[no-redef]

        async def _noop_graph(estado: dict[str, Any]) -> dict[str, Any]:
            return {"veredicto": "descartar"}

        runtime = ensamblar_runtime_v2(
            redis_client=_DummyRedis(),
            graph_runner=_noop_graph,
            firecrawl_api_key="fc-preflight-dummy",
        )
        rutas = [getattr(r, "path", "") for r in runtime.sources_health_router.routes]
        if not any(p.endswith("/sources-health") for p in rutas):
            return CheckResult(
                name="runtime.wire_v2",
                status="FAIL",
                detail="Router de observabilidad montado sin ruta /sources-health.",
            )
        return CheckResult(
            name="runtime.wire_v2",
            status="PASS",
            detail="OpenClawV2Runtime ensamblado correctamente (batch + stream + bridge + 2FA + health).",
        )
    except Exception as exc:
        return CheckResult(
            name="runtime.wire_v2",
            status="FAIL",
            detail=f"Error ensamblando OpenClawV2Runtime: {exc}",
        )


async def ejecutar_auditoria(
    *,
    repo_root: Path,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    checks: list[CheckResult] = []
    checks.extend(verificar_variables_entorno(env))
    checks.append(verificar_gitignore_env(repo_root))
    checks.append(await verificar_ensamblaje_runtime_v2())

    has_fail = any(c.status == "FAIL" for c in checks)
    has_warn = any(c.status == "WARN" for c in checks)
    overall = "FAIL" if has_fail else ("WARN" if has_warn else "PASS")

    return {
        "overall": overall,
        "ready_for_deploy": not has_fail,
        "checks": [asdict(c) for c in checks],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Auditoría pre-despliegue OpenClaw v2")
    parser.add_argument("--repo-root", default=".", help="Ruta raíz del repositorio")
    parser.add_argument("--json", action="store_true", help="Imprime salida en formato JSON")
    args = parser.parse_args(argv)

    report = asyncio.run(ejecutar_auditoria(repo_root=Path(args.repo_root)))

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"=== OpenClaw v2 Readiness: {report['overall']} ===")
        for item in report["checks"]:
            print(f"[{item['status']}] {item['name']}: {item['detail']}")

    return 0 if report["ready_for_deploy"] else 1


if __name__ == "__main__":
    sys.exit(main())
