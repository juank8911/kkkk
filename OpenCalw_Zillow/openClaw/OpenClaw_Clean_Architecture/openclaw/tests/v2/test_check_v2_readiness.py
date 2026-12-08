"""Suite pytest sin red para `check_v2_readiness.py`."""

from __future__ import annotations

from pathlib import Path
import pytest

from app.v2.check_v2_readiness import (
    REQUIRED_ENV_VARS,
    ejecutar_auditoria,
    verificar_gitignore_env,
    verificar_variables_entorno,
)


def test_env_detecta_faltantes_y_no_filtra_secretos():
    env_incompleto = {
        "FIRECRAWL_API_KEY": "fc-secret-valor-sensible",
        "OPENCLAW_EXECUTION_MODE": "sandbox",
    }
    res = verificar_variables_entorno(env_incompleto)
    por_nombre = {r.name: r for r in res}

    assert por_nombre["env.required"].status == "FAIL"
    assert "fc-secret-valor-sensible" not in por_nombre["env.required"].detail
    assert por_nombre["security.execution_mode"].status == "PASS"


def test_env_alerta_si_modo_no_es_sandbox():
    env_live = {k: "ok" for k in REQUIRED_ENV_VARS}
    env_live["OPENCLAW_EXECUTION_MODE"] = "live"
    res = verificar_variables_entorno(env_live)
    por_nombre = {r.name: r for r in res}

    assert por_nombre["env.required"].status == "PASS"
    assert por_nombre["security.execution_mode"].status == "WARN"


def test_gitignore_valida_proteccion_de_env(tmp_path: Path):
    # Sin .gitignore -> FAIL
    r_missing = verificar_gitignore_env(tmp_path)
    assert r_missing.status == "FAIL"

    # Con .gitignore sin .env -> FAIL
    (tmp_path / ".gitignore").write_text("__pycache__/\n*.pyc\n", encoding="utf-8")
    r_unprotected = verificar_gitignore_env(tmp_path)
    assert r_unprotected.status == "FAIL"

    # Con .env en .gitignore -> PASS
    (tmp_path / ".gitignore").write_text("__pycache__/\n.env\n", encoding="utf-8")
    r_ok = verificar_gitignore_env(tmp_path)
    assert r_ok.status == "PASS"


@pytest.mark.asyncio
async def test_auditoria_completa_pasa_con_entorno_valido(tmp_path: Path):
    (tmp_path / ".gitignore").write_text(".env\n", encoding="utf-8")
    env_completo = {k: "configured" for k in REQUIRED_ENV_VARS}
    env_completo["REDIS_URL"] = "redis://localhost:6379/0"
    env_completo["DATABASE_URL"] = "postgresql://user:pass@localhost/openclaw"
    env_completo["OTEL_EXPORTER_OTLP_ENDPOINT"] = "http://localhost:4318"
    env_completo["OPENCLAW_EXECUTION_MODE"] = "sandbox"

    report = await ejecutar_auditoria(repo_root=tmp_path, env=env_completo)
    por_nombre = {c["name"]: c for c in report["checks"]}

    assert por_nombre["env.required"]["status"] == "PASS"
    assert por_nombre["env.recommended"]["status"] == "PASS"
    assert por_nombre["repo.gitignore_env"]["status"] == "PASS"
    assert por_nombre["security.execution_mode"]["status"] == "PASS"
