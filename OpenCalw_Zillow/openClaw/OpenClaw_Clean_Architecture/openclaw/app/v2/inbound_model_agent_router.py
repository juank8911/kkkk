from pathlib import Path

BASE_DIR = Path("/app")
SKILLS_DIR = BASE_DIR / "skills" / "section8"

SKILL_MAP = {
    "sourcing": "section8-sourcing-triage",
    "due_diligence": "section8-due-diligence-hcv",
    "underwriting": "section8-deal-underwriting",
    "negotiation": "section8-negotiator-comms",
    "portfolio": "section8-portfolio-cascade",
}


def cargar_instrucciones_agente(etapa: str | None = None, incluir_referencia: bool = False) -> str:
    partes = [(BASE_DIR / "AGENTS.md").read_text(encoding="utf-8")]

    skill_folder = SKILL_MAP.get(etapa or "")
    if skill_folder:
        skill_path = SKILLS_DIR / skill_folder
        partes.append((skill_path / "SKILL.md").read_text(encoding="utf-8"))

        if incluir_referencia:
            refs_dir = skill_path / "references"
            if refs_dir.exists():
                for ref_file in sorted(refs_dir.glob("*.md")):
                    partes.append(ref_file.read_text(encoding="utf-8"))
    else:
        partes.append(
            "## Sub-skills disponibles (solicitar etapa específica)\n"
            "- sourcing: captura y cribado inicial de propiedades\n"
            "- due_diligence: legal, gravámenes, física y viabilidad PHA/HCV\n"
            "- underwriting: flujo conservador, DSCR, USDT/USD y bono solidario\n"
            "- negotiation: descubrimiento y borradores de oferta Seller Financing\n"
            "- portfolio: motor 10 viviendas, retiro USD 500/mes, 80/20 y cascada"
        )

    return "\n\n---\n\n".join(partes)
