#!/usr/bin/env bash
set -euo pipefail

SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="${1:-$HOME/.openclaw/workspace}"
TARGET="$WORKSPACE/skills/section8-real-estate-negotiator"

mkdir -p "$TARGET"
cp -R "$SOURCE_DIR/." "$TARGET/"
chmod -R u+rwX "$TARGET"

echo
echo "Skill copiado a: $TARGET"
echo "Verifica el workspace activo de OpenClaw si no aparece en la lista."
echo
echo "Ejecuta: openclaw skills list"
echo "Luego inicia una sesión nueva o ejecuta: openclaw gateway restart"
