param(
  [string]$Workspace = ""
)

$ErrorActionPreference = "Stop"
$Source = Split-Path -Parent $MyInvocation.MyCommand.Path

if ([string]::IsNullOrWhiteSpace($Workspace)) {
  $Workspace = Join-Path $HOME ".openclaw\workspace"
}

$Target = Join-Path $Workspace "skills\section8-real-estate-negotiator"
New-Item -ItemType Directory -Force -Path $Target | Out-Null
Copy-Item -Path (Join-Path $Source "*") -Destination $Target -Recurse -Force

Write-Host ""
Write-Host "Skill copiado a: $Target" -ForegroundColor Green
Write-Host "Verifica el workspace activo de OpenClaw si no aparece en la lista."
Write-Host ""
Write-Host "Ejecuta: openclaw skills list"
Write-Host "Luego inicia una sesión nueva o ejecuta: openclaw gateway restart"
