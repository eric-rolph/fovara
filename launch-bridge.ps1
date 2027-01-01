param(
  [int]$Port = 8765,
  [switch]$NoOpen
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
  $Py = "python"
}

Write-Host ""
Write-Host "  Fovara Local Workstation Bridge" -ForegroundColor Yellow
Write-Host "  Listening on: http://127.0.0.1:$Port" -ForegroundColor Cyan
Write-Host "  Hosted UI:    https://fovara.ericrolph.workers.dev (click 'Local' in topbar)" -ForegroundColor Green
Write-Host ""

$ArgsList = @("-m", "fovara", "serve", "--host", "127.0.0.1", "--port", "$Port")
if (-not $NoOpen) {
  $ArgsList += "--open"
}
& $Py @ArgsList
