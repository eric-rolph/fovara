param(
    [int]$Port = 8765,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$PythonExe = if (Test-Path "$ScriptDir\.venv\Scripts\python.exe") {
    "$ScriptDir\.venv\Scripts\python.exe"
} elseif (Test-Path "C:\Python313\python.exe") {
    "C:\Python313\python.exe"
} else {
    "py"
}
$PyArgs = if ($PythonExe -eq "py") { @("-3.13", "-m", "fovara", "serve", "--port", "$Port") } else { @("-m", "fovara", "serve", "--port", "$Port") }
if (-not $NoBrowser) {
    $PyArgs += "--open"
}

Write-Host "Starting Fovara on http://127.0.0.1:$Port ..."
& $PythonExe @PyArgs
