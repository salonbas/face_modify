param(
    [ValidateSet("Menu", "Local", "Live")]
    [string]$Mode = "Menu",
    [string]$Detector,
    [string]$SerialPort,
    [string]$ResearchRoot,
    [ValidateRange(1024, 65535)]
    [int]$HttpPort = 8765,
    [string]$Python,
    [switch]$InstallDependencies
)

$ErrorActionPreference = "Stop"
$BoothRoot = $PSScriptRoot
$BoardProject = Join-Path (Split-Path $BoothRoot) "esp32s3-v2-dev100"
$VenvPython = Join-Path $BoothRoot ".venv\Scripts\python.exe"

try {
    if ($Mode -eq "Menu") {
        Write-Host "1  Live camera and computer models"
        Write-Host "2  Live camera, computer models, and ESP32-S3"
        $Choice = Read-Host "Choose 1 or 2"
        switch ($Choice) {
            "1" { $Mode = "Local" }
            "2" { $Mode = "Live" }
            default { throw "Choose 1 or 2 when starting the booth." }
        }
    }

    if ($Mode -eq "Live") {
        if ($ResearchRoot -and -not $Detector) {
            $Detector = Join-Path $ResearchRoot "models\insightface\buffalo_sc\det_500m.onnx"
        }
        if (-not $Detector) { $Detector = (Read-Host "Path to det_500m.onnx").Trim().Trim('"') }
        if (-not $Detector) { throw "Pass the path to det_500m.onnx." }
        $Detector = (Resolve-Path -LiteralPath $Detector).Path
    }

    $PythonArgs = @()
    if (-not $Python) {
        if (Test-Path -LiteralPath $VenvPython) {
            $Python = $VenvPython
        } else {
            $Python = (Get-Command py.exe -ErrorAction Stop).Source
            $PythonArgs = @("-3.13")
        }
    }

    if ($Mode -eq "Live" -and $InstallDependencies) {
        if (-not (Test-Path -LiteralPath $VenvPython) -and $PythonArgs.Count -gt 0) {
            & $Python @PythonArgs -m venv (Join-Path $BoothRoot ".venv")
            if ($LASTEXITCODE -ne 0) { throw "Could not create the Python environment." }
            $Python = $VenvPython
            $PythonArgs = @()
        }
        $Requirements = Join-Path $BoardProject "requirements.txt"
        & $Python @PythonArgs -m pip install -r $Requirements
        if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed. See README.md for the existing environment option." }
    }

    $BoothArgs = @((Join-Path $BoothRoot "server.py"), "--port", $HttpPort)
    if ($ResearchRoot) { $BoothArgs += @("--research-root", $ResearchRoot) }
    if ($Mode -eq "Live") {
        $BoothArgs += @("--detector", $Detector)
        if ($SerialPort) { $BoothArgs += @("--serial-port", $SerialPort) }
    }
    Write-Host "Open http://127.0.0.1:$HttpPort/ in Edge or Chrome when it is ready."
    Write-Host "Keep this window open. Ctrl+C closes the booth."
    & $Python @PythonArgs -B @BoothArgs
    exit $LASTEXITCODE
} catch {
    Write-Error -Message $_.Exception.Message -ErrorAction Continue
    exit 1
}
