param(
    [ValidateSet("cuda", "cpu")]
    [string]$Variant = "cuda",
    [string]$Version = "0.1.0",
    [switch]$SkipInstaller
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

try {
    $env:LOCAL_TRANSCRIBER_VARIANT = $Variant

    $pyinstaller = Join-Path $RepoRoot ".venv\Scripts\pyinstaller.exe"
    if (-not (Test-Path $pyinstaller)) {
        throw "PyInstaller not found at $pyinstaller. Run: uv sync --python 3.11 --group build"
    }

    Write-Host "Building PyInstaller bundle ($Variant)..."
    & $pyinstaller (Join-Path $PSScriptRoot "local_transcriber.spec") --noconfirm --clean
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed with exit code $LASTEXITCODE"
    }

    $exePath = Join-Path $RepoRoot "dist\LocalTranscriber\LocalTranscriber.exe"
    if (-not (Test-Path $exePath)) {
        throw "Expected bundle executable not found at $exePath"
    }

    Write-Host "Running frozen executable smoke test..."
    $prevQpa = $env:QT_QPA_PLATFORM
    $env:QT_QPA_PLATFORM = "offscreen"
    try {
        & $exePath --smoke-test
        if ($LASTEXITCODE -ne 0) {
            throw "Frozen smoke test failed with exit code $LASTEXITCODE"
        }
    } finally {
        $env:QT_QPA_PLATFORM = $prevQpa
    }

    if (-not $SkipInstaller) {
        $iscc = Get-Command iscc -ErrorAction SilentlyContinue
        if (-not $iscc) {
            $defaultIscc = "C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
            if (Test-Path $defaultIscc) {
                $iscc = Get-Item $defaultIscc
            }
        }
        if ($iscc) {
            $variantTag = $Variant.ToUpper()
            Write-Host "Building Inno Setup installer ($variantTag)..."
            & $iscc "/DMyAppVersion=$Version" "/DMyVariant=$variantTag" (Join-Path $PSScriptRoot "installer.iss")
            if ($LASTEXITCODE -ne 0) {
                throw "ISCC failed with exit code $LASTEXITCODE"
            }
        } else {
            Write-Warning "Inno Setup (iscc) not found; skipping .exe installer compilation."
        }
    }
} finally {
    Pop-Location
}
