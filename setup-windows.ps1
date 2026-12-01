[CmdletBinding()]
param(
    [string]$Python,
    [string]$EnvironmentPath = '.venv',
    [switch]$SkipGpuCheck
)

$ErrorActionPreference = 'Stop'

function Invoke-Checked {
    param([string]$Executable, [string[]]$Arguments, [string]$Step)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Step failed (exit code $LASTEXITCODE)." }
}

function Invoke-PythonProbe {
    param([string]$Executable, [string[]]$Arguments, [string]$Code, [string]$Step)
    $Code | & $Executable @Arguments -
    if ($LASTEXITCODE -ne 0) { throw "$Step failed (exit code $LASTEXITCODE)." }
}

if ($env:OS -ne 'Windows_NT') { throw 'This installer requires Windows x64.' }

Push-Location -LiteralPath $PSScriptRoot
try {
    $baseArgs = @()
    if (-not $Python) {
        if (Get-Command py.exe -ErrorAction SilentlyContinue) {
            $Python = 'py.exe'
            $baseArgs = @('-3.10')
        } else {
            $Python = 'python.exe'
        }
    }
    if (-not (Get-Command $Python -ErrorAction SilentlyContinue)) {
        throw 'Install 64-bit CPython 3.10 or pass its executable with -Python.'
    }
    $pythonProbe = @'
import platform
import struct
import sys

if (sys.version_info[:2] != (3, 10)
        or platform.python_implementation() != "CPython"
        or platform.machine().upper() not in ("AMD64", "X86_64")
        or struct.calcsize("P") != 8):
    raise SystemExit("DISpy requires Windows x64 CPython 3.10.")
'@
    Invoke-PythonProbe $Python ($baseArgs + @('-I')) $pythonProbe 'Python preflight'

    if (-not $SkipGpuCheck) {
        $toolkitHelp = 'CUDA Toolkit 12.8 download: https://developer.nvidia.com/cuda-12-8-0-download-archive'
        $smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
        if (-not $smi) { throw 'NVIDIA driver tools not found. Install a driver that supports your GPU and CUDA 12.8.' }
        Invoke-Checked $smi.Source @('--query-gpu=name,driver_version', '--format=csv,noheader') 'NVIDIA GPU/driver check'

        $nvcc = if ($env:CUDA_PATH) {
            Join-Path $env:CUDA_PATH 'bin/nvcc.exe'
        } else {
            (Get-Command nvcc.exe -ErrorAction SilentlyContinue).Source
        }
        if (-not $nvcc -or -not (Test-Path -LiteralPath $nvcc -PathType Leaf)) {
            throw "CUDA Toolkit not found. Install it, open a new PowerShell, and check CUDA_PATH. $toolkitHelp"
        }
        $toolkitVersion = & $nvcc --version
        if ($LASTEXITCODE -ne 0 -or ($toolkitVersion -join ' ') -notmatch 'release\s+12\.8\s*,') {
            throw "This install profile requires CUDA Toolkit 12.8. Check CUDA_PATH and nvcc --version. $toolkitHelp"
        }
        Write-Host 'CUDA Toolkit 12.8 detected.'
    } else {
        Write-Warning 'GPU checks skipped. This verifies installation and CPU regressions only; it is not a CPU-only install.'
    }

    if (Test-Path -LiteralPath $EnvironmentPath) {
        throw 'The environment path already exists. Choose an unused path with -EnvironmentPath.'
    }
    $environment = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($EnvironmentPath)
    Invoke-Checked $Python ($baseArgs + @('-I', '-m', 'venv', $environment)) 'Virtual environment creation'
    $venvPython = Join-Path $environment 'Scripts/python.exe'
    Invoke-Checked $venvPython @('-I', '-m', 'pip', 'install', '--disable-pip-version-check', 'pip==26.3') 'pip installation'
    Invoke-Checked $venvPython @('-I', '-m', 'pip', 'install', '-r', 'requirements.txt') 'Dependency installation'
    Invoke-Checked $venvPython @('-I', '-m', 'pip', 'check') 'Dependency check'

    if (-not $SkipGpuCheck) {
        $gpuProbe = @'
import cupy as cp
import torch
from numba import cuda

if torch.version.cuda != "12.8" or not torch.cuda.is_available() or not cuda.is_available():
    raise SystemExit("PyTorch CUDA 12.8 or Numba CUDA is unavailable. Check GPU and driver compatibility.")
print("PyTorch device:", torch.cuda.get_device_name())
if (torch.ones(2, device="cuda") + 1).sum().item() != 4 or cp.asarray([1, 2]).get().tolist() != [1, 2]:
    raise SystemExit("CUDA smoke check returned an unexpected value.")
'@
        Invoke-PythonProbe $venvPython @('-I', '-u') $gpuProbe 'CUDA runtime check'
    }

    $oldQt = [Environment]::GetEnvironmentVariable('QT_QPA_PLATFORM', 'Process')
    $oldCache = [Environment]::GetEnvironmentVariable('NUMBA_CACHE_DIR', 'Process')
    try {
        $env:QT_QPA_PLATFORM = 'offscreen'
        if (-not $oldCache) { $env:NUMBA_CACHE_DIR = Join-Path $environment 'numba-cache' }
        Invoke-Checked $venvPython @('-s', '-m', 'unittest', '-v', 'test_h5_auto', 'test_gui_input', 'test_dispersion_params', 'test_dispersion_centerline', 'test_dispersion_methods') 'DISpy regression tests'
    } finally {
        [Environment]::SetEnvironmentVariable('QT_QPA_PLATFORM', $oldQt, 'Process')
        [Environment]::SetEnvironmentVariable('NUMBA_CACHE_DIR', $oldCache, 'Process')
    }
    Write-Host "Setup passed. Run DISpy with: & '$venvPython' main.py"
} finally {
    Pop-Location
}
