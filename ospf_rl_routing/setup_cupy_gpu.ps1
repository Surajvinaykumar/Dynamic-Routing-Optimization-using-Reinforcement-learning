# PowerShell script to set up CuPy for CUDA 12.1
# Run this as Administrator for system-wide env vars, or as user for current user only

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  CuPy GPU Setup for CUDA 12.1" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Step 1: Install CuPy with CUDA 12.x support
Write-Host "Step 1: Installing cupy-cuda12x..." -ForegroundColor Yellow
pip install -U cupy-cuda12x
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Failed to install cupy-cuda12x" -ForegroundColor Red
    exit 1
}
Write-Host "[OK] CuPy installed successfully" -ForegroundColor Green
Write-Host ""

# Step 2: Set environment variables
Write-Host "Step 2: Setting CUDA environment variables..." -ForegroundColor Yellow
$CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1"

# Check if CUDA is installed at the expected path
if (-Not (Test-Path $CUDA_PATH)) {
    Write-Host "WARNING: CUDA not found at $CUDA_PATH" -ForegroundColor Red
    Write-Host "Please verify your CUDA installation path" -ForegroundColor Red
    Write-Host "Common locations:" -ForegroundColor Yellow
    Write-Host "  - C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1" -ForegroundColor Yellow
    Write-Host "  - C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4" -ForegroundColor Yellow

    # Try to find CUDA
    $possiblePaths = @(
        "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1",
        "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4",
        "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0"
    )

    foreach ($path in $possiblePaths) {
        if (Test-Path $path) {
            Write-Host "Found CUDA at: $path" -ForegroundColor Green
            $CUDA_PATH = $path
            break
        }
    }
}

# Set for current session
$env:CUDA_PATH = $CUDA_PATH
$cudaBin = Join-Path $CUDA_PATH "bin"
$cudaNvvp = Join-Path $CUDA_PATH "libnvvp"
$env:PATH = "$env:PATH;$cudaBin;$cudaNvvp"

Write-Host "Environment variables set for current session" -ForegroundColor Green
Write-Host "  CUDA_PATH = $CUDA_PATH" -ForegroundColor Gray
Write-Host ""

# Step 3: Set persistent user environment variables
Write-Host "Step 3: Setting persistent environment variables for current user..." -ForegroundColor Yellow
[Environment]::SetEnvironmentVariable("CUDA_PATH", $CUDA_PATH, "User")

# Update PATH
$currentPath = [Environment]::GetEnvironmentVariable("PATH", "User")
$binPath = "$CUDA_PATH\bin"
$nvvpPath = "$CUDA_PATH\libnvvp"

if ($currentPath -notlike "*$binPath*") {
    [Environment]::SetEnvironmentVariable("PATH", "$currentPath;$binPath;$nvvpPath", "User")
    Write-Host "[OK] Added CUDA paths to user PATH" -ForegroundColor Green
} else {
    Write-Host "[OK] CUDA paths already in user PATH" -ForegroundColor Green
}
Write-Host ""

# Step 4: Verify installation
Write-Host "Step 4: Verifying CuPy installation..." -ForegroundColor Yellow
Write-Host "Running verification test..." -ForegroundColor Gray

$verifyScript = @"
import cupy as cp
import sys

try:
    assert cp.is_available(), "CuPy not available"
    device_count = cp.cuda.runtime.getDeviceCount()
    assert device_count > 0, "No CUDA device visible to CuPy"

    print(f"[OK] CuPy is working correctly!")
    print(f"[OK] Device count: {device_count}")
    print(f"[OK] Device: {cp.cuda.Device().attributes['name'].decode()}")

    # Test memory pool
    mpool = cp.cuda.MemoryPool()
    cp.cuda.set_allocator(mpool.malloc)
    print(f"[OK] Memory pool configured")

    # Quick compute test
    a = cp.array([1, 2, 3])
    b = a * 2
    print(f"[OK] GPU computation test passed")

    sys.exit(0)
except Exception as e:
    print(f"[FAIL] ERROR: {str(e)}", file=sys.stderr)
    sys.exit(1)
"@

$verifyScript | python -
if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Green
    Write-Host "  Setup Complete!" -ForegroundColor Green
    Write-Host "========================================" -ForegroundColor Green
    Write-Host ""
    Write-Host "CuPy is now configured to use your NVIDIA GPU." -ForegroundColor Green
    Write-Host ""
    Write-Host "Note: You may need to restart your terminal or IDE" -ForegroundColor Yellow
    Write-Host "for the environment variables to take effect." -ForegroundColor Yellow
} else {
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Red
    Write-Host "  Setup Failed" -ForegroundColor Red
    Write-Host "========================================" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please check the error messages above and:" -ForegroundColor Red
    Write-Host "1. Verify CUDA 12.1 is installed" -ForegroundColor Red
    Write-Host "2. Check that your GPU drivers are up to date" -ForegroundColor Red
    Write-Host "3. Ensure you have an NVIDIA GPU" -ForegroundColor Red
    exit 1
}
