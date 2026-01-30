@echo off
REM Batch script to set up CuPy for CUDA 12.1
REM Run this to install CuPy and set environment variables

echo ========================================
echo   CuPy GPU Setup for CUDA 12.1
echo ========================================
echo.

REM Step 1: Install CuPy
echo Step 1: Installing cupy-cuda12x...
pip install -U cupy-cuda12x
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Failed to install cupy-cuda12x
    pause
    exit /b 1
)
echo [OK] CuPy installed successfully
echo.

REM Step 2: Set CUDA_PATH for current session
echo Step 2: Setting CUDA_PATH for current session...
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1"

if not exist "%CUDA_PATH%" (
    echo WARNING: CUDA not found at %CUDA_PATH%
    echo Checking alternate locations...

    if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4" (
        set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4"
        echo Found CUDA at: %CUDA_PATH%
    ) else if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0" (
        set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0"
        echo Found CUDA at: %CUDA_PATH%
    ) else (
        echo ERROR: Could not find CUDA installation
        pause
        exit /b 1
    )
)

echo [OK] CUDA found at: %CUDA_PATH%
set "PATH=%PATH%;%CUDA_PATH%\bin;%CUDA_PATH%\libnvvp"
echo [OK] Environment variables set for current session
echo.

REM Step 3: Set persistent environment variables
echo Step 3: Setting persistent environment variables...
echo NOTE: You may need to run this script as Administrator for system-wide changes
echo.

setx CUDA_PATH "%CUDA_PATH%"
if %ERRORLEVEL% EQU 0 (
    echo [OK] CUDA_PATH set persistently
) else (
    echo WARNING: Failed to set CUDA_PATH persistently
)

REM Add to PATH (user level)
for /f "tokens=2*" %%a in ('reg query HKCU\Environment /v PATH 2^>nul') do set "USER_PATH=%%b"
if not defined USER_PATH set "USER_PATH=%PATH%"

REM Check if CUDA is already in PATH
echo %USER_PATH% | findstr /C:"%CUDA_PATH%" >nul
if %ERRORLEVEL% NEQ 0 (
    setx PATH "%USER_PATH%;%CUDA_PATH%\bin;%CUDA_PATH%\libnvvp"
    if %ERRORLEVEL% EQU 0 (
        echo [OK] CUDA paths added to user PATH
    ) else (
        echo WARNING: Failed to update PATH persistently
    )
) else (
    echo [OK] CUDA paths already in user PATH
)
echo.

REM Step 4: Verify installation
echo Step 4: Verifying CuPy installation...
python -c "import cupy as cp; print('[OK] CuPy import successful'); print('[OK] Device count:', cp.cuda.runtime.getDeviceCount()); print('[OK] CuPy verification complete')"
if %ERRORLEVEL% EQU 0 (
    echo.
    echo ========================================
    echo   Setup Complete!
    echo ========================================
    echo.
    echo CuPy is now configured to use your NVIDIA GPU.
    echo.
    echo NOTE: You may need to restart your terminal or IDE
    echo for the environment variables to take full effect.
    echo.
    echo Run: python verify_gpu_setup.py
    echo to perform a full verification check.
) else (
    echo.
    echo ========================================
    echo   Setup Failed
    echo ========================================
    echo.
    echo Please check the error messages above and:
    echo 1. Verify CUDA 12.1 is installed
    echo 2. Check that your GPU drivers are up to date
    echo 3. Ensure you have an NVIDIA GPU
)

echo.
pause
