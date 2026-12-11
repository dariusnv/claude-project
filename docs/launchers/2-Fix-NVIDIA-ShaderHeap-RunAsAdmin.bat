@echo off
setlocal
title Larp - Step 2: Fix NVIDIA Shader Heap (Run as Administrator)
set "LARP_ROOT=%~dp0"
if "%LARP_ROOT:~-1%"=="\" set "LARP_ROOT=%LARP_ROOT:~0,-1%"

net session >nul 2>&1
if errorlevel 1 (
    echo ====================================================================
    echo  ERROR: Please right-click this file and choose:
    echo         "Run as administrator"
    echo ====================================================================
    echo.
    pause
    exit /b 1
)

echo ====================================================================
echo  STEP 2: Set NVIDIA Driver Shader Heap for larp.exe (prevents 0x887A0005)
echo ====================================================================
set "HEAP_MB=2048"

echo.
echo Applying NVIDIA profile (%HEAP_MB% MiB) to "%LARP_ROOT%\bin\larp.exe"...
"%LARP_ROOT%\bin\larp.exe" nv-profile --mb %HEAP_MB%
echo.
echo Verifying current status:
"%LARP_ROOT%\bin\larp.exe" nv-profile
echo.
echo Done! Now start 4-Play-SeriesX-Gamepad-Xbox.bat normally (NOT as administrator).
echo.
pause