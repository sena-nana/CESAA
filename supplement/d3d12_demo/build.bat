@echo off
setlocal
REM Build script for the standalone CESAA Direct3D 12 + SM 6.6 HLSL verification host.
REM Output binaries are placed in %TEMP%\cesaa_d3d12_build so the source tree stays clean.

set OUT_DIR=%~1
if "%OUT_DIR%"=="" set OUT_DIR=%TEMP%\cesaa_d3d12_build
if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"

where cl.exe >nul 2>&1
if errorlevel 1 (
    echo [INFO] Initializing Visual Studio Build Tools x64 environment...
    for %%V in (2022 2019) do (
        for %%E in (Community Professional Enterprise BuildTools) do (
            if exist "C:\Program Files\Microsoft Visual Studio\%%V\%%E\VC\Auxiliary\Build\vcvars64.bat" (
                call "C:\Program Files\Microsoft Visual Studio\%%V\%%E\VC\Auxiliary\Build\vcvars64.bat" >nul
                goto :have_vc
            )
            if exist "C:\Program Files (x86)\Microsoft Visual Studio\%%V\%%E\VC\Auxiliary\Build\vcvars64.bat" (
                call "C:\Program Files (x86)\Microsoft Visual Studio\%%V\%%E\VC\Auxiliary\Build\vcvars64.bat" >nul
                goto :have_vc
            )
        )
    )
    echo [ERROR] Could not locate vcvars64.bat. Run from an x64 Native Tools Command Prompt.
    exit /b 1
)
:have_vc

cl.exe /nologo /std:c++17 /O2 /EHsc /W3 ^
    /Fo"%OUT_DIR%\main.obj" /Fe"%OUT_DIR%\cesaa_d3d12_demo.exe" ^
    "%~dp0main.cpp" ^
    d3d12.lib dxgi.lib dxcompiler.lib
if errorlevel 1 exit /b 1

echo [OK] Built %OUT_DIR%\cesaa_d3d12_demo.exe
"%OUT_DIR%\cesaa_d3d12_demo.exe" "%~dp0..\shaders"
exit /b %errorlevel%
