@echo off
:: ================================================================
:: build.bat — CS 3000 GPU Matrix Multiplication
:: Run this from a normal Command Prompt (not Developer Prompt).
::
:: Requires:  CUDA Toolkit 12.6 (installed)
::            Visual Studio 2022 Community (installed)
::
:: Target GPU: RTX 4060 — Ada Lovelace (sm_89)
:: ================================================================

:: Set up MSVC compiler environment (needed by nvcc on Windows)
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64

set ARCH=sm_89
set FLAGS=-arch=%ARCH% -O2 --use_fast_math -Xcompiler "/O2" -lineinfo
set TARGET=matrix_mul.exe
set SRC=matrix_mul.cu

echo.
echo  Building %TARGET%  ^(CUDA 12.6 / %ARCH%^)...
echo.

nvcc %FLAGS% -o %TARGET% %SRC%

if %ERRORLEVEL% == 0 (
    echo.
    echo  Build successful^^!
    echo  Run:  %TARGET%
    echo.
) else (
    echo.
    echo  Build FAILED.
    echo  Troubleshooting:
    echo    - Ensure nvcc is on PATH  ^(CUDA Toolkit installed^)
    echo    - For a different GPU, change ARCH:
    echo        sm_89  RTX 40xx  ^(CUDA 11.8+^)
    echo        sm_86  RTX 30xx  ^(CUDA 11.0+^)
    echo.
    exit /b 1
)
