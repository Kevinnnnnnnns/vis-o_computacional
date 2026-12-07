@echo off
chcp 65001 >nul
title SMARTVISION QC - Estacao de Inspecao Industrial
cd /d "%~dp0"

echo ================================================================
echo   SMARTVISION QC - Iniciando Estacao de Controle de Qualidade
echo ================================================================

where python >nul 2>nul
if %errorlevel% equ 0 (
    set "PY_CMD=python"
) else (
    where py >nul 2>nul
    if %errorlevel% equ 0 (
        set "PY_CMD=py -3"
    ) else (
        echo [ERRO] Python nao encontrado no PATH do sistema.
        echo Instale o Python 3.10+ marcando "Add Python to PATH".
        pause
        exit /b 1
    )
)

%PY_CMD% start.py --install-deps %*
if %errorlevel% neq 0 (
    echo.
    echo [ERRO] Falha ao iniciar o SMARTVISION QC. Verifique as mensagens acima.
    pause
    exit /b %errorlevel%
)
