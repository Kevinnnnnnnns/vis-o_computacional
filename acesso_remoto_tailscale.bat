@echo off
setlocal

where tailscale >nul 2>nul
if %errorlevel%==0 set "TS_CMD=tailscale"
if not defined TS_CMD if exist "%ProgramFiles%\Tailscale IPN\tailscale.exe" set "TS_CMD=%ProgramFiles%\Tailscale IPN\tailscale.exe"
if not defined TS_CMD if exist "%ProgramFiles(x86)%\Tailscale IPN\tailscale.exe" set "TS_CMD=%ProgramFiles(x86)%\Tailscale IPN\tailscale.exe"

if not defined TS_CMD (
    echo Tailscale nao encontrado. Instale-o em https://tailscale.com/download
    pause
    exit /b 1
)

echo Publicando o dashboard somente na sua rede privada Tailscale...
call "%TS_CMD%" serve --bg 8501
if errorlevel 1 (
    echo Nao foi possivel iniciar o Tailscale Serve. Confira se o Tailscale esta conectado e se HTTPS foi habilitado no tailnet.
    pause
    exit /b 1
)

echo.
echo Endereco e status do acesso remoto:
call "%TS_CMD%" serve status
echo.
echo Para remover o acesso, execute: tailscale serve reset
pause
