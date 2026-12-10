"""Script unificado de inicialização do sistema SMARTVISION QC.

Verifica dependências, inicializa diretórios, banco SQLite, dataset.yaml,
exibe diagnóstico rápido de portas COM/modelo IA e inicia o dashboard Streamlit.
"""

from __future__ import annotations

import argparse
import importlib
import os
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

REQUIRED_MODULES = [
    ("cv2", "opencv-python"),
    ("torch", "torch"),
    ("ultralytics", "ultralytics"),
    ("serial", "pyserial"),
    ("streamlit", "streamlit"),
    ("plotly", "plotly"),
    ("pandas", "pandas"),
    ("reportlab", "reportlab"),
    ("yaml", "PyYAML"),
]


def check_dependencies(auto_install: bool = False) -> bool:
    """Verifica se todas as bibliotecas necessárias estão instaladas."""
    missing: list[str] = []
    for mod_name, pkg_name in REQUIRED_MODULES:
        try:
            importlib.import_module(mod_name)
        except ImportError:
            missing.append(pkg_name)

    if not missing:
        return True

    print(f"[AVISO] Dependências ausentes: {', '.join(missing)}")
    if auto_install:
        req_file = BASE_DIR / "requirements.txt"
        print("[INFO] Instalando dependências a partir de requirements.txt...")
        res = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", str(req_file)],
            cwd=str(BASE_DIR),
        )
        return res.returncode == 0

    print("[ERRO] Execute: pip install -r requirements.txt")
    return False


def initialize_system() -> dict[str, str]:
    """Garante diretórios, configurações, banco SQLite e dataset.yaml prontos."""
    from backend.ai.dataset_manager import generate_dataset_yaml
    from backend.ai.model_manager import get_active_model
    from backend.camera.serial_receiver import list_serial_ports
    from backend.database.database import InspectionDatabase
    from config import APP_NAME, APP_VERSION, ensure_directories, load_qc_settings

    ensure_directories()
    load_qc_settings()
    generate_dataset_yaml()
    db = InspectionDatabase()
    kpis = db.get_dashboard_kpis(include_demo=True)
    active_model = get_active_model()
    ports = list_serial_ports()

    port_summary = (
        ", ".join(p["device"] for p in ports) if ports else "Nenhuma porta COM detectada"
    )
    model_summary = (
        f"{active_model['version']} ({active_model['weights_path']})"
        if active_model
        else "Nenhum modelo treinado ativo (use Treinamento & IA ou Modo Demo)"
    )

    return {
        "app": f"{APP_NAME} v{APP_VERSION}",
        "ports": port_summary,
        "model": model_summary,
        "inspections": str(kpis["total"]),
    }


def _enable_windows_ansi() -> None:
    """Ativa suporte ANSI no CMD do Windows para evitar caracteres [34m/[0m."""
    if os.name != "nt":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_ulong()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        pass


def _open_browser_when_ready(port: int, timeout_sec: float = 25.0) -> None:
    """Aguarda a porta HTTP subir e abre o navegador padrão automaticamente."""
    deadline = time.monotonic() + timeout_sec
    url = f"http://localhost:{port}"
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.4):
                webbrowser.open(url)
                return
        except OSError:
            time.sleep(0.35)


def main() -> int:
    _enable_windows_ansi()
    parser = argparse.ArgumentParser(description="Inicializador SMARTVISION QC")
    parser.add_argument("--port", type=int, default=8501, help="Porta HTTP do dashboard (padrão: 8501)")
    parser.add_argument("--headless", action="store_true", help="Não abrir navegador automaticamente")
    parser.add_argument("--install-deps", action="store_true", help="Instalar dependências faltantes automaticamente")
    parser.add_argument("--check-only", action="store_true", help="Apenas validar ambiente e inicializar banco sem abrir o servidor")
    args = parser.parse_args()

    print("=" * 64)
    print("  SMARTVISION QC - Inicializador da Estação Industrial")
    print("=" * 64)

    if not check_dependencies(auto_install=args.install_deps):
        return 1

    info = initialize_system()
    print(f"Sistema      : {info['app']}")
    print(f"Diretório    : {BASE_DIR}")
    print(f"Portas COM   : {info['ports']}")
    print(f"Modelo IA    : {info['model']}")
    print(f"Histórico DB : {info['inspections']} inspeção(ões) registrada(s)")
    print("-" * 64)

    if args.check_only:
        print("Verificação concluída com sucesso (--check-only).")
        return 0

    app_path = BASE_DIR / "dashboard" / "app.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(args.port),
        "--server.address",
        "127.0.0.1",
        "--server.headless",
        "true",
    ]

    print(f"Iniciando dashboard em: http://localhost:{args.port}")
    print("Pressione Ctrl+C para encerrar a estação.")
    print("=" * 64)

    env = os.environ.copy()
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"

    if not args.headless:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(args.port,),
            daemon=True,
        ).start()

    try:
        proc = subprocess.run(cmd, cwd=str(BASE_DIR), env=env)
        return proc.returncode
    except KeyboardInterrupt:
        print("\nEstação SMARTVISION QC encerrada pelo operador.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
