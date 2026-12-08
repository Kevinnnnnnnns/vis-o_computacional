"""Ponto de entrada principal do dashboard industrial SMARTVISION QC."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

from config import APP_NAME, APP_VERSION
from dashboard.components.state_manager import get_database, get_detector, get_serial_client
from backend.integration.cnc_client import start_cnc_worker

st.set_page_config(
    page_title=APP_NAME,
    page_icon=":material/center_focus_strong:",
    layout="wide",
    initial_sidebar_state="expanded",
)

LOGO_PATH = Path(__file__).resolve().parent / "assets" / "smartvision_logo.svg"
if LOGO_PATH.is_file():
    st.logo(str(LOGO_PATH))

pages = [
    st.Page(
        "pages/1_Estacao_Inspecao.py",
        title="Estação de inspeção",
        icon=":material/center_focus_strong:",
        default=True,
    ),
    st.Page(
        "pages/2_Historico_Inspecoes.py",
        title="Histórico de inspeções",
        icon=":material/history:",
    ),
    st.Page(
        "pages/3_Estatisticas_Analises.py",
        title="Estatísticas e análises",
        icon=":material/monitoring:",
    ),
    st.Page(
        "pages/4_Treinamento_IA.py",
        title="Treinamento e IA",
        icon=":material/model_training:",
    ),
    st.Page(
        "pages/5_Configuracoes_QC.py",
        title="Configurações e logs",
        icon=":material/tune:",
    ),
]

pg = st.navigation(pages)

# Serviço auxiliar em background. Só inicia se integração + URL + token estiverem configurados.
start_cnc_worker(get_database())

with st.sidebar:
    serial_client = get_serial_client()
    detector = get_detector()
    detector.ensure_active_model_loaded()

    with st.container(border=True):
        st.caption(f"Versão {APP_VERSION}")
        if serial_client.connected:
            st.badge(
                f"Serial {serial_client.port}",
                icon=":material/usb:",
                color="green",
            )
        else:
            st.badge("Serial offline", icon=":material/usb_off:", color="gray")

        if detector.is_model_loaded:
            st.badge(
                f"IA: {detector.loaded_version}",
                icon=":material/check_circle:",
                color="blue",
            )
        else:
            st.badge("IA sem pesos", icon=":material/pending:", color="orange")

pg.run()
