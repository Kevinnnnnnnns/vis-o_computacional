"""Página de consulta ao histórico de inspeções e exportação de relatórios."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from backend.reports.report_generator import export_inspections_csv
from config import STATUS_APPROVED, STATUS_INDETERMINATE, STATUS_REJECTED, load_qc_settings
from dashboard.components.state_manager import get_database, get_detector, get_serial_client
from dashboard.components.ui_components import render_inspection_viewer, render_station_header

settings = load_qc_settings()
render_station_header("Histórico de inspeções", get_serial_client(), get_detector(), settings)
db = get_database()

with st.container(border=True):
    f1, f2, f3, f4, f5 = st.columns([1.1, 1.1, 1.2, 1.6, 0.9], vertical_alignment="bottom")
    with f1:
        start_dt = st.date_input("Data inicial", value=date.today() - timedelta(days=30))
    with f2:
        end_dt = st.date_input("Data final", value=date.today())
    with f3:
        status_filter = st.selectbox(
            "Resultado",
            ["TODOS", STATUS_APPROVED, STATUS_REJECTED, STATUS_INDETERMINATE],
        )
    with f4:
        search_id = st.text_input("Nº da inspeção", placeholder="Ex: INSP-2026...")
    with f5:
        include_demo = st.toggle("Incluir demo", value=True)

records = db.get_inspections(
    start_date=start_dt.strftime("%Y-%m-%d"),
    end_date=end_dt.strftime("%Y-%m-%d"),
    status=status_filter,
    search_id=search_id,
    include_demo=include_demo,
    limit=500,
)

with st.container(horizontal=True, vertical_alignment="center"):
    st.caption(f"{len(records)} inspeção(ões) encontrada(s)")
    with st.container(horizontal=True, horizontal_alignment="right", width="content"):
        csv_bytes = export_inspections_csv(records)
        st.download_button(
            "Exportar CSV",
            icon=":material/download:",
            data=csv_bytes,
            file_name=f"smartvision_historico_{date.today().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            disabled=len(records) == 0,
        )

if not records:
    st.caption("Nenhuma inspeção registrada com os filtros atuais.")
else:
    table_rows = [
        {
            "ID Inspeção": r["inspection_id"],
            "Data/Horário": r["timestamp"],
            "Resultado": r["overall_status"],
            "Defeitos": r["defect_count"],
            "Tipos de defeitos": ", ".join(r["defect_types"]) or "-",
            "Confiança máx. (%)": round(float(r["max_confidence"]) * 100.0, 1),
            "Tempo (ms)": round(float(r["processing_time_ms"]), 1),
            "Modelo": r["model_version"],
            "Origem": r["source"],
        }
        for r in records
    ]

    st.dataframe(
        pd.DataFrame(table_rows),
        width="stretch",
        hide_index=True,
        alt="Histórico de inspeções industriais",
    )

    st.subheader("Detalhes e relatório individual", anchor=False)
    selected_id = st.selectbox(
        "Selecionar inspeção",
        options=[r["inspection_id"] for r in records],
    )
    selected_record = db.get_inspection_by_id(selected_id)
    if selected_record:
        render_inspection_viewer(selected_record, key_prefix=f"hist_{selected_id}")
