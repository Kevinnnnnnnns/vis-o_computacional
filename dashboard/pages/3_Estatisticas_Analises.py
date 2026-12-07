"""Página de estatísticas, tendências de qualidade e ranking de defeitos."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import INDUSTRIAL_COLORS, load_qc_settings
from dashboard.components.state_manager import get_database, get_detector, get_serial_client
from dashboard.components.ui_components import render_kpi_cards, render_station_header

settings = load_qc_settings()
render_station_header("Estatísticas e análises", get_serial_client(), get_detector(), settings)
db = get_database()

with st.container(horizontal=True, vertical_alignment="bottom"):
    start_dt = st.date_input("Início do período", value=date.today() - timedelta(days=30), key="st_start")
    end_dt = st.date_input("Fim do período", value=date.today(), key="st_end")
    include_demo = st.toggle("Incluir registros demo", value=True, key="st_demo")

kpis = db.get_dashboard_kpis(include_demo=include_demo)
render_kpi_cards(kpis)

stats = db.get_defect_statistics(
    start_date=start_dt.strftime("%Y-%m-%d"),
    end_date=end_dt.strftime("%Y-%m-%d"),
    include_demo=include_demo,
)

ranking = stats["defect_ranking"]
timeline = stats["timeline"]

plotly_layout = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=16, r=16, t=38, b=16),
)

row1_a, row1_b = st.columns(2, gap="medium")

with row1_a:
    with st.container(border=True):
        st.markdown("**Aprovadas vs. reprovadas**")
        if kpis["total"] > 0:
            fig_status = px.pie(
                names=["Aprovadas", "Reprovadas", "Indeterminadas"],
                values=[kpis["approved"], kpis["rejected"], kpis["indeterminate"]],
                hole=0.6,
                color=["Aprovadas", "Reprovadas", "Indeterminadas"],
                color_discrete_map={
                    "Aprovadas": INDUSTRIAL_COLORS["approved"],
                    "Reprovadas": INDUSTRIAL_COLORS["rejected"],
                    "Indeterminadas": INDUSTRIAL_COLORS["indeterminate"],
                },
            )
            fig_status.update_layout(**plotly_layout)
            st.plotly_chart(fig_status, width="stretch")
        else:
            st.caption("Sem inspeções registradas no período.")

with row1_b:
    with st.container(border=True):
        st.markdown("**Ranking dos defeitos mais encontrados**")
        if ranking:
            df_rank = pd.DataFrame(ranking)
            fig_def = px.bar(
                df_rank,
                x="count",
                y="display_label",
                orientation="h",
                text="count",
                color="avg_confidence",
                color_continuous_scale="Blues",
                labels={"count": "Ocorrências", "display_label": "Defeito", "avg_confidence": "Conf. (%)"},
            )
            fig_def.update_layout(**plotly_layout, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_def, width="stretch")
        else:
            st.caption("Nenhum defeito localizado registrado no período.")

row2_a, row2_b = st.columns(2, gap="medium")

with row2_a:
    with st.container(border=True):
        st.markdown("**Evolução da qualidade ao longo do tempo**")
        if timeline:
            df_tl = pd.DataFrame(timeline)
            fig_evol = go.Figure()
            fig_evol.add_bar(name="Aprovadas", x=df_tl["day"], y=df_tl["approved"], marker_color=INDUSTRIAL_COLORS["approved"])
            fig_evol.add_bar(name="Reprovadas", x=df_tl["day"], y=df_tl["rejected"], marker_color=INDUSTRIAL_COLORS["rejected"])
            fig_evol.add_scatter(
                name="% Aprovação",
                x=df_tl["day"],
                y=df_tl["approval_rate"],
                yaxis="y2",
                mode="lines+markers",
                line=dict(color=INDUSTRIAL_COLORS["accent_cyan"], width=2.5),
            )
            fig_evol.update_layout(
                **plotly_layout,
                barmode="stack",
                yaxis=dict(title="Peças"),
                yaxis2=dict(title="Aprovação (%)", overlaying="y", side="right", range=[0, 105]),
            )
            st.plotly_chart(fig_evol, width="stretch")
        else:
            st.caption("Sem série histórica diária no período.")

with row2_b:
    with st.container(border=True):
        st.markdown("**Tempo médio de inspeção (ms)**")
        if timeline:
            df_tl = pd.DataFrame(timeline)
            fig_time = px.area(
                df_tl,
                x="day",
                y="avg_time_ms",
                markers=True,
                labels={"day": "Data", "avg_time_ms": "Tempo médio (ms)"},
            )
            fig_time.update_traces(line_color=INDUSTRIAL_COLORS["accent_cyan"])
            fig_time.update_layout(**plotly_layout)
            st.plotly_chart(fig_time, width="stretch")
        else:
            st.caption("Sem dados de tempo médio no período.")

if ranking:
    with st.container(border=True):
        st.markdown("**Consolidado por tipo de defeito**")
        df_table = pd.DataFrame(ranking)
        df_table.columns = ["Classe", "Etiqueta", "Quantidade", "Confiança média (%)"]
        st.dataframe(
            df_table,
            width="stretch",
            hide_index=True,
            alt="Ranking consolidado de defeitos",
        )
