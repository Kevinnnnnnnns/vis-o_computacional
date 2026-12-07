"""Componentes nativos e limpos de interface industrial para o SMARTVISION QC."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from backend.reports.report_generator import generate_inspection_pdf
from config import (
    STATUS_APPROVED,
    STATUS_INDETERMINATE,
    STATUS_REJECTED,
    QCSettings,
)


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def render_station_header(
    page_title: str,
    serial_client: Any,
    detector: Any,
    settings: QCSettings,
) -> None:
    """Renderiza cabeçalho enxuto com título da página e badges de estado."""
    detector.ensure_active_model_loaded()
    cam_status = serial_client.camera_status
    serial_ok = serial_client.connected
    cam_ready = bool(cam_status.get("camera_ready", False)) and serial_ok
    streaming = bool(cam_status.get("streaming", False)) and serial_ok
    ai_ok = detector.is_model_loaded

    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(gap=None):
            st.subheader(page_title, anchor=False)
            st.caption(
                f"{settings.station_name} · {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}"
            )

        with st.container(horizontal=True, horizontal_alignment="right", width="content"):
            if cam_ready:
                st.badge(
                    f"ESP32-CAM {cam_status.get('resolution', 'VGA')}",
                    icon=":material/photo_camera:",
                    color="green",
                )
            elif serial_ok:
                st.badge("ESP32 aguardando", icon=":material/photo_camera:", color="orange")
            else:
                st.badge("Câmera offline", icon=":material/videocam_off:", color="gray")

            if serial_ok:
                st.badge(
                    f"{serial_client.port} · {serial_client.baudrate}",
                    icon=":material/usb:",
                    color="green",
                )
            else:
                st.badge("Serial desconectada", icon=":material/usb_off:", color="gray")

            if ai_ok:
                st.badge(
                    f"Modelo {detector.loaded_version}",
                    icon=":material/verified:",
                    color="blue",
                )
            else:
                st.badge("Sem modelo treinado", icon=":material/model_training:", color="orange")

            if streaming:
                st.badge("Captura contínua", icon=":material/sensors:", color="green")


def render_kpi_cards(kpis: dict[str, Any]) -> None:
    """Exibe os 6 indicadores principais em grade responsiva nativa."""
    with st.grid(6, min_column_width=125, gap="small"):
        st.metric(
            "Inspecionadas",
            f"{kpis['total']}",
            icon=":material/inventory_2:",
            border=True,
            height="stretch",
        )
        st.metric(
            "Aprovadas",
            f"{kpis['approved']}",
            icon=":material/check_circle:",
            border=True,
            height="stretch",
        )
        st.metric(
            "Reprovadas",
            f"{kpis['rejected']}",
            icon=":material/cancel:",
            border=True,
            height="stretch",
        )
        st.metric(
            "Aprovação",
            f"{kpis['approval_rate']:.1f}%",
            icon=":material/verified:",
            border=True,
            height="stretch",
        )
        st.metric(
            "Reprovação",
            f"{kpis['rejection_rate']:.1f}%",
            icon=":material/report:",
            border=True,
            height="stretch",
        )
        st.metric(
            "Defeitos",
            f"{kpis['total_defects']}",
            delta=f"{kpis['avg_time_ms']:.0f} ms/peça" if kpis["total"] > 0 else None,
            delta_color="off",
            icon=":material/bug_report:",
            border=True,
            height="stretch",
        )


def _status_badge_style(status: str) -> tuple[str, str]:
    if status == STATUS_APPROVED:
        return "green", ":material/check_circle:"
    if status == STATUS_REJECTED:
        return "red", ":material/cancel:"
    return "orange", ":material/help:"


def render_inspection_viewer(inspection: dict[str, Any], key_prefix: str = "live") -> None:
    """Renderiza área principal da peça inspecionada com visual limpo e funcional."""
    status = inspection.get("overall_status", STATUS_INDETERMINATE)
    badge_color, badge_icon = _status_badge_style(status)

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container(gap=None):
                st.markdown(f"**Inspeção {inspection.get('inspection_id', '-')}**")
                st.caption(
                    f"{inspection.get('timestamp', '-')} · Origem: {inspection.get('source', '-')} · "
                    f"{inspection.get('decision_reason', '')}"
                )

            with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                if inspection.get("is_demo_mode"):
                    st.badge("Modo demo", icon=":material/science:", color="orange")
                st.badge(status, icon=badge_icon, color=badge_color)

        with st.container(horizontal=True, vertical_alignment="center"):
            view_mode = st.segmented_control(
                "Visualização",
                ["Lado a lado", "Analisada", "Original"],
                default="Lado a lado",
                required=True,
                label_visibility="collapsed",
                key=f"{key_prefix}_view_mode",
            )
            with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                if st.button(
                    "Gerar PDF",
                    icon=":material/picture_as_pdf:",
                    key=f"{key_prefix}_gen_pdf",
                ):
                    pdf_path = generate_inspection_pdf(inspection)
                    st.session_state[f"{key_prefix}_pdf_bytes"] = pdf_path.read_bytes()
                    st.session_state[f"{key_prefix}_pdf_name"] = pdf_path.name

                if st.session_state.get(f"{key_prefix}_pdf_bytes"):
                    st.download_button(
                        label="Baixar PDF",
                        icon=":material/download:",
                        data=st.session_state[f"{key_prefix}_pdf_bytes"],
                        file_name=st.session_state[f"{key_prefix}_pdf_name"],
                        mime="application/pdf",
                        type="primary",
                        key=f"{key_prefix}_dl_pdf",
                    )

        orig_path = inspection.get("original_image_path", "")
        anal_path = inspection.get("analyzed_image_path", "")

        def _show_image(path_str: str, caption: str) -> None:
            p = Path(path_str) if path_str else None
            if p and p.is_file():
                st.image(str(p), caption=caption, alt=caption, width="stretch")
            else:
                st.caption(f"{caption}: arquivo indisponível.")

        if view_mode == "Lado a lado":
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                _show_image(orig_path, "Original (captura)")
            with c2:
                _show_image(anal_path, "Analisada (marcações IA)")
        elif view_mode == "Analisada":
            _show_image(anal_path, "Analisada (marcações IA)")
        else:
            _show_image(orig_path, "Original (captura)")

        with st.grid(4, min_column_width=140, gap="small"):
            st.metric("Defeitos", inspection.get("defect_count", 0))
            st.metric("Confiança máx.", f"{float(inspection.get('max_confidence', 0.0)) * 100:.1f}%")
            st.metric("Tempo", f"{float(inspection.get('processing_time_ms', 0.0)):.1f} ms")
            st.metric("Modelo", inspection.get("model_version", "-"))

        detections = inspection.get("detections", [])
        if detections:
            rows = []
            for idx, det in enumerate(detections, start=1):
                x1, y1, x2, y2 = det.get("bbox_xyxy", [0, 0, 0, 0])
                rows.append(
                    {
                        "#": idx,
                        "Classe": det.get("class_name", "-"),
                        "Etiqueta": det.get("display_label", "-"),
                        "Confiança (%)": round(float(det.get("confidence", 0.0)) * 100.0, 1),
                        "Coordenadas": f"({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})",
                    }
                )
            st.dataframe(
                pd.DataFrame(rows),
                width="stretch",
                hide_index=True,
                column_config={
                    "Confiança (%)": st.column_config.ProgressColumn(
                        "Confiança (%)",
                        min_value=0,
                        max_value=100,
                        format="%.1f%%",
                    )
                },
                alt="Defeitos localizados na peça",
            )
