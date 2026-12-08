"""Página de configuração de critérios de qualidade, classes de defeitos e logs."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.ai.dataset_manager import generate_dataset_yaml
from backend.integration.cnc_client import CNCClient, get_cnc_config
from config import (
    LOGS_DIR,
    QCSettings,
    load_defect_classes,
    load_qc_settings,
    save_defect_classes,
    save_qc_settings,
)
from dashboard.components.state_manager import get_detector, get_serial_client
from dashboard.components.state_manager import get_database
from dashboard.components.ui_components import render_station_header

settings = load_qc_settings()
serial_client = get_serial_client()
detector = get_detector()

render_station_header("Configurações e logs", serial_client, detector, settings)

tab_qc, tab_cls, tab_diag = st.tabs(
    ["Critérios de qualidade", "Classes de defeitos", "Diagnóstico e logs"]
)

with tab_qc:
    classes = load_defect_classes()
    class_names = [c["name"] for c in classes]

    with st.form("qc_settings_form"):
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            station_name = st.text_input("Nome da estação", value=settings.station_name)
            operator_name = st.text_input("Supervisor / operador", value=settings.operator_name)
            conf_thr = st.slider(
                "Confiança mínima para confirmar defeito",
                min_value=0.10,
                max_value=0.95,
                value=float(settings.confidence_threshold),
                step=0.05,
            )
            indet_thr = st.slider(
                "Limiar mínimo para exibir zona suspeita",
                min_value=0.05,
                max_value=0.80,
                value=float(settings.indeterminate_threshold),
                step=0.05,
                help="Um valor menor mostra mais regiões candidatas, inclusive possíveis falsos positivos. Só defeitos acima do limiar de confiança são confirmados.",
            )
            iou_thr = st.slider(
                "IoU NMS (supressão de sobreposição)",
                min_value=0.10,
                max_value=0.90,
                value=float(settings.iou_threshold),
                step=0.05,
            )
            inference_imgsz = st.selectbox(
                "Resolução de inferência do YOLO",
                [640, 960, 1280],
                index=[640, 960, 1280].index(getattr(settings, "inference_imgsz", 960))
                if getattr(settings, "inference_imgsz", 960) in (640, 960, 1280)
                else 1,
                help="960 ou 1280 podem localizar detalhes pequenos melhor em fotos nítidas, com maior uso de CPU/GPU.",
            )
            max_defects = st.number_input(
                "Máximo de defeitos permitidos por peça (0 = tolerância zero)",
                min_value=0,
                max_value=20,
                value=int(settings.max_defects_allowed),
            )

        with c2:
            critical_classes = st.multiselect(
                "Defeitos críticos (reprovam imediatamente)",
                options=class_names,
                default=[c for c in settings.critical_classes if c in class_names],
            )
            enabled_classes = st.multiselect(
                "Classes ativas na inspeção",
                options=class_names,
                default=[c for c in settings.enabled_classes if c in class_names] or class_names,
            )
            min_sharp = st.number_input("Nitidez mínima (Laplaciano)", 0.0, 500.0, float(settings.min_sharpness), step=5.0)
            min_bright = st.number_input("Brilho mínimo (0-255)", 0.0, 120.0, float(settings.min_brightness), step=5.0)
            max_bright = st.number_input("Brilho máximo (0-255)", 130.0, 255.0, float(settings.max_brightness), step=5.0)
            clahe_on = st.checkbox("Aplicar realce de contraste CLAHE", value=settings.enhance_contrast_clahe)
            denoise_on = st.checkbox("Aplicar filtro bilateral", value=settings.denoise_image)

        if st.form_submit_button("Salvar critérios", icon=":material/save:", type="primary"):
            updated = QCSettings(
                confidence_threshold=float(conf_thr),
                indeterminate_threshold=min(float(indet_thr), float(conf_thr)),
                iou_threshold=float(iou_thr),
                inference_imgsz=int(inference_imgsz),
                max_defects_allowed=int(max_defects),
                critical_classes=critical_classes,
                enabled_classes=enabled_classes,
                min_sharpness=float(min_sharp),
                min_brightness=float(min_bright),
                max_brightness=float(max_bright),
                min_width=settings.min_width,
                min_height=settings.min_height,
                duplicate_cooldown_sec=settings.duplicate_cooldown_sec,
                auto_save_captures=settings.auto_save_captures,
                enhance_contrast_clahe=clahe_on,
                denoise_image=denoise_on,
                station_name=station_name,
                operator_name=operator_name,
            )
            save_qc_settings(updated)
            st.success("Critérios de qualidade atualizados.")

with tab_cls:
    classes = load_defect_classes()
    st.dataframe(
        pd.DataFrame(classes),
        width="stretch",
        hide_index=True,
        alt="Classes de defeitos configuradas",
    )

    with st.form("add_class_form"):
        st.markdown("**Adicionar ou atualizar classe de defeito**")
        nc1, nc2, nc3 = st.columns([1.2, 1.4, 0.6], vertical_alignment="bottom")
        with nc1:
            new_name = st.text_input("Identificador técnico", placeholder="Ex: ausencia_componente")
        with nc2:
            new_label = st.text_input("Etiqueta visual", placeholder="Ex: COMPONENTE AUSENTE")
        with nc3:
            new_color = st.color_picker("Cor", "#EC4899")
        new_desc = st.text_input("Descrição", placeholder="Ausência de parafuso, pino ou componente")

        if st.form_submit_button("Salvar classe", icon=":material/add:", width="stretch"):
            clean_name = new_name.strip().lower().replace(" ", "_")
            if not clean_name:
                st.error("Informe um identificador válido.")
            else:
                updated_list = [c for c in classes if c["name"] != clean_name]
                updated_list.append(
                    {
                        "name": clean_name,
                        "label": new_label.strip().upper() or f"{clean_name.upper()} DETECTADO",
                        "description": new_desc.strip() or clean_name,
                        "color_hex": new_color,
                    }
                )
                save_defect_classes(updated_list)
                generate_dataset_yaml([c["name"] for c in updated_list])
                st.success(f"Classe '{clean_name}' salva.")
                st.rerun()

with tab_diag:
    diag = serial_client.get_diagnostics()
    with st.grid(4, min_column_width=150, gap="small"):
        st.metric("Pacotes seriais OK", diag["packets_ok"], border=True)
        st.metric("Erros CRC32", diag["crc_errors"], border=True)
        st.metric("Erros de enquadramento", diag["framing_errors"], border=True)
        st.metric("Fila de frames", diag["queue_size"], border=True)

    with st.expander("Detalhes da comunicação serial", icon=":material/terminal:"):
        st.json(diag)

    st.subheader("Integração CNC Nuvem")
    cnc_config = get_cnc_config()
    cnc_db = get_database()
    cnc_summary = cnc_db.get_cnc_outbox_summary()
    counts = cnc_summary["counts"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Na fila local", sum(counts.get(s, 0) for s in ("AGUARDANDO_CONFIG", "AGUARDANDO_API", "AGUARDANDO_OP", "PENDENTE", "ENVIANDO")))
    c2.metric("Transmitidas", counts.get("ENVIADA", 0))
    c3.metric("Com erro", counts.get("ERRO", 0))
    st.caption(f"Integração {'habilitada' if cnc_config['enabled'] else 'desabilitada'} · API: {cnc_config['base_url']} · Token {'configurado' if cnc_config['token'] else 'ausente'}")
    st.info("O endpoint POST por inspeção indicado na documentação ainda precisa existir no CNC. A API atualmente disponível oferece resultados agregados por OP; o sistema não os usa para evitar contagem duplicada ou perda do detalhe por peça.")
    if st.button("Verificar API CNC", icon=":material/lan:", key="cnc_preflight"):
        ok, message = CNCClient(cnc_db, cnc_config).preflight()
        (st.success if ok else st.warning)(message)
    if counts.get("ERRO", 0) and st.button("Reenviar itens com erro", icon=":material/replay:", key="cnc_retry_errors"):
        st.success(f"{cnc_db.retry_cnc_errors()} item(ns) liberado(s) para nova tentativa.")
        st.rerun()
    recent = cnc_db.get_cnc_outbox_recent(15)
    if recent:
        st.dataframe(
            pd.DataFrame(recent),
            width="stretch",
            hide_index=True,
            alt="Inspeções recentes e estado de envio para o CNC Nuvem",
        )
    else:
        st.caption("Ainda não há inspeções reais na fila de integração.")

    log_file = LOGS_DIR / "smartvision_qc.log"
    if log_file.is_file():
        lines = log_file.read_text(encoding="utf-8", errors="ignore").splitlines()[-100:]
        st.text_area("Últimas linhas do log", value="\n".join(lines), height=260)
    else:
        st.caption("Arquivo de log ainda sem registros.")
