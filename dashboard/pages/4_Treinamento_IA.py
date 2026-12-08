"""Página de gerenciamento de dataset, anotação, treinamento e avaliação da IA."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from backend.ai.dataset_manager import (
    add_image_to_dataset,
    augment_dataset_split,
    auto_split_unassigned,
    delete_dataset_sample,
    import_label_file_for_image,
    list_dataset_samples,
    parse_yolo_label_file,
    save_yolo_annotations,
    validate_dataset,
)
from backend.ai.evaluate import evaluate_model_weights
from backend.ai.model_manager import delete_model_version, list_models, set_active_model
from backend.ai.train import get_training_status, train_defect_model
from config import (
    get_class_metadata_map,
    get_class_names,
    hex_to_bgr,
    load_qc_settings,
)
from dashboard.components.state_manager import get_database, get_detector, get_serial_client
from dashboard.components.ui_components import bgr_to_rgb, render_inspection_viewer, render_station_header

settings = load_qc_settings()
detector = get_detector()
serial_client = get_serial_client()
db = get_database()

render_station_header("Treinamento e IA", serial_client, detector, settings)

tab_ds, tab_train, tab_models, tab_test = st.tabs(
    [
        "Dataset e anotações",
        "Treinamento e métricas",
        "Versões de modelos",
        "Teste manual",
    ]
)

with tab_ds:
    audit = validate_dataset()
    # Compatibilidade com auditorias já carregadas no cache do Streamlit durante hot reload.
    source_counts = audit.get("source_counts")
    if not isinstance(source_counts, dict):
        source_counts = {"real": 0, "synthetic": 0, "unknown": 0}
        for sample in list_dataset_samples():
            source = sample.get("source_type", "unknown")
            if source not in source_counts:
                source = "unknown"
            source_counts[source] += 1
    for source in ("real", "synthetic", "unknown"):
        source_counts.setdefault(source, 0)
    audit["source_counts"] = source_counts
    audit.setdefault("real_test_defect_images", 0)
    with st.grid(4, min_column_width=150, gap="small"):
        st.metric("Imagens", audit["total_images"], border=True)
        st.metric("Anotadas", audit["total_annotated_images"], border=True)
        st.metric("Caixas (defeitos)", audit["total_boxes"], border=True)
        st.metric(
            "Pronto para treino",
            "Sim" if audit["ready_for_training"] else "Não",
            border=True,
        )
    with st.grid(4, min_column_width=150, gap="small"):
        st.metric("Imagens reais", source_counts["real"], border=True)
        st.metric("Imagens sintéticas", source_counts["synthetic"], border=True)
        st.metric("Origem desconhecida", source_counts["unknown"], border=True)
        st.metric("Defeitos reais em test", audit["real_test_defect_images"], border=True)

    for err in audit["errors"]:
        st.error(err, icon=":material/error:")
    for warn in audit["warnings"]:
        st.warning(warn, icon=":material/warning:")

    col_up, col_aug = st.columns([1.4, 1.0], gap="medium")
    with col_up:
        with st.container(border=True):
            st.markdown("**Importar imagens e anotações YOLO**")
            target_split = st.selectbox("Split de destino", ["train", "val", "test"], key="ds_split_up")
            source_choice = st.selectbox(
                "Origem das imagens",
                ["Real fotografada", "Sintética / gerada por IA", "Desconhecida"],
                help="Marque a origem verdadeira. Imagens sintéticas não servem como validação de produção.",
                key="ds_source_choice",
            )
            source_type = {
                "Real fotografada": "real",
                "Sintética / gerada por IA": "synthetic",
                "Desconhecida": "unknown",
            }[source_choice]
            up_imgs = st.file_uploader(
                "Imagens das peças",
                type=["jpg", "jpeg", "png", "bmp"],
                accept_multiple_files=True,
                key="ds_up_imgs",
            )
            up_lbls = st.file_uploader(
                "Arquivos .txt (LabelImg / CVAT no formato YOLO)",
                type=["txt"],
                accept_multiple_files=True,
                key="ds_up_lbls",
            )
            if st.button(
                "Salvar no dataset",
                icon=":material/save:",
                width="stretch",
                disabled=not up_imgs,
            ):
                lbl_map = {
                    Path(f.name).stem: f.getvalue().decode("utf-8", errors="ignore")
                    for f in (up_lbls or [])
                }
                imported_cnt = 0
                for img_file in up_imgs or []:
                    img_path, _ = add_image_to_dataset(
                        img_file.getvalue(),
                        img_file.name,
                        split=target_split,
                        source_type=source_type,
                    )
                    stem = Path(img_file.name).stem
                    if stem in lbl_map:
                        import_label_file_for_image(img_path, lbl_map[stem])
                    imported_cnt += 1
                st.success(f"{imported_cnt} imagem(ns) adicionada(s) em dataset/images/{target_split}.")
                st.rerun()

    with col_aug:
        with st.container(border=True):
            st.markdown("**Organização e data augmentation**")
            st.caption("Classes ativas: " + ", ".join(get_class_names()))
            aug_copies = st.slider("Cópias aumentadas por imagem (train)", 1, 5, 2)
            if st.button(
                "Gerar data augmentation",
                icon=":material/auto_fix_high:",
                width="stretch",
            ):
                res_aug = augment_dataset_split(split="train", copies_per_image=aug_copies)
                st.success(
                    f"{res_aug['created_images']} imagens aumentadas geradas ({res_aug['created_boxes']} caixas)."
                )
                st.rerun()

            if st.button(
                "Dividir train para val/test",
                icon=":material/call_split:",
                width="stretch",
            ):
                mv = auto_split_unassigned()
                st.info(f"Movidas {mv['moved_val']} para val e {mv['moved_test']} para test.")
                st.rerun()

            st.caption(
                "Dica: para grandes lotes, anote via LabelImg ou CVAT (formato YOLO) e importe os arquivos .txt."
            )

    with st.container(border=True):
        st.markdown("**Visualizador e editor de bounding boxes**")
        filter_split = st.segmented_control(
            "Filtrar split",
            ["TODOS", "train", "val", "test"],
            default="TODOS",
            required=True,
            key="ds_filter_sp",
        )
        samples = list_dataset_samples(None if filter_split == "TODOS" else filter_split)

        if not samples:
            st.caption("Nenhuma imagem encontrada neste split.")
        else:
            sample_labels = [
                f"[{s.get('split', '?')} · {s.get('source_type', 'unknown')}] "
                f"{s.get('filename', 'imagem')} ({s.get('annotation_count', 0)} defeito(s))"
                for s in samples
            ]
            sel_idx = st.selectbox(
                "Selecionar amostra",
                range(len(samples)),
                format_func=lambda i: sample_labels[i],
            )
            sample = samples[sel_idx]
            img_path = Path(sample["image_path"])
            lbl_path = Path(sample["label_path"])
            img_bgr = cv2.imdecode(np.frombuffer(img_path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)

            if img_bgr is not None:
                h, w = img_bgr.shape[:2]
                class_names = get_class_names()
                class_meta = get_class_metadata_map()

                state_key = f"boxes_{sample['image_path']}"
                if state_key not in st.session_state:
                    st.session_state[state_key] = parse_yolo_label_file(lbl_path)

                boxes = st.session_state[state_key]
                preview = img_bgr.copy()
                for b in boxes:
                    cid = int(b["class_id"])
                    cname = class_names[cid] if 0 <= cid < len(class_names) else f"cls_{cid}"
                    bgr = hex_to_bgr(class_meta.get(cname, {}).get("color_hex", "#EF4444"))
                    x1 = int((b["x_center"] - b["width"] / 2.0) * w)
                    y1 = int((b["y_center"] - b["height"] / 2.0) * h)
                    x2 = int((b["x_center"] + b["width"] / 2.0) * w)
                    y2 = int((b["y_center"] + b["height"] / 2.0) * h)
                    cv2.rectangle(preview, (x1, y1), (x2, y2), bgr, 2)
                    cv2.putText(preview, cname, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, bgr, 2)

                v_col1, v_col2 = st.columns([1.4, 1.0], gap="medium")
                with v_col1:
                    st.image(
                        bgr_to_rgb(preview),
                        caption=f"{sample['filename']} ({w}x{h} px)",
                        alt=f"Amostra {sample['filename']} com anotações YOLO",
                        width="stretch",
                    )
                with v_col2:
                    sel_cls = st.selectbox("Classe do defeito", class_names, key="ann_cls")
                    ax1 = st.slider("X início (px)", 0, max(1, w - 2), int(w * 0.25))
                    ay1 = st.slider("Y início (px)", 0, max(1, h - 2), int(h * 0.25))
                    ax2 = st.slider("X fim (px)", min(ax1 + 2, w), w, min(w, max(ax1 + 10, int(w * 0.65))))
                    ay2 = st.slider("Y fim (px)", min(ay1 + 2, h), h, min(h, max(ay1 + 10, int(h * 0.65))))

                    with st.container(horizontal=True):
                        if st.button("Adicionar box", icon=":material/add_box:", width="stretch"):
                            boxes.append(
                                {
                                    "class_id": class_names.index(sel_cls),
                                    "x_center": ((ax1 + ax2) / 2.0) / w,
                                    "y_center": ((ay1 + ay2) / 2.0) / h,
                                    "width": (ax2 - ax1) / w,
                                    "height": (ay2 - ay1) / h,
                                }
                            )
                            st.session_state[state_key] = boxes
                            st.rerun()

                        if st.button("Gravar .txt", icon=":material/save:", type="primary", width="stretch"):
                            save_yolo_annotations(img_path, boxes)
                            st.toast("Anotações gravadas em formato YOLO.")
                            st.rerun()

                        if st.button("Limpar", icon=":material/delete_sweep:", width="stretch"):
                            st.session_state[state_key] = []
                            st.rerun()

                    if boxes:
                        st.dataframe(pd.DataFrame(boxes), width="stretch", hide_index=True, alt="Anotações da imagem")

                    if st.button("Excluir imagem do dataset", icon=":material/delete:", key="del_ds_sample"):
                        delete_dataset_sample(img_path)
                        st.session_state.pop(state_key, None)
                        st.rerun()

with tab_train:
    if source_counts["synthetic"] or audit["real_test_defect_images"] == 0:
        st.warning(
            "Este treinamento é experimental. Imagens sintéticas podem ajudar a testar o fluxo, "
            "mas não comprovam o reconhecimento de defeitos reais. Para avaliar produção, "
            "adicione fotos reais anotadas ao conjunto test e revise os resultados separadamente.",
            icon=":material/science:",
        )
    col_cfg, col_prog = st.columns([1.0, 1.5], gap="medium")

    with col_cfg:
        with st.container(border=True):
            st.markdown("**Configuração do treinamento**")
            base_arch = st.selectbox(
                "Modelo base pré-treinado",
                ["yolo11n.pt", "yolo11s.pt", "yolov8n.pt", "yolov8s.pt"],
            )
            ver_name = st.text_input("Nome da versão (opcional)", placeholder="Ex: pecas_motor_v1")
            epochs = st.number_input("Épocas", min_value=1, max_value=300, value=30, step=5)
            imgsz = st.selectbox("Resolução de entrada (imgsz)", [640, 960, 1280], index=1)
            batch = st.selectbox("Batch size", [2, 4, 8, 16, 32], index=2)
            lr0 = st.number_input("Taxa de aprendizado (lr0)", min_value=0.0001, max_value=0.1, value=0.01, format="%.4f")
            patience = st.number_input("Early stopping patience", min_value=3, max_value=100, value=15)
            notes = st.text_area("Observações", placeholder="Tipo de peça, lote, iluminação...")
            activate_after = st.checkbox("Ativar modelo ao finalizar", value=True)

            train_disabled = not audit["ready_for_training"]
            start_train = st.button(
                "Iniciar treinamento",
                icon=":material/play_arrow:",
                type="primary",
                width="stretch",
                disabled=train_disabled,
            )

    with col_prog:
        with st.container(border=True):
            st.markdown("**Progresso e métricas por época**")
            progress_bar = st.progress(0.0)
            status_placeholder = st.empty()
            chart_placeholder = st.empty()

            if start_train:
                def _on_epoch(payload: dict) -> None:
                    ep = int(payload.get("epoch", 0))
                    tot = max(1, int(payload.get("total_epochs", 1)))
                    progress_bar.progress(min(1.0, ep / tot))
                    hist = payload.get("history", [])
                    if hist:
                        last = hist[-1]
                        status_placeholder.caption(
                            f"Época {ep}/{tot} · Precision: {last.get('precision', 0):.3f} · "
                            f"Recall: {last.get('recall', 0):.3f} · F1: {last.get('f1_score', 0):.3f} · "
                            f"mAP50: {last.get('mAP50', 0):.3f}"
                        )
                        df_h = pd.DataFrame(hist)
                        chart_placeholder.line_chart(
                            df_h.set_index("epoch")[["precision", "recall", "mAP50", "mAP50_95"]],
                            alt="Evolução das métricas de treinamento por época",
                        )

                try:
                    with st.spinner("Executando fine-tuning YOLO..."):
                        train_out = train_defect_model(
                            base_model=base_arch,
                            epochs=int(epochs),
                            imgsz=int(imgsz),
                            batch=int(batch),
                            lr0=float(lr0),
                            patience=int(patience),
                            version_name=ver_name.strip() or None,
                            notes=notes,
                            activate_on_finish=activate_after,
                            progress_callback=_on_epoch,
                        )
                    detector.ensure_active_model_loaded()
                    st.success(f"Treinamento concluído. Versão registrada: {train_out['model']['version']}")
                except Exception as exc:
                    st.error(f"Falha no treinamento: {exc}")
            else:
                last_status = get_training_status()
                if last_status.get("history"):
                    df_h = pd.DataFrame(last_status["history"])
                    last_ep = last_status["history"][-1]
                    progress_bar.progress(
                        min(1.0, last_status.get("epoch", 0) / max(1, last_status.get("total_epochs", 1)))
                    )
                    status_placeholder.caption(
                        f"Último treino ({last_status.get('version', '-')}) · {last_status.get('state')} · "
                        f"Época {last_status.get('epoch')}/{last_status.get('total_epochs')} · "
                        f"mAP50: {last_ep.get('mAP50', 0):.3f}"
                    )
                    cols_show = [c for c in ["precision", "recall", "f1_score", "mAP50", "mAP50_95"] if c in df_h.columns]
                    if cols_show:
                        chart_placeholder.line_chart(
                            df_h.set_index("epoch")[cols_show],
                            alt="Métricas do último treinamento",
                        )
                else:
                    status_placeholder.caption("Nenhum treinamento executado ainda.")

    with st.container(border=True):
        st.markdown("**Avaliação quantitativa e matriz de confusão**")
        models_list = list_models()
        valid_models = [m for m in models_list if m.get("weights_exists")]
        if not valid_models:
            st.caption("Treine um modelo primeiro para avaliar em val/test e gerar a matriz de confusão.")
        else:
            ev1, ev2, ev3 = st.columns([2, 1, 1], vertical_alignment="bottom")
            with ev1:
                eval_ver = st.selectbox("Modelo", [m["version"] for m in valid_models], key="eval_ver")
            with ev2:
                eval_split = st.selectbox("Conjunto", ["val", "test"], key="eval_split")
            with ev3:
                run_eval = st.button("Avaliar modelo", icon=":material/analytics:", width="stretch")

            if run_eval:
                chosen = next(m for m in valid_models if m["version"] == eval_ver)
                try:
                    with st.spinner(f"Avaliando {eval_ver} em '{eval_split}'..."):
                        eval_res = evaluate_model_weights(chosen["weights_path"], split=eval_split)
                    st.session_state["last_eval_res"] = eval_res
                except Exception as exc:
                    st.error(f"Erro ao avaliar modelo: {exc}")

            if st.session_state.get("last_eval_res"):
                ev = st.session_state["last_eval_res"]
                with st.grid(5, min_column_width=130, gap="small"):
                    st.metric("Precision", f"{ev['precision']:.3f}", border=True)
                    st.metric("Recall", f"{ev['recall']:.3f}", border=True)
                    st.metric("F1-score", f"{ev['f1_score']:.3f}", border=True)
                    st.metric("mAP50", f"{ev['mAP50']:.3f}", border=True)
                    st.metric("mAP50-95", f"{ev['mAP50_95']:.3f}", border=True)

                if ev.get("per_class"):
                    st.dataframe(pd.DataFrame(ev["per_class"]), width="stretch", hide_index=True, alt="Métricas por classe")

                if ev.get("confusion_matrix") and ev.get("confusion_labels"):
                    fig_cm = px.imshow(
                        ev["confusion_matrix"],
                        x=ev["confusion_labels"],
                        y=ev["confusion_labels"],
                        text_auto=True,
                        color_continuous_scale="Blues",
                        labels=dict(x="Predito", y="Real", color="Contagem"),
                    )
                    fig_cm.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig_cm, width="stretch")

with tab_models:
    with st.container(border=True):
        st.markdown("**Versões registradas e seleção do modelo ativo**")
        models_all = list_models()
        if not models_all:
            st.caption("Nenhum modelo treinado registrado em models/.")
        else:
            comp_rows = [
                {
                    "Ativo": "Ativo" if m.get("is_active") else "-",
                    "Versão": m.get("version"),
                    "Avaliação": m.get("evaluation_status", "experimental"),
                    "Arquitetura": m.get("base_architecture"),
                    "Épocas": m.get("epochs"),
                    "Precision": m.get("metrics", {}).get("precision", "-"),
                    "Recall": m.get("metrics", {}).get("recall", "-"),
                    "F1": m.get("metrics", {}).get("f1_score", "-"),
                    "mAP50": m.get("metrics", {}).get("mAP50", "-"),
                    "mAP50-95": m.get("metrics", {}).get("mAP50_95", "-"),
                    "Criado em": m.get("created_at"),
                    "Pesos": "OK" if m.get("weights_exists") else "Ausente",
                }
                for m in models_all
            ]
            st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True, alt="Versões de modelos")

            sel_ver = st.selectbox("Selecionar versão", [m["version"] for m in models_all], key="mgr_sel_ver")
            with st.container(horizontal=True):
                if st.button("Ativar versão selecionada", icon=":material/check_circle:", type="primary", width="stretch"):
                    ok, msg = set_active_model(sel_ver)
                    if ok:
                        detector.ensure_active_model_loaded()
                        st.success(msg)
                    else:
                        st.error(msg)
                    st.rerun()
                if st.button("Excluir versão", icon=":material/delete:", width="stretch"):
                    delete_model_version(sel_ver)
                    detector.ensure_active_model_loaded()
                    st.rerun()

with tab_test:
    with st.container(border=True):
        st.markdown("**Teste manual em imagem sem câmera**")
        st.caption("Envie a foto de uma peça para testar detecção, bounding boxes e classificação.")

        test_demo = st.toggle(
            "Habilitar modo demonstração caso não haja modelo treinado",
            value=not detector.is_model_loaded,
            key="manual_test_demo",
        )
        save_to_history = st.checkbox("Salvar resultado no histórico SQLite", value=False)

        test_file = st.file_uploader(
            "Imagem da peça",
            type=["jpg", "jpeg", "png", "bmp"],
            key="manual_test_upload",
        )
        if test_file is not None and st.button("Executar análise", icon=":material/search:", type="primary"):
            res = detector.inspect_bytes(
                raw_bytes=test_file.getvalue(),
                source=f"Teste manual ({test_file.name})",
                settings=settings,
                save_files=True,
                demo_mode=test_demo,
            )
            if save_to_history:
                db.save_inspection(res)
            st.session_state["manual_test_result"] = res.to_record_dict()

    if st.session_state.get("manual_test_result"):
        render_inspection_viewer(st.session_state["manual_test_result"], key_prefix="manual_test")
