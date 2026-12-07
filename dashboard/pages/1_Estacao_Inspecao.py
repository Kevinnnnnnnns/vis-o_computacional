"""Estação de Inspeção em Tempo Real — SMARTVISION QC."""

from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from backend.camera.serial_receiver import detect_usb_camera_port, list_serial_ports
from backend.ai.model_manager import get_active_model
from config import DEFAULT_BAUDRATE, SUPPORTED_BAUDRATES, SUPPORTED_RESOLUTIONS, load_qc_settings
from dashboard.components.state_manager import (
    get_database,
    get_detector,
    get_serial_client,
    process_pending_serial_frames,
)
from dashboard.components.ui_components import (
    render_inspection_viewer,
    render_kpi_cards,
    render_station_header,
)

settings = load_qc_settings()
serial_client = get_serial_client()
detector = get_detector()
detector.ensure_active_model_loaded()
db = get_database()

demo_mode = st.session_state.get("demo_mode_enabled", False)

render_station_header("Estação de inspeção", serial_client, detector, settings)

kpis = db.get_dashboard_kpis(include_demo=True)
render_kpi_cards(kpis)
active_model = get_active_model()
if active_model and active_model.get("evaluation_status", "experimental") != "production_validated":
    st.warning(
        f"O modelo ativo ({active_model.get('version', detector.loaded_version)}) é experimental. "
        "Não use a decisão da IA como controle final de qualidade até validar com peças reais anotadas.",
        icon=":material/science:",
    )

col_ctrl, col_stage = st.columns([1.0, 2.35], gap="medium")

with col_ctrl:
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown("**Câmera ESP32-CAM**")
            with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                with st.popover("Ajustes", icon=":material/tune:", help="Resolução, intervalo e flash"):
                    res_label = st.selectbox(
                        "Resolução OV2640",
                        options=list(SUPPORTED_RESOLUTIONS.keys()),
                        index=0,
                    )
                    interval_ms = st.number_input(
                        "Pausa mínima entre quadros (ms)",
                        min_value=0,
                        max_value=60000,
                        value=0,
                        step=10,
                        help="Zero tenta capturar o mais rápido que câmera, compressão e USB permitirem.",
                    )
                    jpeg_compression = st.slider(
                        "Compressão JPEG",
                        min_value=10,
                        max_value=63,
                        value=63,
                        help="Valor maior gera arquivos menores e deixa a prévia mais leve, com menos detalhes.",
                    )
                    flash_on = st.toggle(
                        "LED flash onboard",
                        value=bool(serial_client.camera_status.get("flash", False)),
                    )
                    if st.button(
                        "Aplicar na câmera",
                        icon=":material/check:",
                        width="stretch",
                        disabled=not serial_client.connected,
                    ):
                        serial_client.set_resolution(SUPPORTED_RESOLUTIONS[res_label])
                        serial_client.set_interval_ms(int(interval_ms))
                        serial_client.set_quality(int(jpeg_compression))
                        serial_client.set_flash(flash_on)
                        time.sleep(0.15)
                        st.toast("Configurações aplicadas à ESP32-CAM.")

        ports_info = list_serial_ports()
        port_options = [p["device"] for p in ports_info]
        port_labels = {p["device"]: f"{p['device']} — {p['description']}" for p in ports_info}

        if port_options:
            default_idx = (
                port_options.index(serial_client.port)
                if serial_client.port in port_options
                else 0
            )
            selected_port = st.selectbox(
                "Porta COM",
                options=port_options,
                index=default_idx,
                format_func=lambda d: port_labels.get(d, d),
            )
        else:
            selected_port = st.text_input("Porta COM", value=serial_client.port or "COM3")

        baud_idx = (
            SUPPORTED_BAUDRATES.index(serial_client.baudrate)
            if serial_client.connected and serial_client.baudrate in SUPPORTED_BAUDRATES
            else SUPPORTED_BAUDRATES.index(DEFAULT_BAUDRATE)
        )
        selected_baud = st.selectbox("Velocidade (bps)", options=SUPPORTED_BAUDRATES, index=baud_idx)

        def _render_usb_detector(target_baud: int) -> None:
            detection = detect_usb_camera_port(baudrate=target_baud, probe_firmware=False)
            usb_ports = detection["usb_ports"]
            all_ports = detection["all_ports"]

            auto_usb = st.toggle(
                "Auto-conectar ao detectar USB",
                value=st.session_state.get("auto_connect_usb", False),
                key="auto_connect_usb",
                disabled=serial_client.connected,
            )

            with st.container(horizontal=True, vertical_alignment="center"):
                if detection["usb_detected"]:
                    rec = detection["recommended_info"]
                    st.badge(
                        f"USB: {rec['device']} ({rec['chip_family']})",
                        icon=":material/usb:",
                        color="green",
                    )
                    if auto_usb and not serial_client.connected:
                        ok, msg = serial_client.auto_connect_usb(baudrate=target_baud)
                        if ok:
                            st.session_state["live_polling"] = True
                            st.toast(msg)
                            st.rerun(scope="app")
                else:
                    st.badge(
                        "Nenhum USB-Serial detectado",
                        icon=":material/usb_off:",
                        color="gray",
                    )

                with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                    with st.popover("Dispositivos", icon=":material/devices:", help="Ver portas USB e COM detectadas"):
                        if all_ports:
                            rows = [
                                {
                                    "Porta": p["device"],
                                    "USB": "Sim" if p["is_usb"] else "Não",
                                    "Chip / Tipo": p["chip_family"],
                                    "VID:PID": p["vid_pid"],
                                    "Descrição": p["description"],
                                }
                                for p in all_ports
                            ]
                            st.dataframe(
                                pd.DataFrame(rows),
                                width="stretch",
                                hide_index=True,
                                alt="Portas seriais e dispositivos USB detectados",
                            )
                        else:
                            st.caption("Nenhuma porta serial encontrada no sistema.")

            if detection["usb_detected"] and not serial_client.connected:
                if st.button(
                    f"Conectar USB ({detection['recommended_port']})",
                    icon=":material/bolt:",
                    type="primary",
                    width="stretch",
                    key="btn_auto_usb_connect",
                ):
                    ok, msg = serial_client.auto_connect_usb(baudrate=target_baud)
                    if ok:
                        st.session_state["live_polling"] = True
                        st.toast(msg)
                        st.rerun(scope="app")
                    else:
                        st.error(msg)

            if usb_ports and not serial_client.connected:
                st.caption(f"{len(usb_ports)} dispositivo(s) USB-Serial pronto(s) para conexão.")

        if not serial_client.connected:
            @st.fragment(run_every=3.0)
            def _usb_watch_fragment() -> None:
                _render_usb_detector(selected_baud)

            _usb_watch_fragment()
        else:
            _render_usb_detector(selected_baud)

        with st.container(horizontal=True):
            if st.button(
                "Conectar",
                icon=":material/usb:",
                type="secondary" if serial_client.connected else "primary",
                width="stretch",
                disabled=serial_client.connected,
            ):
                ok, msg = serial_client.connect(selected_port, selected_baud)
                if ok:
                    st.session_state["live_polling"] = True
                    st.toast(msg)
                else:
                    st.error(msg)
                st.rerun()

            if st.button(
                "Desconectar",
                icon=":material/usb_off:",
                width="stretch",
                disabled=not serial_client.connected,
            ):
                serial_client.stop_auto_capture()
                serial_client.disconnect()
                st.session_state["live_polling"] = False
                st.rerun()

            if st.button(
                "",
                icon=":material/refresh:",
                help="Atualizar status e portas",
                key="btn_refresh_serial",
            ):
                if serial_client.connected:
                    serial_client.request_status()
                st.rerun()

        if serial_client.last_error:
            st.error(serial_client.last_error, icon=":material/error:")

        st.caption("Modo da câmera: inspeção automática com vídeo ao vivo · análise até 4 quadros/s.")
        st.caption(f"Vídeo USB serial · {selected_baud} bps · Wi-Fi da placa desligado.")

        with st.container(horizontal=True):
            if st.button(
                "Capturar",
                icon=":material/photo_camera:",
                width="stretch",
                disabled=not serial_client.connected,
            ):
                serial_client.request_capture()
                time.sleep(0.35)
                process_pending_serial_frames(demo_mode=demo_mode, force=True)
                st.rerun()

            if st.button(
                "Iniciar",
                icon=":material/play_arrow:",
                width="stretch",
                disabled=not serial_client.connected,
            ):
                serial_client.start_auto_capture()
                st.session_state["live_polling"] = True
                st.rerun()

            if st.button(
                "Parar",
                icon=":material/stop:",
                width="stretch",
                disabled=not serial_client.connected,
            ):
                serial_client.stop_auto_capture()
                st.rerun()

        live_polling = st.toggle(
            "Atualização contínua em tela",
            value=st.session_state.get("live_polling", serial_client.connected),
            disabled=not serial_client.connected,
        )
        st.session_state["live_polling"] = live_polling

    with st.container(border=True):
        st.markdown("**Inspeção por arquivo**")
        if not detector.is_model_loaded:
            st.caption("Sem modelo treinado ativo. Treine em Treinamento e IA ou use o modo demo.")

        demo_mode = st.toggle(
            "Modo demonstração (sem pesos YOLO)",
            value=demo_mode,
            help="Valida OpenCV, SQLite e relatório PDF sem inventar detecções reais.",
        )
        st.session_state["demo_mode_enabled"] = demo_mode

        uploaded = st.file_uploader(
            "Imagem da peça",
            type=["jpg", "jpeg", "png", "bmp"],
            key="live_quick_upload",
        )
        if uploaded is not None:
            if st.button(
                "Analisar peça",
                icon=":material/search:",
                type="primary",
                width="stretch",
            ):
                res = detector.inspect_bytes(
                    raw_bytes=uploaded.getvalue(),
                    source=f"Arquivo ({uploaded.name})",
                    settings=settings,
                    save_files=True,
                    demo_mode=demo_mode,
                )
                db.save_inspection(res)
                st.session_state["last_inspection_id"] = res.inspection_id
                st.rerun()


def _render_live_camera_panel(current_demo_mode: bool) -> None:
    """Exibe a área dedicada da câmera ESP32-CAM ao vivo e diagnóstico serial."""
    diag = serial_client.get_diagnostics()
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            with st.container(gap=None):
                st.markdown("**Câmera ao vivo — ESP32-CAM**")
                st.caption(
                    f"Vídeo USB serial · {diag.get('preview_fps', 0):.1f} FPS · "
                    f"{diag.get('frame_size_bytes', 0) / 1024:.1f} KB/frame · "
                    f"COM {diag['port']} para comandos"
                )

            with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                if serial_client.firmware_responded:
                    st.badge("Firmware ativo", icon=":material/check_circle:", color="green")
                else:
                    st.badge("Aguardando firmware", icon=":material/hourglass_top:", color="orange")

        camera_status = diag["camera_status"]
        stream_state = "ativa" if camera_status.get("streaming") else "parada"
        st.caption(
            f"Captura {stream_state} · {camera_status.get('resolution', 'resolução desconhecida')} · "
            f"intervalo {camera_status.get('interval_ms', '?')} ms · "
            f"último status: {camera_status.get('message', 'sem status')}"
        )
        if diag.get("framing_errors", 0) or diag.get("crc_errors", 0):
            st.warning(
                f"Erros seriais acumulados desde a conexão: {diag['framing_errors']} de quadro, "
                f"{diag['crc_errors']} de CRC e {diag.get('invalid_jpeg_frames', 0)} JPEG inválido(s). "
                "A tela conserva o último quadro JPEG íntegro; reconecte após conferir o mesmo baud no firmware e no dashboard."
            )
        if diag.get("invalid_jpeg_frames", 0) and serial_client.latest_frame_bytes is None:
            st.warning(
                f"Frames JPEG incompletos descartados: {diag['invalid_jpeg_frames']}. "
                "A prévia mantém o último frame válido enquanto a câmera se estabiliza."
            )
        last_ack = diag.get("last_ack")
        if last_ack and not last_ack.get("ok", True):
            st.error(f"A ESP32-CAM informou: {last_ack.get('detail', 'falha sem detalhe')}")
        elif diag.get("last_error"):
            st.warning(f"Diagnóstico serial: {diag['last_error']}")

        if serial_client.latest_frame_image is not None:
            frame_time = (
                serial_client.latest_frame_at.strftime("%H:%M:%S")
                if serial_client.latest_frame_at
                else "-"
            )
            st.image(
                serial_client.latest_frame_bytes,
                caption=f"Transmissão ao vivo · Frame #{serial_client.latest_frame_seq} · {frame_time}",
                alt="Imagem ao vivo recebida da ESP32-CAM",
                width="stretch",
                output_format="JPEG",
            )
            if getattr(serial_client, "last_inspection_skip_reason", ""):
                st.caption(serial_client.last_inspection_skip_reason)
            else:
                st.caption("Inspeção automática: registre uma vez por aparência de peça. Para reavaliar, use Inspecionar frame atual.")
            with st.container(horizontal=True):
                if st.button(
                    "Inspecionar frame atual",
                    icon=":material/search:",
                    type="primary",
                    key="btn_inspect_live_frame",
                ):
                    res = detector.inspect_bytes(
                        raw_bytes=serial_client.latest_frame_bytes,
                        source=f"ESP32-CAM ({serial_client.port})",
                        settings=settings,
                        save_files=True,
                        demo_mode=current_demo_mode,
                    )
                    db.save_inspection(res)
                    st.session_state["last_inspection_id"] = res.inspection_id
                    st.rerun(scope="app")

                if not serial_client.camera_status.get("streaming"):
                    if st.button(
                        "Iniciar vídeo contínuo",
                        icon=":material/videocam:",
                        key="btn_start_stream_inline",
                    ):
                        serial_client.start_auto_capture()
        else:
            st.info(
                "Porta serial conectada, mas nenhum frame de vídeo chegou ainda. "
                "Clique em **Iniciar vídeo** para receber a imagem ao vivo ou em **Testar PING** para verificar o firmware na placa.",
                icon=":material/videocam:",
            )
            with st.container(horizontal=True):
                if st.button("Iniciar vídeo", icon=":material/play_arrow:", type="primary", key="btn_live_start"):
                    serial_client.start_auto_capture()
                if st.button("Capturar 1 frame", icon=":material/photo_camera:", key="btn_live_cap"):
                    serial_client.request_capture()
                if st.button("Testar PING", icon=":material/network_ping:", key="btn_live_ping"):
                    before_ping = serial_client.get_diagnostics()
                    sent = serial_client.request_status()
                    st.session_state["serial_ping_probe"] = {
                        "sent": sent,
                        "started_at": time.monotonic(),
                        "packets_before": before_ping["packets_ok"],
                        "bytes_before": before_ping["bytes_received"],
                    }
                    if not sent:
                        st.session_state["serial_ping_probe"]["error"] = (
                            before_ping["last_error"] or "Não foi possível enviar o PING."
                        )

                ping_probe = st.session_state.get("serial_ping_probe")
                if ping_probe:
                    current_diag = serial_client.get_diagnostics()
                    packet_delta = current_diag["packets_ok"] - ping_probe["packets_before"]
                    elapsed = time.monotonic() - ping_probe["started_at"]
                    if not ping_probe["sent"]:
                        st.error(f"PING não enviado: {ping_probe['error']}")
                    elif packet_delta > 0:
                        st.success(
                            f"A placa respondeu: {packet_delta} pacote(s) válido(s) recebido(s) após o PING."
                        )
                    elif elapsed < 4.0:
                        st.info("PING enviado. Aguardando resposta da placa…")
                    else:
                        st.error(
                            "O comando foi enviado, mas nenhum pacote válido voltou. "
                            f"Bytes recebidos: {current_diag['bytes_received']} "
                            f"(antes do PING: {ping_probe['bytes_before']}); "
                            f"erros de quadro: {current_diag['framing_errors']}; "
                            f"erros CRC: {current_diag['crc_errors']}. "
                            "Confira se a velocidade serial coincide com o firmware enviado e se a placa reiniciou após a gravação."
                        )

                current_diag = serial_client.get_diagnostics()
                st.caption(
                    f"Integridade serial · quadros inválidos: {current_diag['framing_errors']} · "
                    f"erros CRC: {current_diag['crc_errors']}"
                )

                if serial_client.baudrate != 115200:
                    if st.button("Testar 115200 bps", icon=":material/speed:", key="btn_try_115200"):
                        serial_client.connect(serial_client.port, 115200)
                        st.rerun(scope="app")

            raw_tail = diag.get("raw_text_tail") or []
            if raw_tail:
                st.caption("Mensagens recebidas da porta serial (texto ASCII):")
                st.code("\n".join(raw_tail), language="text")
            elif not serial_client.firmware_responded:
                st.caption(
                    "Se continuar com 0 bytes ou sem resposta após clicar em Testar PING, "
                    "grave o firmware firmware/esp32_cam/esp32_cam.ino na ESP32-CAM (e confira se TX/RX não estão invertidos)."
                )


def _render_live_stage() -> None:
    current_demo = st.session_state.get("demo_mode_enabled", False)
    if serial_client.connected:
        _render_live_camera_panel(current_demo)

        # Exibe o vídeo e processa o frame mais recente para manter a análise atualizada.
        process_pending_serial_frames(demo_mode=current_demo)

    last_id = st.session_state.get("last_inspection_id")
    current_insp = db.get_inspection_by_id(last_id) if last_id else None
    if current_insp is None:
        recent = db.get_inspections(limit=1)
        current_insp = recent[0] if recent else None

    if current_insp:
        render_inspection_viewer(current_insp, key_prefix="station_live")
    elif not serial_client.connected:
        with st.container(border=True):
            st.markdown("**Área de inspeção em tempo real**")
            st.caption(
                "Conecte a ESP32-CAM ao lado para abrir a visualização ao vivo ou envie uma imagem de peça para análise."
            )


with col_stage:
    if serial_client.connected and st.session_state.get("live_polling", True):
        @st.fragment(
            # Atualiza o vídeo a 10 Hz; a análise de IA roda no máximo a 4 Hz.
            run_every=0.1
        )
        def _live_fragment() -> None:
            _render_live_stage()

        _live_fragment()
    else:
        _render_live_stage()
