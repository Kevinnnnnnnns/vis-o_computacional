"""Gerenciamento de instâncias compartilhadas e ciclo de inspeção no Streamlit."""

from __future__ import annotations

import time

import cv2
import numpy as np
import streamlit as st

from backend.ai.detector import DefectDetector
from backend.camera.serial_receiver import ESP32CamSerialClient
from backend.database.database import InspectionDatabase
from config import load_qc_settings


def _perceptual_hash(jpeg_bytes: bytes) -> int | None:
    """Hash visual compacto para reconhecer a mesma peça entre frames próximos."""
    image = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None or image.size == 0:
        return None
    small = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].reshape(-1)[1:]
    median = float(np.median(low))
    value = 0
    for coefficient in low:
        value = (value << 1) | int(coefficient > median)
    return value


@st.cache_resource
def get_database() -> InspectionDatabase:
    return InspectionDatabase()


@st.cache_resource
def get_detector() -> DefectDetector:
    det = DefectDetector()
    det.ensure_active_model_loaded()
    return det


@st.cache_resource
def get_serial_client() -> ESP32CamSerialClient:
    settings = load_qc_settings()
    return ESP32CamSerialClient(duplicate_cooldown_sec=settings.duplicate_cooldown_sec)


def process_pending_serial_frames(demo_mode: bool = False, *, force: bool = False) -> int:
    """Consome frames recebidos da ESP32-CAM, analisa com IA e grava no SQLite."""
    client = get_serial_client()
    now = time.monotonic()
    # O cliente pode ter sido criado antes do Streamlit recarregar este código.
    # Inicializa o atributo também nessa instância mantida em cache.
    last_inspection_at = getattr(client, "last_inspection_at", 0.0)
    if not hasattr(client, "last_inspection_at"):
        client.last_inspection_at = last_inspection_at
    last_inspection_phash = getattr(client, "last_inspection_phash", None)
    if not hasattr(client, "last_inspection_phash"):
        client.last_inspection_phash = last_inspection_phash
    # Mantém a interface responsiva quando a câmera produz frames mais rápido
    # do que a estação precisa inspecionar.
    if not force and now - last_inspection_at < 0.25:
        return 0

    detector = get_detector()
    db = get_database()
    settings = load_qc_settings()

    # Se a inferência ficar mais lenta que a câmera, analisar toda a fila
    # atrasaria o resultado. Consumir somente o frame mais recente mantém a
    # decisão próxima do estado atual.
    packet = client.get_next_image(timeout=0.01)
    if packet is None:
        return 0

    while True:
        newer_packet = client.get_next_image(timeout=0)
        if newer_packet is None:
            break
        packet = newer_packet

    frame_phash = _perceptual_hash(packet.payload)
    if not force and frame_phash is not None and last_inspection_phash is not None:
        changed_bits = (frame_phash ^ last_inspection_phash).bit_count()
        if changed_bits <= 6:
            client.last_inspection_skip_reason = "Peça sem alteração visual; aguardando a próxima peça."
            return 0

    result = detector.inspect_bytes(
        raw_bytes=packet.payload,
        source=f"ESP32-CAM ({client.port or 'Serial'})",
        settings=settings,
        save_files=True,
        demo_mode=demo_mode,
    )
    db.save_inspection(
        result,
        deduplicate_cooldown_sec=settings.duplicate_cooldown_sec,
    )
    client.last_inspection_at = time.monotonic()
    if frame_phash is not None:
        client.last_inspection_phash = frame_phash
    client.last_inspection_skip_reason = ""
    st.session_state["last_inspection_id"] = result.inspection_id
    return 1
