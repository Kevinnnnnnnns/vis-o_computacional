"""Suite de testes de integração e unidade do sistema SMARTVISION QC."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.ai.dataset_manager import (
    add_image_to_dataset,
    augment_dataset_split,
    import_label_file_for_image,
    parse_yolo_label_file,
    validate_dataset,
)
from backend.ai.detector import DefectDetector, classify_inspection
from backend.camera.serial_receiver import (
    SerialProtocolParser,
    detect_usb_camera_port,
    encode_protocol_packet,
    list_serial_ports,
)
from backend.database.database import InspectionDatabase
from backend.processing.image_processing import (
    ImageQualityReport,
    decode_image_bytes,
    draw_inspection_annotations,
    validate_image_quality,
)
from backend.reports.report_generator import export_inspections_csv, generate_inspection_pdf
from config import (
    PACKET_TYPE_IMAGE,
    PACKET_TYPE_STATUS,
    STATUS_APPROVED,
    STATUS_INDETERMINATE,
    STATUS_REJECTED,
    QCSettings,
)


def _make_synthetic_part_jpeg() -> bytes:
    """Cria uma imagem sintética nítida de peça metálica para testes de pipeline."""
    img = np.full((480, 640, 3), 140, dtype=np.uint8)
    # Contorno de peça usinada com textura e bordas nítidas (garante alta variância Laplaciana)
    cv2.rectangle(img, (100, 90), (540, 390), (195, 195, 200), -1)
    cv2.rectangle(img, (100, 90), (540, 390), (45, 45, 50), 3)
    cv2.circle(img, (210, 240), 48, (70, 70, 75), 3)
    cv2.circle(img, (430, 240), 48, (70, 70, 75), 3)
    for x in range(120, 520, 25):
        cv2.line(img, (x, 110), (x + 10, 140), (95, 95, 100), 1)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    assert ok
    return buf.tobytes()


def test_serial_protocol_fragmented_and_crc_validation() -> None:
    jpg_bytes = _make_synthetic_part_jpeg()
    status_bytes = json.dumps({"camera_ready": True, "resolution": "VGA"}).encode("utf-8")

    pkt1 = encode_protocol_packet(PACKET_TYPE_STATUS, 1, status_bytes)
    pkt2 = encode_protocol_packet(PACKET_TYPE_IMAGE, 2, jpg_bytes)

    # Corrompe um byte de payload de um terceiro pacote para testar rejeição por CRC32
    corrupt = bytearray(encode_protocol_packet(PACKET_TYPE_STATUS, 3, status_bytes))
    corrupt[15] ^= 0xFF

    stream = b"\x00\xFFNOISE" + pkt1 + bytes(corrupt) + pkt2
    parser = SerialProtocolParser()

    extracted = []
    # Alimenta em fatias pequenas simulando recepção fragmentada da UART
    for idx in range(0, len(stream), 97):
        extracted.extend(parser.feed(stream[idx : idx + 97]))

    assert len(extracted) == 2
    assert parser.packets_ok == 2
    assert parser.crc_errors == 1
    assert extracted[0].packet_type == PACKET_TYPE_STATUS
    assert extracted[0].as_json()["camera_ready"] is True
    assert extracted[1].packet_type == PACKET_TYPE_IMAGE
    assert extracted[1].payload == jpg_bytes


def test_image_decoding_and_quality_guards() -> None:
    jpg_bytes = _make_synthetic_part_jpeg()
    img, err = decode_image_bytes(jpg_bytes)
    assert img is not None and err == ""

    settings = QCSettings()
    report = validate_image_quality(img, settings)
    assert report.is_valid is True

    # Imagem escura e uniforme não pode ser aprovada
    dark = np.zeros((480, 640, 3), dtype=np.uint8)
    dark_rep = validate_image_quality(dark, settings)
    assert dark_rep.is_valid is False
    assert len(dark_rep.issues) >= 2

    # Buffer corrompido retorna erro explícito
    bad_img, bad_err = decode_image_bytes(b"not-a-jpeg-buffer-12345678901234567890")
    assert bad_img is None and bad_err != ""


def test_classification_rules() -> None:
    valid_q = ImageQualityReport(True, 640, 480, 128.0, 42.0, 120.0, [])
    invalid_q = ImageQualityReport(False, 640, 480, 5.0, 1.0, 2.0, ["Imagem escura"])
    settings = QCSettings(confidence_threshold=0.5, max_defects_allowed=0, critical_classes=["trinca"])

    # Sem defeitos -> APROVADA
    st_ok, _ = classify_inspection([], [], valid_q, settings)
    assert st_ok == STATUS_APPROVED

    # Imagem inválida -> nunca APROVADA
    st_inv, _ = classify_inspection([], [], invalid_q, settings)
    assert st_inv == STATUS_INDETERMINATE

    # Defeito confirmado -> REPROVADA
    det_risco = [{"class_name": "risco", "confidence": 0.96, "bbox_xyxy": [10, 10, 90, 40]}]
    st_rej, _ = classify_inspection(det_risco, [], valid_q, settings)
    assert st_rej == STATUS_REJECTED

    # Tolerância configurada para defeitos não críticos
    tolerant_settings = QCSettings(confidence_threshold=0.5, max_defects_allowed=1, critical_classes=["trinca"])
    st_tol, _ = classify_inspection(det_risco, [], valid_q, tolerant_settings)
    assert st_tol == STATUS_APPROVED

    # Defeito crítico sempre reprova mesmo com max_defects_allowed > 0
    det_trinca = [{"class_name": "trinca", "confidence": 0.88, "bbox_xyxy": [20, 20, 60, 80]}]
    st_crit, _ = classify_inspection(det_trinca, [], valid_q, tolerant_settings)
    assert st_crit == STATUS_REJECTED

    # Baixa confiança -> INDETERMINADA
    det_low = [{"class_name": "mancha", "confidence": 0.32, "bbox_xyxy": [5, 5, 25, 25]}]
    st_low, _ = classify_inspection([], det_low, valid_q, settings)
    assert st_low == STATUS_INDETERMINATE


def test_visual_annotation_rendering() -> None:
    img, _ = decode_image_bytes(_make_synthetic_part_jpeg())
    detections = [
        {
            "class_name": "risco",
            "display_label": "RISCO DETECTADO",
            "confidence": 0.96,
            "bbox_xyxy": [150.0, 150.0, 320.0, 210.0],
        }
    ]
    annotated = draw_inspection_annotations(img, detections, STATUS_REJECTED)
    assert annotated.shape == img.shape
    assert not np.array_equal(img, annotated)


def test_detector_without_trained_weights_never_fakes_defects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    detector = DefectDetector()
    monkeypatch.setattr(detector, "ensure_active_model_loaded", lambda: False)

    jpg_bytes = _make_synthetic_part_jpeg()
    res_prod = detector.inspect_bytes(jpg_bytes, save_files=False, demo_mode=False)
    assert res_prod.overall_status == STATUS_INDETERMINATE
    assert res_prod.defect_count == 0
    assert res_prod.is_demo_mode is False

    res_demo = detector.inspect_bytes(jpg_bytes, save_files=False, demo_mode=True)
    assert res_demo.overall_status == STATUS_INDETERMINATE
    assert res_demo.defect_count == 0
    assert res_demo.is_demo_mode is True


def test_database_and_reports(tmp_path: Path) -> None:
    db = InspectionDatabase(tmp_path / "test_qc.db")
    img, _ = decode_image_bytes(_make_synthetic_part_jpeg())
    orig_p = tmp_path / "orig.jpg"
    anal_p = tmp_path / "anal.jpg"
    cv2.imwrite(str(orig_p), img)
    cv2.imwrite(str(anal_p), draw_inspection_annotations(img, [], STATUS_REJECTED))

    rec1 = {
        "inspection_id": "INSP-TEST-001",
        "timestamp": "2026-12-03 08:00:00",
        "overall_status": STATUS_REJECTED,
        "decision_reason": "Risco superficial detectado.",
        "detections": [
            {
                "class_id": 0,
                "class_name": "risco",
                "display_label": "RISCO DETECTADO",
                "confidence": 0.96,
                "bbox_xyxy": [120.0, 130.0, 280.0, 175.0],
                "bbox_norm": [0.31, 0.32, 0.25, 0.09],
            }
        ],
        "defect_count": 1,
        "defect_types": ["risco"],
        "max_confidence": 0.96,
        "avg_confidence": 0.96,
        "processing_time_ms": 28.4,
        "model_version": "svqc_v1",
        "is_demo_mode": False,
        "source": "ESP32-CAM (COM3)",
        "image_hash": "hash_001",
        "original_image_path": str(orig_p),
        "analyzed_image_path": str(anal_p),
        "quality_report": {"width": 640, "height": 480, "brightness": 140.0, "contrast": 35.0, "sharpness": 110.0},
    }
    rec2 = {
        "inspection_id": "INSP-TEST-002",
        "timestamp": "2026-12-03 08:01:00",
        "overall_status": STATUS_APPROVED,
        "decision_reason": "Peça conforme.",
        "detections": [],
        "defect_count": 0,
        "defect_types": [],
        "max_confidence": 0.0,
        "avg_confidence": 0.0,
        "processing_time_ms": 22.0,
        "model_version": "svqc_v1",
        "is_demo_mode": False,
        "source": "ESP32-CAM (COM3)",
        "image_hash": "hash_002",
        "original_image_path": str(orig_p),
        "analyzed_image_path": str(anal_p),
        "quality_report": {},
    }

    db.save_inspection(rec1)
    db.save_inspection(rec2)

    kpis = db.get_dashboard_kpis(include_demo=True)
    assert kpis["total"] == 2
    assert kpis["approved"] == 1
    assert kpis["rejected"] == 1
    assert kpis["total_defects"] == 1
    assert kpis["approval_rate"] == 50.0

    loaded = db.get_inspection_by_id("INSP-TEST-001")
    assert loaded is not None
    assert len(loaded["detections"]) == 1
    assert loaded["detections"][0]["confidence"] == pytest.approx(0.96)

    stats = db.get_defect_statistics(include_demo=True)
    assert stats["defect_ranking"][0]["class_name"] == "risco"
    assert stats["defect_ranking"][0]["count"] == 1

    pdf_out = generate_inspection_pdf(loaded, output_path=tmp_path / "relatorio.pdf")
    assert pdf_out.is_file() and pdf_out.stat().st_size > 1000

    csv_bytes = export_inspections_csv([loaded])
    assert b"INSP-TEST-001" in csv_bytes


def test_dataset_manager_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import backend.ai.dataset_manager as dm

    monkeypatch.setattr(dm, "DATASET_DIR", tmp_path / "dataset")
    monkeypatch.setattr(dm, "DATASET_YAML_PATH", tmp_path / "dataset" / "dataset.yaml")

    jpg = _make_synthetic_part_jpeg()
    img_path, _ = add_image_to_dataset(jpg, "peca_01.jpg", split="train")
    ok, _ = import_label_file_for_image(img_path, "0 0.5 0.5 0.2 0.1\n")
    assert ok is True

    audit = validate_dataset()
    assert audit["total_images"] == 1
    assert audit["total_boxes"] == 1
    assert audit["ready_for_training"] is True

    aug = augment_dataset_split(split="train", copies_per_image=2)
    assert aug["created_images"] == 2
    assert aug["created_boxes"] == 2

    aug_lbl = (tmp_path / "dataset" / "labels" / "train" / "peca_01_aug_1.txt")
    assert aug_lbl.is_file()
    assert len(parse_yolo_label_file(aug_lbl)) == 1


def test_usb_serial_device_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    import backend.camera.serial_receiver as sr

    fake_ports = [
        SimpleNamespace(
            device="COM1",
            description="Porta de comunicação",
            hwid="ACPI\\PNP0501\\0",
            vid=None,
            pid=None,
            manufacturer=None,
            serial_number=None,
        ),
        SimpleNamespace(
            device="COM5",
            description="USB-SERIAL CH340 (COM5)",
            hwid="USB VID:PID=1A86:7523 SER=1234",
            vid=0x1A86,
            pid=0x7523,
            manufacturer="wch.cn",
            serial_number="1234",
        ),
    ]
    monkeypatch.setattr(sr.list_ports, "comports", lambda: fake_ports)

    ports = list_serial_ports()
    assert ports[0]["device"] == "COM5"
    assert ports[0]["is_usb"] is True
    assert "CH340" in ports[0]["chip_family"]
    assert ports[0]["vid_pid"] == "1A86:7523"

    det = detect_usb_camera_port(probe_firmware=False)
    assert det["usb_detected"] is True
    assert det["recommended_port"] == "COM5"
    assert len(det["usb_ports"]) == 1
    assert len(det["all_ports"]) == 2
