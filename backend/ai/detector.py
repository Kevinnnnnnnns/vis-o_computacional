"""Módulo de detecção de defeitos com YOLO e classificação final das peças."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.ai.model_manager import get_active_model
from backend.processing.image_processing import (
    ImageQualityReport,
    compute_image_hash,
    decode_image_bytes,
    draw_inspection_annotations,
    preprocess_for_inspection,
    save_inspection_images,
    validate_image_quality,
)
from config import (
    STATUS_APPROVED,
    STATUS_INDETERMINATE,
    STATUS_REJECTED,
    QCSettings,
    get_class_metadata_map,
    get_logger,
    load_qc_settings,
)

logger = get_logger("smartvision.detector")


@dataclass
class InspectionResult:
    """Resultado completo de uma inspeção individual."""

    inspection_id: str
    timestamp: str
    overall_status: str
    decision_reason: str
    detections: list[dict[str, Any]]
    low_confidence_detections: list[dict[str, Any]]
    defect_count: int
    defect_types: list[str]
    max_confidence: float
    avg_confidence: float
    processing_time_ms: float
    model_version: str
    is_demo_mode: bool
    source: str
    image_hash: str
    original_image: np.ndarray | None = None
    analyzed_image: np.ndarray | None = None
    original_image_path: str = ""
    analyzed_image_path: str = ""
    quality_report: ImageQualityReport | None = None
    error_message: str = ""

    def to_record_dict(self) -> dict[str, Any]:
        """Converte resultado para dicionário compatível com SQLite e relatórios."""
        return {
            "inspection_id": self.inspection_id,
            "timestamp": self.timestamp,
            "overall_status": self.overall_status,
            "decision_reason": self.decision_reason,
            "detections": self.detections,
            "defect_count": self.defect_count,
            "defect_types": self.defect_types,
            "max_confidence": round(self.max_confidence, 4),
            "avg_confidence": round(self.avg_confidence, 4),
            "processing_time_ms": round(self.processing_time_ms, 2),
            "model_version": self.model_version,
            "is_demo_mode": self.is_demo_mode,
            "source": self.source,
            "image_hash": self.image_hash,
            "original_image_path": self.original_image_path,
            "analyzed_image_path": self.analyzed_image_path,
            "quality_report": self.quality_report.to_dict() if self.quality_report else {},
            "error_message": self.error_message,
        }


def classify_inspection(
    confirmed_detections: list[dict[str, Any]],
    low_conf_detections: list[dict[str, Any]],
    quality_report: ImageQualityReport,
    settings: QCSettings,
) -> tuple[str, str]:
    """Define a classificação final da peça respeitando critérios e confiança."""
    if not quality_report.is_valid:
        return (
            STATUS_INDETERMINATE,
            "Imagem reprovada na verificação técnica: " + "; ".join(quality_report.issues),
        )

    critical_found = [
        d["class_name"]
        for d in confirmed_detections
        if d["class_name"] in settings.critical_classes
    ]
    if critical_found:
        unique_crit = ", ".join(sorted(set(critical_found)))
        return (
            STATUS_REJECTED,
            f"Defeito(s) crítico(s) detectado(s): {unique_crit}.",
        )

    if len(confirmed_detections) > settings.max_defects_allowed:
        return (
            STATUS_REJECTED,
            f"Detectados {len(confirmed_detections)} defeito(s) (máximo permitido: {settings.max_defects_allowed}).",
        )

    if len(confirmed_detections) == 0 and len(low_conf_detections) > 0:
        return (
            STATUS_INDETERMINATE,
            f"{len(low_conf_detections)} ocorrência(s) com confiança abaixo do limite ({settings.confidence_threshold:.0%}); requer revisão.",
        )

    if len(confirmed_detections) > 0:
        return (
            STATUS_APPROVED,
            f"{len(confirmed_detections)} anomalia(s) dentro da tolerância configurada (máximo: {settings.max_defects_allowed}).",
        )

    return (
        STATUS_APPROVED,
        "Nenhum defeito relevante detectado dentro dos critérios de qualidade.",
    )


class DefectDetector:
    """Motor de inferência industrial para detecção e localização de defeitos."""

    def __init__(self) -> None:
        self._model: Any = None
        self._loaded_version: str = ""
        self._loaded_weights_path: str = ""
        self.load_error: str = ""

    @property
    def is_model_loaded(self) -> bool:
        return self._model is not None

    @property
    def loaded_version(self) -> str:
        return self._loaded_version or "Nenhum modelo treinado carregado"

    def ensure_active_model_loaded(self) -> bool:
        """Verifica e carrega automaticamente o modelo ativo configurado no ModelManager."""
        active = get_active_model()
        if active is None:
            self._model = None
            self._loaded_version = ""
            self._loaded_weights_path = ""
            self.load_error = (
                "Nenhum modelo treinado ativo. Treine um modelo com imagens anotadas na aba 'Treinamento & IA'."
            )
            return False

        weights_path = str(active.get("weights_path", ""))
        version = str(active.get("version", ""))

        if self._model is not None and self._loaded_weights_path == weights_path:
            return True

        return self.load_weights(weights_path, version=version)

    def load_weights(self, weights_path: str | Path, version: str = "custom") -> bool:
        """Carrega pesos YOLO (.pt) com tratamento de exceções e validação de arquivo."""
        path = Path(weights_path)
        if not path.is_file():
            self._model = None
            self._loaded_version = ""
            self._loaded_weights_path = ""
            self.load_error = f"Arquivo de pesos não encontrado: {path}"
            logger.error(self.load_error)
            return False

        try:
            from ultralytics import YOLO

            self._model = YOLO(str(path))
            self._loaded_version = version
            self._loaded_weights_path = str(path)
            self.load_error = ""
            logger.info("Modelo YOLO carregado: %s (%s)", version, path)
            return True
        except Exception as exc:
            self._model = None
            self._loaded_version = ""
            self._loaded_weights_path = ""
            self.load_error = f"Erro ao carregar modelo YOLO: {exc}"
            logger.exception(self.load_error)
            return False

    def inspect_bytes(
        self,
        raw_bytes: bytes,
        source: str = "ESP32-CAM",
        settings: QCSettings | None = None,
        save_files: bool = True,
        demo_mode: bool = False,
    ) -> InspectionResult:
        """Executa pipeline completo a partir dos bytes brutos recebidos da câmera ou arquivo."""
        t0 = time.perf_counter()
        settings = settings or load_qc_settings()
        inspection_id = f"INSP-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:5].upper()}"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        img_hash = compute_image_hash(raw_bytes) if raw_bytes else ""

        image, decode_err = decode_image_bytes(raw_bytes)
        if image is None:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return InspectionResult(
                inspection_id=inspection_id,
                timestamp=timestamp,
                overall_status=STATUS_INDETERMINATE,
                decision_reason=f"Imagem inválida: {decode_err}",
                detections=[],
                low_confidence_detections=[],
                defect_count=0,
                defect_types=[],
                max_confidence=0.0,
                avg_confidence=0.0,
                processing_time_ms=elapsed_ms,
                model_version=self.loaded_version,
                is_demo_mode=False,
                source=source,
                image_hash=img_hash,
                error_message=decode_err,
            )

        return self.inspect_image(
            image=image,
            source=source,
            settings=settings,
            save_files=save_files,
            demo_mode=demo_mode,
            inspection_id=inspection_id,
            timestamp=timestamp,
            image_hash=img_hash,
            t0=t0,
        )

    def inspect_image(
        self,
        image: np.ndarray,
        source: str = "Upload Manual",
        settings: QCSettings | None = None,
        save_files: bool = True,
        demo_mode: bool = False,
        inspection_id: str | None = None,
        timestamp: str | None = None,
        image_hash: str = "",
        t0: float | None = None,
    ) -> InspectionResult:
        """Executa validação OpenCV, inferência YOLO, marcação visual e classificação final."""
        start_time = t0 if t0 is not None else time.perf_counter()
        settings = settings or load_qc_settings()
        inspection_id = (
            inspection_id
            or f"INSP-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:5].upper()}"
        )
        timestamp = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if not image_hash:
            ok_enc, buf = cv2.imencode(".jpg", image)
            image_hash = compute_image_hash(buf.tobytes()) if ok_enc else ""

        quality = validate_image_quality(image, settings)
        if not quality.is_valid:
            analyzed = draw_inspection_annotations(image, [], STATUS_INDETERMINATE)
            orig_path, anal_path = ("", "")
            if save_files and settings.auto_save_captures:
                orig_path, anal_path = save_inspection_images(image, analyzed, inspection_id)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return InspectionResult(
                inspection_id=inspection_id,
                timestamp=timestamp,
                overall_status=STATUS_INDETERMINATE,
                decision_reason="Imagem reprovada na verificação técnica: " + "; ".join(quality.issues),
                detections=[],
                low_confidence_detections=[],
                defect_count=0,
                defect_types=[],
                max_confidence=0.0,
                avg_confidence=0.0,
                processing_time_ms=elapsed_ms,
                model_version=self.loaded_version,
                is_demo_mode=False,
                source=source,
                image_hash=image_hash,
                original_image=image,
                analyzed_image=analyzed,
                original_image_path=orig_path,
                analyzed_image_path=anal_path,
                quality_report=quality,
            )

        has_real_model = self.ensure_active_model_loaded()

        if not has_real_model:
            if not demo_mode:
                analyzed = draw_inspection_annotations(image, [], STATUS_INDETERMINATE)
                orig_path, anal_path = ("", "")
                if save_files and settings.auto_save_captures:
                    orig_path, anal_path = save_inspection_images(image, analyzed, inspection_id)
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                return InspectionResult(
                    inspection_id=inspection_id,
                    timestamp=timestamp,
                    overall_status=STATUS_INDETERMINATE,
                    decision_reason=(
                        "Modelo YOLO treinado não disponível. Realize o treinamento com imagens reais anotadas "
                        "ou habilite explicitamente o Modo Demonstração para teste de fluxo."
                    ),
                    detections=[],
                    low_confidence_detections=[],
                    defect_count=0,
                    defect_types=[],
                    max_confidence=0.0,
                    avg_confidence=0.0,
                    processing_time_ms=elapsed_ms,
                    model_version="SEM MODELO TREINADO",
                    is_demo_mode=False,
                    source=source,
                    image_hash=image_hash,
                    original_image=image,
                    analyzed_image=analyzed,
                    original_image_path=orig_path,
                    analyzed_image_path=anal_path,
                    quality_report=quality,
                    error_message=self.load_error,
                )

            return self._run_demo_pipeline_test(
                image=image,
                quality=quality,
                settings=settings,
                inspection_id=inspection_id,
                timestamp=timestamp,
                image_hash=image_hash,
                source=source,
                save_files=save_files,
                start_time=start_time,
            )

        # Inferência real com modelo YOLO treinado
        prepared = preprocess_for_inspection(image, settings)
        h, w = image.shape[:2]
        class_meta = get_class_metadata_map()

        try:
            preds = self._model.predict(
                source=prepared,
                imgsz=int(getattr(settings, "inference_imgsz", 960)),
                conf=max(0.05, float(settings.indeterminate_threshold)),
                iou=float(settings.iou_threshold),
                verbose=False,
            )
        except Exception as exc:
            logger.exception("Erro na inferência YOLO.")
            analyzed = draw_inspection_annotations(image, [], STATUS_INDETERMINATE)
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return InspectionResult(
                inspection_id=inspection_id,
                timestamp=timestamp,
                overall_status=STATUS_INDETERMINATE,
                decision_reason=f"Falha na execução do modelo YOLO: {exc}",
                detections=[],
                low_confidence_detections=[],
                defect_count=0,
                defect_types=[],
                max_confidence=0.0,
                avg_confidence=0.0,
                processing_time_ms=elapsed_ms,
                model_version=self.loaded_version,
                is_demo_mode=False,
                source=source,
                image_hash=image_hash,
                original_image=image,
                analyzed_image=analyzed,
                quality_report=quality,
                error_message=str(exc),
            )

        confirmed: list[dict[str, Any]] = []
        low_conf: list[dict[str, Any]] = []

        if preds:
            res = preds[0]
            names_map = getattr(res, "names", {}) or {}
            boxes = getattr(res, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                xyxy_list = boxes.xyxy.cpu().numpy().tolist()
                conf_list = boxes.conf.cpu().numpy().tolist()
                cls_list = boxes.cls.cpu().numpy().tolist()

                for xyxy, conf_val, cls_idx in zip(xyxy_list, conf_list, cls_list):
                    cls_name = str(names_map.get(int(cls_idx), f"classe_{int(cls_idx)}"))
                    if settings.enabled_classes and cls_name not in settings.enabled_classes:
                        continue

                    x1, y1, x2, y2 = [float(v) for v in xyxy]
                    cx = ((x1 + x2) / 2.0) / max(1, w)
                    cy = ((y1 + y2) / 2.0) / max(1, h)
                    bw = (x2 - x1) / max(1, w)
                    bh = (y2 - y1) / max(1, h)

                    det_item = {
                        "class_id": int(cls_idx),
                        "class_name": cls_name,
                        "display_label": class_meta.get(cls_name, {}).get(
                            "label", cls_name.upper()
                        ),
                        "confidence": round(float(conf_val), 4),
                        "bbox_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                        "bbox_norm": [round(cx, 4), round(cy, 4), round(bw, 4), round(bh, 4)],
                    }
                    if float(conf_val) >= settings.confidence_threshold:
                        confirmed.append(det_item)
                    elif float(conf_val) >= settings.indeterminate_threshold:
                        low_conf.append(det_item)

        overall_status, reason = classify_inspection(confirmed, low_conf, quality, settings)
        analyzed = draw_inspection_annotations(
            image,
            confirmed,
            overall_status,
            candidate_detections=low_conf,
        )

        orig_path, anal_path = ("", "")
        if save_files and settings.auto_save_captures:
            orig_path, anal_path = save_inspection_images(image, analyzed, inspection_id)

        confs = [d["confidence"] for d in confirmed]
        max_conf = max(confs) if confs else (max((d["confidence"] for d in low_conf), default=0.0))
        avg_conf = (sum(confs) / len(confs)) if confs else 0.0
        defect_types = sorted({d["class_name"] for d in confirmed})
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return InspectionResult(
            inspection_id=inspection_id,
            timestamp=timestamp,
            overall_status=overall_status,
            decision_reason=reason,
            detections=confirmed,
            low_confidence_detections=low_conf,
            defect_count=len(confirmed),
            defect_types=defect_types,
            max_confidence=max_conf,
            avg_confidence=avg_conf,
            processing_time_ms=elapsed_ms,
            model_version=self.loaded_version,
            is_demo_mode=False,
            source=source,
            image_hash=image_hash,
            original_image=image,
            analyzed_image=analyzed,
            original_image_path=orig_path,
            analyzed_image_path=anal_path,
            quality_report=quality,
        )

    def _run_demo_pipeline_test(
        self,
        image: np.ndarray,
        quality: ImageQualityReport,
        settings: QCSettings,
        inspection_id: str,
        timestamp: str,
        image_hash: str,
        source: str,
        save_files: bool,
        start_time: float,
    ) -> InspectionResult:
        """Modo de demonstração explícito para testar pipeline sem pesos YOLO treinados.

        NÃO gera detecções falsas de defeitos: retorna estado INDETERMINADA deixando claro
        que não há modelo treinado e apenas valida captura, OpenCV, banco e relatório.
        """
        analyzed = draw_inspection_annotations(image, [], STATUS_INDETERMINATE)
        orig_path, anal_path = ("", "")
        if save_files and settings.auto_save_captures:
            orig_path, anal_path = save_inspection_images(image, analyzed, inspection_id)

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return InspectionResult(
            inspection_id=inspection_id,
            timestamp=timestamp,
            overall_status=STATUS_INDETERMINATE,
            decision_reason=(
                "[MODO DEMONSTRAÇÃO] Sem modelo YOLO treinado. Fluxo de captura, validação OpenCV, "
                "armazenamento e relatório testado sem inferência real de defeitos."
            ),
            detections=[],
            low_confidence_detections=[],
            defect_count=0,
            defect_types=[],
            max_confidence=0.0,
            avg_confidence=0.0,
            processing_time_ms=elapsed_ms,
            model_version="DEMO (SEM PESOS TREINADOS)",
            is_demo_mode=True,
            source=source,
            image_hash=image_hash,
            original_image=image,
            analyzed_image=analyzed,
            original_image_path=orig_path,
            analyzed_image_path=anal_path,
            quality_report=quality,
        )
