"""Módulo de processamento, validação e anotação visual de imagens com OpenCV."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import (
    ANALYZED_CAPTURES_DIR,
    INDUSTRIAL_COLORS,
    ORIGINAL_CAPTURES_DIR,
    STATUS_APPROVED,
    STATUS_INDETERMINATE,
    STATUS_REJECTED,
    QCSettings,
    get_class_metadata_map,
    get_logger,
    hex_to_bgr,
    load_qc_settings,
)

logger = get_logger("smartvision.processing")


@dataclass
class ImageQualityReport:
    """Resultado da verificação técnica da imagem capturada."""

    is_valid: bool
    width: int
    height: int
    brightness: float
    contrast: float
    sharpness: float
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "width": self.width,
            "height": self.height,
            "brightness": round(self.brightness, 2),
            "contrast": round(self.contrast, 2),
            "sharpness": round(self.sharpness, 2),
            "issues": self.issues,
        }


def compute_image_hash(raw_bytes: bytes) -> str:
    """Calcula SHA-256 dos bytes da imagem para controle de duplicidade."""
    return hashlib.sha256(raw_bytes).hexdigest()


def decode_image_bytes(raw_bytes: bytes) -> tuple[np.ndarray | None, str]:
    """Decodifica bytes JPEG/PNG em matriz BGR OpenCV com validação de integridade."""
    if not raw_bytes or len(raw_bytes) < 32:
        return None, "Buffer de imagem vazio ou truncado."

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        return None, "Falha ao decodificar imagem (arquivo inválido ou corrompido)."

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    elif img.ndim != 3 or img.shape[2] != 3:
        return None, f"Formato de canais incompatível: {img.shape}."

    return img, ""


def load_image_file(path: str | Path) -> tuple[np.ndarray | None, str]:
    """Lê imagem do disco suportando caminhos com caracteres especiais/Unicode."""
    file_path = Path(path)
    if not file_path.exists():
        return None, f"Arquivo não encontrado: {file_path}"
    try:
        raw = file_path.read_bytes()
        return decode_image_bytes(raw)
    except OSError as exc:
        return None, f"Erro ao ler imagem: {exc}"


def validate_image_quality(
    image: np.ndarray | None,
    settings: QCSettings | None = None,
) -> ImageQualityReport:
    """Avalia resolução, nitidez, brilho e contraste antes da inferência."""
    if settings is None:
        settings = load_qc_settings()

    if image is None or image.size == 0 or image.ndim < 2:
        return ImageQualityReport(
            is_valid=False,
            width=0,
            height=0,
            brightness=0.0,
            contrast=0.0,
            sharpness=0.0,
            issues=["Imagem nula ou vazia."],
        )

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    issues: list[str] = []
    if width < settings.min_width or height < settings.min_height:
        issues.append(
            f"Resolução insuficiente ({width}x{height}; mínimo {settings.min_width}x{settings.min_height})."
        )
    if brightness < settings.min_brightness:
        issues.append(
            f"Imagem excessivamente escura (brilho={brightness:.1f} < {settings.min_brightness:.1f})."
        )
    if brightness > settings.max_brightness:
        issues.append(
            f"Imagem superexposta/estourada (brilho={brightness:.1f} > {settings.max_brightness:.1f})."
        )
    if contrast < 5.0:
        issues.append("Imagem uniforme ou sem contraste (possível falha no sensor).")
    if sharpness < settings.min_sharpness:
        issues.append(
            f"Imagem desfocada (nitidez={sharpness:.1f} < {settings.min_sharpness:.1f})."
        )

    return ImageQualityReport(
        is_valid=len(issues) == 0,
        width=width,
        height=height,
        brightness=brightness,
        contrast=contrast,
        sharpness=sharpness,
        issues=issues,
    )


def preprocess_for_inspection(
    image: np.ndarray,
    settings: QCSettings | None = None,
) -> np.ndarray:
    """Aplica pré-processamento opcional preservando fidelidade visual."""
    if settings is None:
        settings = load_qc_settings()

    processed = image.copy()

    if settings.denoise_image:
        processed = cv2.bilateralFilter(processed, d=5, sigmaColor=35, sigmaSpace=35)

    if settings.enhance_contrast_clahe:
        lab = cv2.cvtColor(processed, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        processed = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    return processed


def _draw_corner_accents(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    """Desenha cantoneiras industriais nos vértices da bounding box."""
    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)
    corner_len = max(8, min(22, int(min(box_w, box_h) * 0.25)))
    t = thickness + 1

    # Superior esquerdo
    cv2.line(img, (x1, y1), (x1 + corner_len, y1), color, t)
    cv2.line(img, (x1, y1), (x1, y1 + corner_len), color, t)
    # Superior direito
    cv2.line(img, (x2, y1), (x2 - corner_len, y1), color, t)
    cv2.line(img, (x2, y1), (x2, y1 + corner_len), color, t)
    # Inferior esquerdo
    cv2.line(img, (x1, y2), (x1 + corner_len, y2), color, t)
    cv2.line(img, (x1, y2), (x1, y2 - corner_len), color, t)
    # Inferior direito
    cv2.line(img, (x2, y2), (x2 - corner_len, y2), color, t)
    cv2.line(img, (x2, y2), (x2, y2 - corner_len), color, t)


def draw_inspection_annotations(
    image: np.ndarray,
    detections: list[dict[str, Any]],
    overall_status: str,
    include_status_banner: bool = True,
    candidate_detections: list[dict[str, Any]] | None = None,
) -> np.ndarray:
    """Desenha defeitos confirmados e regiões suspeitas com estilos distintos."""
    annotated = image.copy()
    overlay = image.copy()
    h, w = annotated.shape[:2]
    class_meta = get_class_metadata_map()
    candidate_detections = candidate_detections or []

    scale = max(0.45, min(1.0, w / 900.0))
    box_thickness = max(2, int(round(2.5 * scale)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.48, 0.58 * scale)
    font_thickness = max(1, int(round(1.6 * scale)))

    # 1. Preenchimento translúcido nas regiões com defeito
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        cls_name = det["class_name"]
        hex_color = class_meta.get(cls_name, {}).get("color_hex", "#EF4444")
        bgr = hex_to_bgr(hex_color)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), bgr, -1)

    cv2.addWeighted(overlay, 0.18, annotated, 0.82, 0, annotated)

    # 2. Contorno preciso + etiqueta técnica com confiança
    for idx, det in enumerate(detections, start=1):
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        cls_name = det["class_name"]
        conf_pct = det["confidence"] * 100.0
        meta = class_meta.get(cls_name, {})
        label_prefix = meta.get("label", cls_name.upper())
        hex_color = meta.get("color_hex", "#EF4444")
        bgr = hex_to_bgr(hex_color)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), bgr, box_thickness)
        _draw_corner_accents(annotated, x1, y1, x2, y2, bgr, box_thickness)

        label_text = f"#{idx} {label_prefix} | {conf_pct:.1f}%"
        (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, font_thickness)
        pad_x, pad_y = 6, 5

        label_y2 = y1 - 4
        label_y1 = label_y2 - th - pad_y * 2
        if label_y1 < 0:
            label_y1 = y1 + 4
            label_y2 = label_y1 + th + pad_y * 2

        label_x1 = max(0, min(x1, w - tw - pad_x * 2 - 2))
        label_x2 = min(w - 1, label_x1 + tw + pad_x * 2)

        cv2.rectangle(annotated, (label_x1, label_y1), (label_x2, label_y2), bgr, -1)
        cv2.putText(
            annotated,
            label_text,
            (label_x1 + pad_x, label_y2 - pad_y - baseline // 2 + 2),
            font,
            font_scale,
            (255, 255, 255),
            font_thickness,
            cv2.LINE_AA,
        )

    # 3. Regiões abaixo da confiança de confirmação continuam visíveis como suspeitas.
    suspect_color = (0, 165, 255)  # laranja em BGR
    for det in candidate_detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        for yy in (y1, y2):
            for start in range(x1, x2, 16):
                cv2.line(annotated, (start, yy), (min(start + 8, x2), yy), suspect_color, box_thickness)
        for xx in (x1, x2):
            for start in range(y1, y2, 16):
                cv2.line(annotated, (xx, start), (xx, min(start + 8, y2)), suspect_color, box_thickness)

        conf_pct = float(det.get("confidence", 0.0)) * 100.0
        class_name = str(det.get("class_name", "defeito")).replace("_", " ").upper()
        label_text = f"SUSPEITA: {class_name} {conf_pct:.0f}%"
        (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, font_thickness)
        label_y2 = max(th + 10, y1 - 4)
        label_y1 = label_y2 - th - 8
        label_x1 = max(0, min(x1, w - tw - 12))
        cv2.rectangle(annotated, (label_x1, label_y1), (min(w - 1, label_x1 + tw + 12), label_y2), suspect_color, -1)
        cv2.putText(
            annotated,
            label_text,
            (label_x1 + 6, label_y2 - 5 - baseline // 2),
            font,
            font_scale,
            (20, 24, 32),
            font_thickness,
            cv2.LINE_AA,
        )

    # 4. Tarja discreta de status industrial no topo da imagem analisada
    if include_status_banner:
        status_hex = {
            STATUS_APPROVED: INDUSTRIAL_COLORS["approved"],
            STATUS_REJECTED: INDUSTRIAL_COLORS["rejected"],
            STATUS_INDETERMINATE: INDUSTRIAL_COLORS["indeterminate"],
        }.get(overall_status, INDUSTRIAL_COLORS["primary_blue"])
        status_bgr = hex_to_bgr(status_hex)

        banner_text = f"SMARTVISION QC | {overall_status} | DEFEITOS: {len(detections)}"
        if candidate_detections:
            banner_text += f" | SUSPEITAS: {len(candidate_detections)}"
        b_scale = max(0.45, 0.55 * scale)
        (btw, bth), _ = cv2.getTextSize(banner_text, font, b_scale, font_thickness)
        bx1, by1 = 10, 10
        bx2 = min(w - 10, bx1 + btw + 20)
        by2 = by1 + bth + 16

        banner_overlay = annotated.copy()
        cv2.rectangle(banner_overlay, (bx1, by1), (bx2, by2), (17, 24, 39), -1)
        cv2.addWeighted(banner_overlay, 0.80, annotated, 0.20, 0, annotated)
        cv2.rectangle(annotated, (bx1, by1), (bx1 + 6, by2), status_bgr, -1)
        cv2.rectangle(annotated, (bx1, by1), (bx2, by2), status_bgr, 1)
        cv2.putText(
            annotated,
            banner_text,
            (bx1 + 14, by2 - 8),
            font,
            b_scale,
            (248, 250, 252),
            font_thickness,
            cv2.LINE_AA,
        )

    return annotated


def save_inspection_images(
    original: np.ndarray,
    analyzed: np.ndarray,
    inspection_id: str,
) -> tuple[str, str]:
    """Salva as imagens original e analisada em disco e retorna seus caminhos."""
    ORIGINAL_CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
    ANALYZED_CAPTURES_DIR.mkdir(parents=True, exist_ok=True)

    orig_path = ORIGINAL_CAPTURES_DIR / f"{inspection_id}_orig.jpg"
    anal_path = ANALYZED_CAPTURES_DIR / f"{inspection_id}_anal.jpg"

    cv2.imwrite(str(orig_path), original, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(anal_path), analyzed, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return str(orig_path), str(anal_path)
