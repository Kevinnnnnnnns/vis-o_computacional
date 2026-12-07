"""Módulo de avaliação quantitativa do modelo YOLO (Precision, Recall, F1, mAP e Matriz de Confusão)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from backend.ai.dataset_manager import generate_dataset_yaml, validate_dataset
from config import DATASET_YAML_PATH, MODELS_DIR, get_logger

logger = get_logger("smartvision.evaluate")


def evaluate_model_weights(
    weights_path: str | Path,
    split: str = "val",
    imgsz: int = 640,
    conf: float = 0.25,
) -> dict[str, Any]:
    """Avalia pesos YOLO reais no conjunto val ou test e retorna métricas completas."""
    weights = Path(weights_path)
    if not weights.is_file():
        raise FileNotFoundError(f"Pesos do modelo não encontrados: {weights}")

    audit = validate_dataset()
    split_count = audit["splits"].get(split, {}).get("images", 0)
    if split_count == 0:
        raise ValueError(
            f"O conjunto '{split}' não contém imagens para avaliação."
        )

    from ultralytics import YOLO

    generate_dataset_yaml()
    model = YOLO(str(weights))
    eval_dir = MODELS_DIR / "eval_runs"
    eval_dir.mkdir(parents=True, exist_ok=True)

    val_results = model.val(
        data=str(DATASET_YAML_PATH),
        split=split,
        imgsz=int(imgsz),
        conf=float(conf),
        project=str(eval_dir),
        name=f"eval_{weights.parent.name}_{split}",
        exist_ok=True,
        verbose=False,
    )

    box = getattr(val_results, "box", None)
    precision = float(getattr(box, "mp", 0.0)) if box is not None else 0.0
    recall = float(getattr(box, "mr", 0.0)) if box is not None else 0.0
    map50 = float(getattr(box, "map50", 0.0)) if box is not None else 0.0
    map50_95 = float(getattr(box, "map", 0.0)) if box is not None else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    names_map = getattr(val_results, "names", {}) or {}
    class_labels = [names_map[k] for k in sorted(names_map.keys())]

    per_class: list[dict[str, Any]] = []
    ap50_list = getattr(box, "ap50", None) if box is not None else None
    p_list = getattr(box, "p", None) if box is not None else None
    r_list = getattr(box, "r", None) if box is not None else None
    ap_class_index = getattr(box, "ap_class_index", None) if box is not None else None

    if ap_class_index is not None:
        for idx_pos, cls_idx in enumerate(ap_class_index):
            cls_name = names_map.get(int(cls_idx), f"classe_{cls_idx}")
            cp = float(p_list[idx_pos]) if p_list is not None and idx_pos < len(p_list) else 0.0
            cr = float(r_list[idx_pos]) if r_list is not None and idx_pos < len(r_list) else 0.0
            cf1 = (2.0 * cp * cr / (cp + cr)) if (cp + cr) > 0 else 0.0
            cap50 = float(ap50_list[idx_pos]) if ap50_list is not None and idx_pos < len(ap50_list) else 0.0
            per_class.append(
                {
                    "class_name": cls_name,
                    "precision": round(cp, 4),
                    "recall": round(cr, 4),
                    "f1_score": round(cf1, 4),
                    "mAP50": round(cap50, 4),
                }
            )

    cm_obj = getattr(val_results, "confusion_matrix", None)
    cm_matrix: list[list[float]] = []
    cm_labels: list[str] = []
    if cm_obj is not None and getattr(cm_obj, "matrix", None) is not None:
        mat = np.asarray(cm_obj.matrix, dtype=float)
        cm_matrix = mat.tolist()
        cm_labels = class_labels + ["background"]

    save_dir = Path(getattr(val_results, "save_dir", eval_dir))
    cm_image_path = save_dir / "confusion_matrix.png"

    return {
        "split": split,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
        "per_class": per_class,
        "confusion_matrix": cm_matrix,
        "confusion_labels": cm_labels,
        "confusion_matrix_image": str(cm_image_path) if cm_image_path.is_file() else None,
    }
