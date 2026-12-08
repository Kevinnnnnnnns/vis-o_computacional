"""Módulo de treinamento e fine-tuning do modelo YOLO para detecção de defeitos."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import torch

from backend.ai.dataset_manager import generate_dataset_yaml, validate_dataset
from backend.ai.model_manager import register_trained_model
from config import DATASET_YAML_PATH, MODELS_DIR, get_class_names, get_logger

logger = get_logger("smartvision.train")

TRAINING_STATUS_PATH = MODELS_DIR / "training_status.json"


def _write_training_status(payload: dict[str, Any]) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TRAINING_STATUS_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def get_training_status() -> dict[str, Any]:
    """Lê o estado mais recente do treinamento."""
    if not TRAINING_STATUS_PATH.exists():
        return {"state": "idle", "epoch": 0, "total_epochs": 0, "history": []}
    try:
        return json.loads(TRAINING_STATUS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"state": "idle", "epoch": 0, "total_epochs": 0, "history": []}


def _parse_results_csv(csv_path: Path) -> list[dict[str, float]]:
    if not csv_path.is_file():
        return []
    rows: list[dict[str, float]] = []
    try:
        with csv_path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                cleaned: dict[str, float] = {}
                for k, v in row.items():
                    key = k.strip()
                    try:
                        cleaned[key] = float(v.strip())
                    except (ValueError, AttributeError):
                        pass
                if cleaned:
                    rows.append(cleaned)
    except OSError:
        pass
    return rows


def train_defect_model(
    base_model: str = "yolo11n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 8,
    lr0: float = 0.01,
    patience: int = 15,
    version_name: str | None = None,
    notes: str = "",
    activate_on_finish: bool = True,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Executa fine-tuning real do YOLO sobre o dataset validado."""
    audit = validate_dataset()
    if not audit["ready_for_training"]:
        reason = "; ".join(audit["errors"]) or "Dataset não está pronto para treinamento."
        raise ValueError(f"Treinamento bloqueado: {reason}")
    source_counts = audit.get(
        "source_counts",
        {"real": 0, "synthetic": 0, "unknown": audit.get("total_images", 0)},
    )

    provenance_note = (
        "Modelo experimental: métricas de validação com dados sintéticos não comprovam desempenho em peças reais. "
        "Exija avaliação separada com imagens reais anotadas antes de uso produtivo."
    )
    notes = f"{notes.strip()}\n{provenance_note}".strip()

    from ultralytics import YOLO

    generate_dataset_yaml()
    class_names = get_class_names()
    version = version_name or f"svqc_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    device = "0" if torch.cuda.is_available() else "cpu"

    history: list[dict[str, Any]] = []
    _write_training_status(
        {
            "state": "running",
            "version": version,
            "base_model": base_model,
            "device": device,
            "epoch": 0,
            "total_epochs": epochs,
            "history": history,
            "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
    )

    model = YOLO(base_model)

    def _on_fit_epoch_end(trainer: Any) -> None:
        epoch_num = int(getattr(trainer, "epoch", 0)) + 1
        metrics = getattr(trainer, "metrics", {}) or {}
        loss_items = getattr(trainer, "tloss", None)

        precision = float(metrics.get("metrics/precision(B)", 0.0))
        recall = float(metrics.get("metrics/recall(B)", 0.0))
        map50 = float(metrics.get("metrics/mAP50(B)", 0.0))
        map50_95 = float(metrics.get("metrics/mAP50-95(B)", 0.0))
        f1 = (
            (2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )

        epoch_entry: dict[str, Any] = {
            "epoch": epoch_num,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "mAP50": round(map50, 4),
            "mAP50_95": round(map50_95, 4),
        }
        if loss_items is not None:
            try:
                vals = [float(x) for x in loss_items]
                if len(vals) >= 2:
                    epoch_entry["box_loss"] = round(vals[0], 4)
                    epoch_entry["cls_loss"] = round(vals[1], 4)
            except (TypeError, ValueError):
                pass

        history.append(epoch_entry)
        status_payload = {
            "state": "running",
            "version": version,
            "base_model": base_model,
            "device": device,
            "epoch": epoch_num,
            "total_epochs": epochs,
            "history": history,
        }
        _write_training_status(status_payload)
        if progress_callback:
            progress_callback(status_payload)

    model.add_callback("on_fit_epoch_end", _on_fit_epoch_end)

    runs_dir = MODELS_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Iniciando treinamento YOLO (%s) | version=%s | epochs=%d | device=%s",
        base_model,
        version,
        epochs,
        device,
    )

    try:
        results = model.train(
            data=str(DATASET_YAML_PATH),
            epochs=int(epochs),
            imgsz=int(imgsz),
            batch=int(batch),
            lr0=float(lr0),
            patience=int(patience),
            project=str(runs_dir),
            name=version,
            exist_ok=True,
            device=device,
            augment=True,
            verbose=False,
        )
    except Exception as exc:
        _write_training_status(
            {
                "state": "failed",
                "version": version,
                "error": str(exc),
                "epoch": len(history),
                "total_epochs": epochs,
                "history": history,
            }
        )
        logger.exception("Erro durante o treinamento YOLO.")
        raise

    save_dir = Path(getattr(results, "save_dir", runs_dir / version))
    best_weights = save_dir / "weights" / "best.pt"
    if not best_weights.is_file():
        last_weights = save_dir / "weights" / "last.pt"
        if last_weights.is_file():
            best_weights = last_weights
        else:
            raise FileNotFoundError(
                f"Pesos treinados não encontrados em {save_dir / 'weights'}"
            )

    csv_history = _parse_results_csv(save_dir / "results.csv")
    final_metrics: dict[str, Any] = {}
    if history:
        last_ep = history[-1]
        final_metrics = {
            "precision": last_ep.get("precision", 0.0),
            "recall": last_ep.get("recall", 0.0),
            "f1_score": last_ep.get("f1_score", 0.0),
            "mAP50": last_ep.get("mAP50", 0.0),
            "mAP50_95": last_ep.get("mAP50_95", 0.0),
        }

    registered = register_trained_model(
        version=version,
        weights_source=best_weights,
        base_architecture=base_model,
        classes=class_names,
        epochs=int(epochs),
        metrics=final_metrics,
        notes=notes,
        set_active=activate_on_finish,
        training_data={
            "source_counts": source_counts,
            "real_test_defect_images": audit.get("real_test_defect_images", 0),
            "imgsz": int(imgsz),
        },
        evaluation_status="experimental",
    )

    # Copia matriz de confusão e gráficos gerados pelo Ultralytics para a pasta da versão
    version_dir = MODELS_DIR / version
    for artifact_name in ("confusion_matrix.png", "confusion_matrix_normalized.png", "results.png", "results.csv"):
        src_art = save_dir / artifact_name
        if src_art.is_file():
            import shutil
            shutil.copy2(src_art, version_dir / artifact_name)

    _write_training_status(
        {
            "state": "completed",
            "version": version,
            "base_model": base_model,
            "device": device,
            "epoch": len(history),
            "total_epochs": epochs,
            "metrics": final_metrics,
            "history": history,
            "csv_rows": len(csv_history),
            "completed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
    )

    return {
        "model": registered,
        "metrics": final_metrics,
        "history": history,
        "save_dir": str(save_dir),
    }
