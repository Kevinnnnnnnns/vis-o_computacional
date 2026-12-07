"""Gerenciador de versões, registro e seleção de modelos YOLO treinados."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from config import ACTIVE_MODEL_META_PATH, BASE_DIR, MODELS_DIR, get_logger

logger = get_logger("smartvision.model_manager")

REGISTRY_PATH = MODELS_DIR / "registry.json"


def _resolve_weights_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else (BASE_DIR / path).resolve()


def _load_registry() -> list[dict[str, Any]]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if not REGISTRY_PATH.exists():
        return []
    try:
        data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _save_registry(entries: list[dict[str, Any]]) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(
        json.dumps(entries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def list_models() -> list[dict[str, Any]]:
    """Lista todas as versões de modelos registradas, verificando existência dos pesos."""
    entries = _load_registry()
    active = get_active_model()
    active_version = active.get("version") if active else None

    result: list[dict[str, Any]] = []
    for entry in entries:
        item = dict(entry)
        weights_path = _resolve_weights_path(item.get("weights_path", ""))
        item["weights_exists"] = weights_path.is_file()
        item["is_active"] = item.get("version") == active_version
        result.append(item)

    result.sort(key=lambda m: m.get("created_at", ""), reverse=True)
    return result


def register_trained_model(
    version: str,
    weights_source: str | Path,
    base_architecture: str,
    classes: list[str],
    epochs: int,
    metrics: dict[str, Any],
    notes: str = "",
    set_active: bool = True,
    training_data: dict[str, Any] | None = None,
    evaluation_status: str = "experimental",
) -> dict[str, Any]:
    """Armazena pesos treinados em models/<version>/best.pt e registra metadados."""
    src = Path(weights_source)
    if not src.is_file():
        raise FileNotFoundError(f"Arquivo de pesos não encontrado: {src}")

    version_dir = MODELS_DIR / version
    version_dir.mkdir(parents=True, exist_ok=True)
    dest_weights = version_dir / "best.pt"
    if src.resolve() != dest_weights.resolve():
        shutil.copy2(src, dest_weights)

    entry: dict[str, Any] = {
        "version": version,
        "weights_path": dest_weights.relative_to(BASE_DIR).as_posix(),
        "base_architecture": base_architecture,
        "classes": classes,
        "epochs": epochs,
        "metrics": metrics,
        "notes": notes,
        "training_data": training_data or {},
        "evaluation_status": evaluation_status,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    entries = [e for e in _load_registry() if e.get("version") != version]
    entries.append(entry)
    _save_registry(entries)

    if set_active:
        set_active_model(version)

    logger.info("Modelo registrado: %s (%s)", version, dest_weights)
    return entry


def set_active_model(version: str) -> tuple[bool, str]:
    """Define qual modelo treinado será utilizado na estação de inspeção."""
    entries = _load_registry()
    match = next((e for e in entries if e.get("version") == version), None)
    if match is None:
        return False, f"Versão '{version}' não encontrada no registro."

    weights_path = _resolve_weights_path(match.get("weights_path", ""))
    if not weights_path.is_file():
        return False, f"Arquivo de pesos ausente em disco: {weights_path}"

    ACTIVE_MODEL_META_PATH.write_text(
        json.dumps(match, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Modelo ativo atualizado para %s.", version)
    return True, f"Modelo '{version}' ativado com sucesso."


def get_active_model() -> dict[str, Any] | None:
    """Retorna metadados do modelo ativo somente se o arquivo de pesos existir."""
    if not ACTIVE_MODEL_META_PATH.exists():
        return None
    try:
        data = json.loads(ACTIVE_MODEL_META_PATH.read_text(encoding="utf-8"))
        weights_path = _resolve_weights_path(data.get("weights_path", ""))
        if not weights_path.is_file():
            logger.warning("Pesos do modelo ativo não encontrados: %s", weights_path)
            return None
        return data
    except (OSError, json.JSONDecodeError):
        return None


def clear_active_model() -> None:
    """Remove o ponteiro de modelo ativo."""
    if ACTIVE_MODEL_META_PATH.exists():
        ACTIVE_MODEL_META_PATH.unlink()


def delete_model_version(version: str) -> bool:
    """Remove uma versão registrada e seus arquivos em models/<version>."""
    entries = _load_registry()
    remaining = [e for e in entries if e.get("version") != version]
    if len(remaining) == len(entries):
        return False
    _save_registry(remaining)

    active = get_active_model()
    if active and active.get("version") == version:
        clear_active_model()

    version_dir = MODELS_DIR / version
    if version_dir.exists() and version_dir.is_dir():
        shutil.rmtree(version_dir, ignore_errors=True)
    return True
