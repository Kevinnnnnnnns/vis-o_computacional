"""Módulo de gerenciamento, validação, anotação e Data Augmentation do dataset YOLO."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from config import (
    BASE_DIR,
    DATASET_DIR,
    DATASET_YAML_PATH,
    get_class_names,
    get_logger,
)

logger = get_logger("smartvision.dataset")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")
SOURCE_METADATA_PATH = DATASET_DIR / "source_metadata.json"
SOURCE_TYPES = {"real", "synthetic", "unknown"}


def _load_source_metadata() -> dict[str, str]:
    try:
        value = json.loads(SOURCE_METADATA_PATH.read_text(encoding="utf-8"))
        sources = value.get("sources", {}) if isinstance(value, dict) else {}
        return {str(key): str(source) for key, source in sources.items()}
    except (OSError, json.JSONDecodeError, AttributeError):
        return {}


def _save_source_metadata(sources: dict[str, str]) -> None:
    SOURCE_METADATA_PATH.write_text(
        json.dumps({"schema_version": 1, "sources": sources}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def get_image_source(image_path: str | Path) -> str:
    path = Path(image_path)
    key = f"{path.parent.name}/{path.stem}"
    source = _load_source_metadata().get(key, "unknown")
    return source if source in SOURCE_TYPES else "unknown"


def set_image_source(image_path: str | Path, source_type: str) -> None:
    if source_type not in SOURCE_TYPES:
        source_type = "unknown"
    path = Path(image_path)
    key = f"{path.parent.name}/{path.stem}"
    sources = _load_source_metadata()
    sources[key] = source_type
    _save_source_metadata(sources)


def _move_image_source(old_path: Path, new_path: Path) -> None:
    sources = _load_source_metadata()
    old_key = f"{old_path.parent.name}/{old_path.stem}"
    source = sources.pop(old_key, None)
    if source:
        sources[f"{new_path.parent.name}/{new_path.stem}"] = source
        _save_source_metadata(sources)


def ensure_dataset_structure() -> None:
    """Garante as pastas images/{train,val,test} e labels/{train,val,test}."""
    for split in SPLITS:
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)


def generate_dataset_yaml(classes: list[str] | None = None) -> Path:
    """Gera ou atualiza dataset/dataset.yaml compatível com Ultralytics YOLO."""
    ensure_dataset_structure()
    class_names = classes if classes is not None else get_class_names()
    payload = {
        "path": DATASET_DIR.relative_to(BASE_DIR).as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(class_names),
        "names": {idx: name for idx, name in enumerate(class_names)},
    }
    DATASET_YAML_PATH.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return DATASET_YAML_PATH


def parse_yolo_label_file(label_path: Path) -> list[dict[str, float | int]]:
    """Lê um arquivo de anotação YOLO (.txt) para lista estruturada."""
    if not label_path.exists():
        return []
    boxes: list[dict[str, float | int]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        try:
            cls_id = int(parts[0])
            xc, yc, bw, bh = [float(v) for v in parts[1:]]
            boxes.append(
                {
                    "class_id": cls_id,
                    "x_center": xc,
                    "y_center": yc,
                    "width": bw,
                    "height": bh,
                }
            )
        except ValueError:
            continue
    return boxes


def save_yolo_annotations(
    image_path: Path,
    annotations: list[dict[str, float | int]],
) -> Path:
    """Salva anotações YOLO (.txt) correspondentes a uma imagem do dataset."""
    ensure_dataset_structure()
    # Determina o split a partir do caminho da imagem
    split = image_path.parent.name
    if split not in SPLITS:
        split = "train"
    label_path = DATASET_DIR / "labels" / split / f"{image_path.stem}.txt"

    lines: list[str] = []
    for box in annotations:
        cls_id = int(box["class_id"])
        xc = max(0.0, min(1.0, float(box["x_center"])))
        yc = max(0.0, min(1.0, float(box["y_center"])))
        bw = max(0.001, min(1.0, float(box["width"])))
        bh = max(0.001, min(1.0, float(box["height"])))
        lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return label_path


def add_image_to_dataset(
    image_bytes: bytes,
    filename: str,
    split: str = "train",
    annotations: list[dict[str, float | int]] | None = None,
    source_type: str = "unknown",
) -> tuple[Path, Path]:
    """Adiciona uma imagem (e opcionalmente suas anotações) a um split do dataset."""
    ensure_dataset_structure()
    if split not in SPLITS:
        split = "train"

    safe_name = Path(filename).name
    stem = Path(safe_name).stem
    ext = Path(safe_name).suffix.lower()
    if ext not in IMAGE_EXTENSIONS:
        ext = ".jpg"

    img_dir = DATASET_DIR / "images" / split
    lbl_dir = DATASET_DIR / "labels" / split

    target_img = img_dir / f"{stem}{ext}"
    counter = 1
    while target_img.exists():
        target_img = img_dir / f"{stem}_{counter}{ext}"
        counter += 1

    target_img.write_bytes(image_bytes)
    target_lbl = lbl_dir / f"{target_img.stem}.txt"
    if annotations is not None:
        save_yolo_annotations(target_img, annotations)
    else:
        target_lbl.write_text("", encoding="utf-8")

    set_image_source(target_img, source_type)

    generate_dataset_yaml()
    return target_img, target_lbl


def import_label_file_for_image(
    image_path: Path,
    label_content: str,
) -> tuple[bool, str]:
    """Importa e valida um arquivo .txt gerado por LabelImg/CVAT para uma imagem."""
    class_names = get_class_names()
    lines = [ln.strip() for ln in label_content.splitlines() if ln.strip()]
    parsed: list[dict[str, float | int]] = []

    for idx, ln in enumerate(lines, start=1):
        parts = ln.split()
        if len(parts) != 5:
            return False, f"Linha {idx} inválida (esperado 5 valores YOLO): '{ln}'"
        try:
            cls_id = int(parts[0])
            xc, yc, bw, bh = [float(x) for x in parts[1:]]
        except ValueError:
            return False, f"Linha {idx} contém valores não numéricos."

        if cls_id < 0 or cls_id >= len(class_names):
            return (
                False,
                f"Linha {idx}: class_id={cls_id} fora do intervalo (0..{len(class_names)-1}).",
            )
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            return False, f"Linha {idx}: coordenadas normalizadas fora de [0, 1]."

        parsed.append(
            {
                "class_id": cls_id,
                "x_center": xc,
                "y_center": yc,
                "width": bw,
                "height": bh,
            }
        )

    save_yolo_annotations(image_path, parsed)
    return True, f"{len(parsed)} anotação(ões) importada(s) com sucesso."


def list_dataset_samples(split: str | None = None) -> list[dict[str, Any]]:
    """Lista imagens do dataset com contagem de caixas e caminho das anotações."""
    ensure_dataset_structure()
    target_splits = (split,) if split in SPLITS else SPLITS
    samples: list[dict[str, Any]] = []
    source_metadata = _load_source_metadata()

    for sp in target_splits:
        img_dir = DATASET_DIR / "images" / sp
        lbl_dir = DATASET_DIR / "labels" / sp
        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            boxes = parse_yolo_label_file(lbl_path)
            samples.append(
                {
                    "split": sp,
                    "filename": img_path.name,
                    "image_path": str(img_path),
                    "label_path": str(lbl_path),
                    "has_label_file": lbl_path.exists(),
                    "annotation_count": len(boxes),
                    "annotations": boxes,
                    "source_type": source_metadata.get(f"{sp}/{img_path.stem}", "unknown"),
                }
            )
    return samples


def validate_dataset() -> dict[str, Any]:
    """Executa auditoria completa do dataset YOLO antes de liberar o treinamento."""
    ensure_dataset_structure()
    class_names = get_class_names()
    class_counts = {name: 0 for name in class_names}

    split_stats: dict[str, dict[str, int]] = {}
    errors: list[str] = []
    warnings: list[str] = []

    total_images = 0
    total_annotated_images = 0
    total_boxes = 0
    source_counts = {source: 0 for source in SOURCE_TYPES}
    real_test_defect_images = 0
    source_metadata = _load_source_metadata()

    for sp in SPLITS:
        img_dir = DATASET_DIR / "images" / sp
        lbl_dir = DATASET_DIR / "labels" / sp

        images = [
            p for p in img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        labels = [p for p in lbl_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"]

        img_stems = {p.stem for p in images}
        lbl_stems = {p.stem for p in labels}

        orphan_labels = lbl_stems - img_stems
        for stem in sorted(orphan_labels):
            warnings.append(f"[{sp}] Rótulo sem imagem correspondente: {stem}.txt")

        sp_boxes = 0
        sp_annotated = 0
        for img_path in images:
            source_type = source_metadata.get(f"{sp}/{img_path.stem}", "unknown")
            if source_type not in SOURCE_TYPES:
                source_type = "unknown"
            source_counts[source_type] += 1
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                warnings.append(f"[{sp}] Imagem sem arquivo .txt: {img_path.name}")
                continue
            raw_lines = [
                ln.strip()
                for ln in lbl_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            if not raw_lines:
                continue
            sp_annotated += 1
            if sp == "test" and source_type == "real":
                real_test_defect_images += 1
            for line_no, ln in enumerate(raw_lines, start=1):
                parts = ln.split()
                if len(parts) != 5:
                    errors.append(
                        f"[{sp}] {lbl_path.name}:{line_no} formato inválido ({len(parts)} colunas)."
                    )
                    continue
                try:
                    cid = int(parts[0])
                    xc, yc, bw, bh = [float(v) for v in parts[1:]]
                except ValueError:
                    errors.append(f"[{sp}] {lbl_path.name}:{line_no} valor não numérico.")
                    continue
                if cid < 0 or cid >= len(class_names):
                    errors.append(
                        f"[{sp}] {lbl_path.name}:{line_no} classe {cid} inexistente."
                    )
                    continue
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    errors.append(
                        f"[{sp}] {lbl_path.name}:{line_no} bounding box fora do intervalo [0,1]."
                    )
                    continue

                class_counts[class_names[cid]] += 1
                sp_boxes += 1

        total_images += len(images)
        total_annotated_images += sp_annotated
        total_boxes += sp_boxes
        split_stats[sp] = {
            "images": len(images),
            "annotated_images": sp_annotated,
            "boxes": sp_boxes,
        }

    if total_images == 0:
        errors.append("Dataset vazio: nenhuma imagem encontrada em dataset/images/.")
    elif total_boxes == 0:
        errors.append(
            "Nenhuma região defeituosa anotada encontrada. Imagens sem defeitos não bastam para treinar detecção de defeitos."
        )

    if split_stats["train"]["images"] == 0:
        errors.append("Conjunto 'train' não possui imagens.")
    if split_stats["val"]["images"] == 0:
        errors.append("Conjunto 'val' vazio; adicione imagens separadas de valida??o antes de treinar.")
        warnings.append("Conjunto 'val' vazio; métricas de validação não poderão ser calculadas.")

    if split_stats["val"]["images"] > 0 and split_stats["val"]["boxes"] == 0:
        errors.append("O conjunto 'val' precisa ter ao menos uma imagem com defeito anotado.")

    if source_counts["synthetic"]:
        warnings.append(
            f"Dataset inclui {source_counts['synthetic']} imagem(ns) sintética(s). "
            "Use-as apenas para prototipagem; métricas com imagens sintéticas não validam peças reais."
        )
    if real_test_defect_images == 0:
        warnings.append(
            "Ainda não há imagem real de peça defeituosa anotada no conjunto 'test'. "
            "O desempenho em produção não foi validado."
        )

    missing_classes = [name for name, cnt in class_counts.items() if cnt == 0]
    if missing_classes and total_boxes > 0:
        warnings.append(
            "Classes sem exemplos anotados: " + ", ".join(missing_classes)
        )

    return {
        "valid": len(errors) == 0,
        "ready_for_training": (
            len(errors) == 0
            and split_stats["train"]["boxes"] > 0
            and split_stats["val"]["images"] > 0
            and split_stats["val"]["boxes"] > 0
        ),
        "total_images": total_images,
        "total_annotated_images": total_annotated_images,
        "total_boxes": total_boxes,
        "source_counts": source_counts,
        "real_test_defect_images": real_test_defect_images,
        "splits": split_stats,
        "class_counts": class_counts,
        "errors": errors,
        "warnings": warnings,
    }


def _flip_boxes_horizontal(boxes: list[dict[str, float | int]]) -> list[dict[str, float | int]]:
    return [
        {
            "class_id": b["class_id"],
            "x_center": 1.0 - float(b["x_center"]),
            "y_center": float(b["y_center"]),
            "width": float(b["width"]),
            "height": float(b["height"]),
        }
        for b in boxes
    ]


def _flip_boxes_vertical(boxes: list[dict[str, float | int]]) -> list[dict[str, float | int]]:
    return [
        {
            "class_id": b["class_id"],
            "x_center": float(b["x_center"]),
            "y_center": 1.0 - float(b["y_center"]),
            "width": float(b["width"]),
            "height": float(b["height"]),
        }
        for b in boxes
    ]


def augment_dataset_split(
    split: str = "train",
    copies_per_image: int = 2,
    seed: int = 42,
) -> dict[str, int]:
    """Aplica Data Augmentation com preservação exata das bounding boxes YOLO."""
    ensure_dataset_structure()
    if split not in SPLITS:
        raise ValueError(f"Split inválido: {split}")

    rng = random.Random(seed)
    img_dir = DATASET_DIR / "images" / split
    lbl_dir = DATASET_DIR / "labels" / split

    originals = [
        p
        for p in sorted(img_dir.iterdir())
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and "_aug_" not in p.stem
    ]

    created_images = 0
    created_boxes = 0

    for img_path in originals:
        img = cv2.imdecode(np.frombuffer(img_path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        boxes = parse_yolo_label_file(lbl_path)
        if not boxes:
            continue

        for copy_idx in range(1, copies_per_image + 1):
            aug_img = img.copy()
            aug_boxes = [dict(b) for b in boxes]

            # 1. Espelhamentos geométricos exatos
            flip_mode = rng.choice(["h", "v", "hv", "none"])
            if flip_mode in ("h", "hv"):
                aug_img = cv2.flip(aug_img, 1)
                aug_boxes = _flip_boxes_horizontal(aug_boxes)
            if flip_mode in ("v", "hv"):
                aug_img = cv2.flip(aug_img, 0)
                aug_boxes = _flip_boxes_vertical(aug_boxes)

            # 2. Variação realista de iluminação industrial (brilho/contraste)
            alpha = rng.uniform(0.85, 1.15)
            beta = rng.uniform(-18, 18)
            aug_img = cv2.convertScaleAbs(aug_img, alpha=alpha, beta=beta)

            # 3. Ruído leve ou desfoque sutil opcional
            if rng.random() < 0.35:
                aug_img = cv2.GaussianBlur(aug_img, (3, 3), 0.6)

            out_stem = f"{img_path.stem}_aug_{copy_idx}"
            out_img = img_dir / f"{out_stem}.jpg"
            cv2.imwrite(str(out_img), aug_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            save_yolo_annotations(out_img, aug_boxes)
            set_image_source(out_img, get_image_source(img_path))
            created_images += 1
            created_boxes += len(aug_boxes)

    generate_dataset_yaml()
    return {"source_images": len(originals), "created_images": created_images, "created_boxes": created_boxes}


def delete_dataset_sample(image_path: str | Path) -> bool:
    """Remove uma imagem e sua respectiva anotação do dataset."""
    p = Path(image_path)
    split = p.parent.name
    lbl_path = DATASET_DIR / "labels" / split / f"{p.stem}.txt"
    removed = False
    if p.exists():
        p.unlink()
        removed = True
    if lbl_path.exists():
        lbl_path.unlink()
    sources = _load_source_metadata()
    key = f"{p.parent.name}/{p.stem}"
    if key in sources:
        sources.pop(key)
        _save_source_metadata(sources)
    return removed


def auto_split_unassigned(val_ratio: float = 0.2, test_ratio: float = 0.1) -> dict[str, int]:
    """Redistribui imagens do split train para val/test quando ainda não há validação/teste."""
    ensure_dataset_structure()
    train_img_dir = DATASET_DIR / "images" / "train"
    train_lbl_dir = DATASET_DIR / "labels" / "train"

    train_imgs = [
        p for p in sorted(train_img_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and "_aug_" not in p.stem
    ]
    if len(train_imgs) < 5:
        return {"moved_val": 0, "moved_test": 0}

    rng = random.Random(42)
    rng.shuffle(train_imgs)
    n_val = max(1, int(len(train_imgs) * val_ratio))
    n_test = max(1, int(len(train_imgs) * test_ratio))

    moved_val = 0
    moved_test = 0
    for idx, img_path in enumerate(train_imgs):
        target_split = None
        if idx < n_val:
            target_split = "val"
            moved_val += 1
        elif idx < n_val + n_test:
            target_split = "test"
            moved_test += 1
        if target_split:
            target_img = DATASET_DIR / "images" / target_split / img_path.name
            shutil.move(str(img_path), str(target_img))
            _move_image_source(img_path, target_img)
            lbl = train_lbl_dir / f"{img_path.stem}.txt"
            if lbl.exists():
                shutil.move(str(lbl), str(DATASET_DIR / "labels" / target_split / lbl.name))

    generate_dataset_yaml()
    return {"moved_val": moved_val, "moved_test": moved_test}
