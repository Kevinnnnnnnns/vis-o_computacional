"""Configurações centrais do sistema SMARTVISION QC.

Define caminhos, classes de defeitos, parâmetros de comunicação serial,
critérios de qualidade industrial, paleta visual e sistema de logs.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

# ==============================================================================
# DIRETÓRIOS DO PROJETO
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent

FIRMWARE_DIR = BASE_DIR / "firmware"
BACKEND_DIR = BASE_DIR / "backend"
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
CAPTURES_DIR = BASE_DIR / "captures"
ORIGINAL_CAPTURES_DIR = CAPTURES_DIR / "original"
ANALYZED_CAPTURES_DIR = CAPTURES_DIR / "analyzed"
REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"
DATA_DIR = BASE_DIR / "data"
DASHBOARD_DIR = BASE_DIR / "dashboard"

DB_PATH = DATA_DIR / "smartvision_qc.db"
SETTINGS_PATH = DATA_DIR / "qc_settings.json"
CLASSES_CONFIG_PATH = DATA_DIR / "defect_classes.json"
ACTIVE_MODEL_META_PATH = MODELS_DIR / "active_model.json"
DATASET_YAML_PATH = DATASET_DIR / "dataset.yaml"

# ==============================================================================
# IDENTIDADE DO SISTEMA E PALETA INDUSTRIAL (INSPIRADA EM AUTOMAÇÃO / WEG)
# ==============================================================================
APP_NAME = "SMARTVISION QC"
APP_SUBTITLE = "Sistema Inteligente de Inspeção de Qualidade Industrial"
APP_VERSION = "1.0.0"

INDUSTRIAL_COLORS = {
    "primary_blue": "#00579D",      # Azul industrial principal
    "deep_blue": "#003B6F",         # Azul corporativo escuro
    "accent_cyan": "#00A3E0",       # Destaque técnico
    "bg_dark": "#0B1220",           # Fundo estação industrial
    "surface_dark": "#111A2E",      # Superfície de cards
    "surface_elevated": "#18233A",  # Superfície elevada
    "border_subtle": "#263654",     # Bordas sutis
    "text_primary": "#F1F5F9",
    "text_muted": "#94A3B8",
    "approved": "#10B981",          # Verde APROVADA
    "rejected": "#EF4444",          # Vermelho REPROVADA
    "indeterminate": "#F59E0B",     # Âmbar INDETERMINADA
}

# ==============================================================================
# PROTOCOLO SERIAL ESP32-CAM
# ==============================================================================
SERIAL_MAGIC_HEADER = b"\xAA\x55SV"
SERIAL_END_MARKER = b"\x55\xAA\x0D\x0A"
PACKET_TYPE_IMAGE = 0x01
PACKET_TYPE_STATUS = 0x02
PACKET_TYPE_ACK = 0x03

SUPPORTED_BAUDRATES = [115200, 230400, 460800, 921600, 1500000]
DEFAULT_BAUDRATE = 921600

SUPPORTED_RESOLUTIONS = {
    "QQVGA (160x120) — mais fluido": "QQVGA",
    "QVGA (320x240)": "QVGA",
    "VGA (640x480)": "VGA",
    "SVGA (800x600)": "SVGA",
    "XGA (1024x768)": "XGA",
    "SXGA (1280x1024)": "SXGA",
    "UXGA (1600x1200)": "UXGA",
}

# ==============================================================================
# CLASSES DE DEFEITOS INICIAIS E CONFIGURÁVEIS
# ==============================================================================
DEFAULT_DEFECT_CLASSES: list[dict[str, str]] = [
    {
        "name": "risco",
        "label": "RISCO DETECTADO",
        "description": "Riscos e arranhões superficiais na peça",
        "color_hex": "#EF4444",
    },
    {
        "name": "trinca",
        "label": "TRINCA DETECTADA",
        "description": "Trincas, fissuras ou rachaduras estruturais",
        "color_hex": "#DC2626",
    },
    {
        "name": "amassado",
        "label": "AMASSADO DETECTADO",
        "description": "Afundamentos ou amassados mecânicos",
        "color_hex": "#F97316",
    },
    {
        "name": "deformacao",
        "label": "DEFORMAÇÃO DETECTADA",
        "description": "Alteração geométrica ou empenamento da peça",
        "color_hex": "#A855F7",
    },
    {
        "name": "mancha",
        "label": "MANCHA DETECTADA",
        "description": "Manchas, oxidação ou contaminação superficial",
        "color_hex": "#F59E0B",
    },
    {
        "name": "falha_acabamento",
        "label": "FALHA DE ACABAMENTO",
        "description": "Rebarbas, pintura irregular ou falha superficial",
        "color_hex": "#06B6D4",
    },
]

# ==============================================================================
# CLASSIFICAÇÃO FINAL DE PEÇAS
# ==============================================================================
STATUS_APPROVED = "APROVADA"
STATUS_REJECTED = "REPROVADA"
STATUS_INDETERMINATE = "INDETERMINADA"

# ==============================================================================
# CONFIGURAÇÕES DINÂMICAS DE QUALIDADE
# ==============================================================================
@dataclass
class QCSettings:
    """Critérios configuráveis de inspeção e qualidade."""

    confidence_threshold: float = 0.45
    indeterminate_threshold: float = 0.15
    iou_threshold: float = 0.45
    inference_imgsz: int = 960
    max_defects_allowed: int = 0
    critical_classes: list[str] = field(default_factory=lambda: ["trinca", "deformacao"])
    enabled_classes: list[str] = field(
        default_factory=lambda: [c["name"] for c in DEFAULT_DEFECT_CLASSES]
    )
    min_sharpness: float = 25.0
    min_brightness: float = 20.0
    max_brightness: float = 240.0
    min_width: int = 160
    min_height: int = 120
    duplicate_cooldown_sec: float = 1.5
    auto_save_captures: bool = True
    enhance_contrast_clahe: bool = False
    denoise_image: bool = False
    station_name: str = "ESTAÇÃO QC-01"
    operator_name: str = "Supervisor QC"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def ensure_directories() -> None:
    """Garante que toda a estrutura de diretórios necessária exista."""
    dirs = [
        FIRMWARE_DIR / "esp32_cam",
        BACKEND_DIR / "camera",
        BACKEND_DIR / "ai",
        BACKEND_DIR / "processing",
        BACKEND_DIR / "reports",
        BACKEND_DIR / "database",
        DATASET_DIR / "images" / "train",
        DATASET_DIR / "images" / "val",
        DATASET_DIR / "images" / "test",
        DATASET_DIR / "labels" / "train",
        DATASET_DIR / "labels" / "val",
        DATASET_DIR / "labels" / "test",
        MODELS_DIR,
        ORIGINAL_CAPTURES_DIR,
        ANALYZED_CAPTURES_DIR,
        REPORTS_DIR,
        LOGS_DIR,
        DATA_DIR,
        DASHBOARD_DIR / "pages",
        DASHBOARD_DIR / "components",
        DASHBOARD_DIR / "styles",
    ]
    for path in dirs:
        path.mkdir(parents=True, exist_ok=True)


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    """Converte cor hexadecimal (#RRGGBB) para tupla BGR do OpenCV."""
    clean = hex_color.lstrip("#")
    if len(clean) != 6:
        return (0, 0, 255)
    r = int(clean[0:2], 16)
    g = int(clean[2:4], 16)
    b = int(clean[4:6], 16)
    return (b, g, r)


def load_defect_classes() -> list[dict[str, str]]:
    """Carrega a lista configurável de classes de defeitos."""
    ensure_directories()
    if not CLASSES_CONFIG_PATH.exists():
        save_defect_classes(DEFAULT_DEFECT_CLASSES)
        return list(DEFAULT_DEFECT_CLASSES)
    try:
        data = json.loads(CLASSES_CONFIG_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list) and data:
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return list(DEFAULT_DEFECT_CLASSES)


def save_defect_classes(classes: list[dict[str, str]]) -> None:
    """Persiste as classes de defeitos configuradas."""
    ensure_directories()
    CLASSES_CONFIG_PATH.write_text(
        json.dumps(classes, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def get_class_names() -> list[str]:
    """Retorna apenas os nomes das classes configuradas na ordem oficial."""
    return [c["name"] for c in load_defect_classes()]


def get_class_metadata_map() -> dict[str, dict[str, str]]:
    """Retorna mapa nome_classe -> metadados (label, color_hex, description)."""
    return {c["name"]: c for c in load_defect_classes()}


def load_qc_settings() -> QCSettings:
    """Carrega critérios de qualidade do disco ou retorna valores padrão."""
    ensure_directories()
    if not SETTINGS_PATH.exists():
        settings = QCSettings()
        save_qc_settings(settings)
        return settings
    try:
        raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        valid_fields = {f.name for f in QCSettings.__dataclass_fields__.values()}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return QCSettings(**filtered)
    except (OSError, json.JSONDecodeError, TypeError):
        return QCSettings()


def save_qc_settings(settings: QCSettings) -> None:
    """Persiste critérios de qualidade em JSON."""
    ensure_directories()
    SETTINGS_PATH.write_text(
        json.dumps(settings.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def get_logger(name: str = "smartvision_qc") -> logging.Logger:
    """Retorna logger configurado com saída em arquivo rotativo e console."""
    ensure_directories()
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = RotatingFileHandler(
        LOGS_DIR / "smartvision_qc.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    logger.propagate = False
    return logger


ensure_directories()
