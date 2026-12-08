"""Conversão de uma inspeção local para o contrato CNC proposto."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def build_inspection_payload(inspection: dict[str, Any], op_id: int) -> dict[str, Any]:
    """Monta payload por peça. A inspeção original permanece armazenada localmente."""
    if inspection.get("is_demo_mode"):
        raise ValueError("Inspeções de demonstração não podem ser transmitidas.")
    stamp = str(inspection.get("timestamp") or "")
    try:
        parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        stamp = parsed.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    except ValueError:
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

    return {
        "inspection_id": str(inspection["inspection_id"]),
        "op_id": int(op_id),
        "overall_status": str(inspection["overall_status"]),
        "decision_reason": str(inspection.get("decision_reason", "")),
        "defect_count": int(inspection.get("defect_count", 0)),
        "defect_types": list(inspection.get("defect_types", [])),
        "max_confidence": float(inspection.get("max_confidence", 0.0)),
        "avg_confidence": float(inspection.get("avg_confidence", 0.0)),
        "processing_time_ms": float(inspection.get("processing_time_ms", 0.0)),
        "model_version": str(inspection.get("model_version", "")),
        "is_demo_mode": False,
        "timestamp": stamp,
    }
