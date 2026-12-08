"""Módulo de persistência SQLite para histórico de inspeções, defeitos e indicadores."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from config import (
    DB_PATH,
    STATUS_APPROVED,
    STATUS_INDETERMINATE,
    STATUS_REJECTED,
    get_logger,
)

logger = get_logger("smartvision.database")


class InspectionDatabase:
    """Camada de acesso ao banco SQLite do SMARTVISION QC."""

    def __init__(self, db_path: str | Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS inspections (
                    inspection_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    overall_status TEXT NOT NULL,
                    decision_reason TEXT NOT NULL,
                    defect_count INTEGER NOT NULL DEFAULT 0,
                    defect_types_json TEXT NOT NULL DEFAULT '[]',
                    max_confidence REAL NOT NULL DEFAULT 0.0,
                    avg_confidence REAL NOT NULL DEFAULT 0.0,
                    processing_time_ms REAL NOT NULL DEFAULT 0.0,
                    model_version TEXT NOT NULL,
                    is_demo_mode INTEGER NOT NULL DEFAULT 0,
                    source TEXT NOT NULL DEFAULT 'ESP32-CAM',
                    image_hash TEXT NOT NULL DEFAULT '',
                    original_image_path TEXT NOT NULL DEFAULT '',
                    analyzed_image_path TEXT NOT NULL DEFAULT '',
                    quality_json TEXT NOT NULL DEFAULT '{}',
                    error_message TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    inspection_id TEXT NOT NULL,
                    class_id INTEGER NOT NULL,
                    class_name TEXT NOT NULL,
                    display_label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    x1 REAL NOT NULL,
                    y1 REAL NOT NULL,
                    x2 REAL NOT NULL,
                    y2 REAL NOT NULL,
                    cx_norm REAL NOT NULL DEFAULT 0.0,
                    cy_norm REAL NOT NULL DEFAULT 0.0,
                    w_norm REAL NOT NULL DEFAULT 0.0,
                    h_norm REAL NOT NULL DEFAULT 0.0,
                    FOREIGN KEY (inspection_id)
                        REFERENCES inspections(inspection_id)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS cnc_outbox (
                    inspection_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL DEFAULT 'AGUARDANDO_CONFIG',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    next_attempt_at TEXT NOT NULL,
                    op_id INTEGER,
                    http_status INTEGER,
                    last_error TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    sent_at TEXT,
                    FOREIGN KEY (inspection_id)
                        REFERENCES inspections(inspection_id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_inspections_ts ON inspections(timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_inspections_status ON inspections(overall_status);
                CREATE INDEX IF NOT EXISTS idx_inspections_hash ON inspections(image_hash);
                CREATE INDEX IF NOT EXISTS idx_detections_class ON detections(class_name);
                CREATE INDEX IF NOT EXISTS idx_cnc_outbox_status_due
                    ON cnc_outbox(status, next_attempt_at);
                """
            )
            stale_before = (datetime.now() - timedelta(minutes=2)).strftime("%Y-%m-%d %H:%M:%S")
            conn.execute(
                "UPDATE cnc_outbox SET status='PENDENTE', updated_at=? "
                "WHERE status='ENVIANDO' AND updated_at < ?",
                (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), stale_before),
            )

    def has_recent_duplicate(self, image_hash: str, cooldown_sec: float = 2.0) -> bool:
        """Verifica se a mesma imagem foi registrada recentemente por falha serial."""
        if not image_hash:
            return False
        cutoff = (datetime.now() - timedelta(seconds=cooldown_sec)).strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT inspection_id FROM inspections
                WHERE image_hash = ? AND timestamp >= ?
                LIMIT 1
                """,
                (image_hash, cutoff),
            ).fetchone()
            return row is not None

    def save_inspection(self, record: Any, deduplicate_cooldown_sec: float = 0.0) -> str:
        """Persiste uma inspeção e todas as suas detecções no SQLite."""
        data = record.to_record_dict() if hasattr(record, "to_record_dict") else dict(record)

        if deduplicate_cooldown_sec > 0 and data.get("image_hash"):
            if self.has_recent_duplicate(data["image_hash"], deduplicate_cooldown_sec):
                logger.warning("Inspeção duplicada ignorada no banco (hash=%s).", data["image_hash"][:12])
                return str(data["inspection_id"])

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO inspections (
                    inspection_id, timestamp, overall_status, decision_reason,
                    defect_count, defect_types_json, max_confidence, avg_confidence,
                    processing_time_ms, model_version, is_demo_mode, source,
                    image_hash, original_image_path, analyzed_image_path,
                    quality_json, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(inspection_id) DO UPDATE SET
                    timestamp=excluded.timestamp,
                    overall_status=excluded.overall_status,
                    decision_reason=excluded.decision_reason,
                    defect_count=excluded.defect_count,
                    defect_types_json=excluded.defect_types_json,
                    max_confidence=excluded.max_confidence,
                    avg_confidence=excluded.avg_confidence,
                    processing_time_ms=excluded.processing_time_ms,
                    model_version=excluded.model_version,
                    is_demo_mode=excluded.is_demo_mode,
                    source=excluded.source,
                    image_hash=excluded.image_hash,
                    original_image_path=excluded.original_image_path,
                    analyzed_image_path=excluded.analyzed_image_path,
                    quality_json=excluded.quality_json,
                    error_message=excluded.error_message
                """,
                (
                    data["inspection_id"],
                    data["timestamp"],
                    data["overall_status"],
                    data.get("decision_reason", ""),
                    int(data.get("defect_count", 0)),
                    json.dumps(data.get("defect_types", []), ensure_ascii=False),
                    float(data.get("max_confidence", 0.0)),
                    float(data.get("avg_confidence", 0.0)),
                    float(data.get("processing_time_ms", 0.0)),
                    data.get("model_version", ""),
                    1 if data.get("is_demo_mode") else 0,
                    data.get("source", "ESP32-CAM"),
                    data.get("image_hash", ""),
                    data.get("original_image_path", ""),
                    data.get("analyzed_image_path", ""),
                    json.dumps(data.get("quality_report", {}), ensure_ascii=False),
                    data.get("error_message", ""),
                ),
            )

            conn.execute(
                "DELETE FROM detections WHERE inspection_id = ?",
                (data["inspection_id"],),
            )

            for det in data.get("detections", []):
                x1, y1, x2, y2 = det.get("bbox_xyxy", [0.0, 0.0, 0.0, 0.0])
                cx, cy, bw, bh = det.get("bbox_norm", [0.0, 0.0, 0.0, 0.0])
                conn.execute(
                    """
                    INSERT INTO detections (
                        inspection_id, class_id, class_name, display_label,
                        confidence, x1, y1, x2, y2, cx_norm, cy_norm, w_norm, h_norm
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        data["inspection_id"],
                        int(det.get("class_id", 0)),
                        str(det.get("class_name", "")),
                        str(det.get("display_label", det.get("class_name", ""))),
                        float(det.get("confidence", 0.0)),
                        float(x1),
                        float(y1),
                        float(x2),
                        float(y2),
                        float(cx),
                        float(cy),
                        float(bw),
                        float(bh),
                    ),
                )

            if not data.get("is_demo_mode"):
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                conn.execute(
                    """
                    INSERT OR IGNORE INTO cnc_outbox (
                        inspection_id, status, attempts, next_attempt_at,
                        created_at, updated_at
                    ) VALUES (?, 'AGUARDANDO_CONFIG', 0, ?, ?, ?)
                    """,
                    (data["inspection_id"], now, now, now),
                )

        return str(data["inspection_id"])

    def claim_next_cnc_outbox_item(self) -> dict[str, Any] | None:
        """Reserva atomicamente o próximo envio vencido para o worker CNC."""
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT inspection_id FROM cnc_outbox
                WHERE status IN ('AGUARDANDO_CONFIG', 'AGUARDANDO_API', 'AGUARDANDO_OP', 'PENDENTE')
                  AND next_attempt_at <= ?
                ORDER BY created_at ASC
                LIMIT 1
                """,
                (now,),
            ).fetchone()
            if row is None:
                return None
            inspection_id = str(row["inspection_id"])
            conn.execute(
                "UPDATE cnc_outbox SET status='ENVIANDO', attempts=attempts+1, updated_at=? "
                "WHERE inspection_id=?",
                (now, inspection_id),
            )
            return conn.execute(
                "SELECT * FROM cnc_outbox WHERE inspection_id=?", (inspection_id,)
            ).fetchone()

    def update_cnc_outbox_item(
        self,
        inspection_id: str,
        status: str,
        *,
        error: str = "",
        http_status: int | None = None,
        op_id: int | None = None,
        retry_after_sec: int = 0,
    ) -> None:
        """Atualiza estado de transmissão sem alterar o histórico da inspeção."""
        now_dt = datetime.now()
        now = now_dt.strftime("%Y-%m-%d %H:%M:%S")
        next_attempt = (now_dt + timedelta(seconds=max(0, retry_after_sec))).strftime("%Y-%m-%d %H:%M:%S")
        sent_at = now if status == "ENVIADA" else None
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE cnc_outbox
                SET status=?, next_attempt_at=?, op_id=COALESCE(?, op_id),
                    http_status=?, last_error=?, updated_at=?,
                    sent_at=COALESCE(?, sent_at)
                WHERE inspection_id=?
                """,
                (status, next_attempt, op_id, http_status, error[:1000], now, sent_at, inspection_id),
            )

    def get_cnc_outbox_summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS total FROM cnc_outbox GROUP BY status"
            ).fetchall()
            latest = conn.execute(
                "SELECT status, last_error, updated_at FROM cnc_outbox "
                "WHERE last_error != '' ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()
        counts = {str(row["status"]): int(row["total"]) for row in rows}
        return {
            "counts": counts,
            "total": sum(counts.values()),
            "latest_error": dict(latest) if latest else None,
        }

    def get_cnc_outbox_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT q.inspection_id, q.status, q.attempts, q.op_id,
                       q.http_status, q.last_error, q.created_at, q.updated_at, q.sent_at,
                       i.overall_status, i.timestamp
                FROM cnc_outbox q JOIN inspections i USING (inspection_id)
                ORDER BY q.created_at DESC LIMIT ?
                """,
                (max(1, min(int(limit), 100)),),
            ).fetchall()
        return [dict(row) for row in rows]

    def retry_cnc_errors(self) -> int:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE cnc_outbox SET status='PENDENTE', next_attempt_at=?, "
                "last_error='', http_status=NULL, updated_at=? WHERE status='ERRO'",
                (now, now),
            )
        return int(cursor.rowcount)

    def _hydrate_row(self, row: sqlite3.Row, detections: list[dict[str, Any]]) -> dict[str, Any]:
        item = dict(row)
        item["is_demo_mode"] = bool(item.get("is_demo_mode", 0))
        try:
            item["defect_types"] = json.loads(item.pop("defect_types_json", "[]"))
        except json.JSONDecodeError:
            item["defect_types"] = []
        try:
            item["quality_report"] = json.loads(item.pop("quality_json", "{}"))
        except json.JSONDecodeError:
            item["quality_report"] = {}
        item["detections"] = detections
        return item

    def get_inspection_by_id(self, inspection_id: str) -> dict[str, Any] | None:
        """Retorna uma inspeção completa com lista de detecções."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM inspections WHERE inspection_id = ?",
                (inspection_id,),
            ).fetchone()
            if row is None:
                return None

            det_rows = conn.execute(
                "SELECT * FROM detections WHERE inspection_id = ? ORDER BY id ASC",
                (inspection_id,),
            ).fetchall()
            detections = [
                {
                    "class_id": d["class_id"],
                    "class_name": d["class_name"],
                    "display_label": d["display_label"],
                    "confidence": d["confidence"],
                    "bbox_xyxy": [d["x1"], d["y1"], d["x2"], d["y2"]],
                    "bbox_norm": [d["cx_norm"], d["cy_norm"], d["w_norm"], d["h_norm"]],
                }
                for d in det_rows
            ]
            return self._hydrate_row(row, detections)

    def get_inspections(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        status: str | None = None,
        search_id: str | None = None,
        include_demo: bool = True,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        """Consulta inspeções filtradas por data, status e ID."""
        clauses: list[str] = []
        params: list[Any] = []

        if start_date:
            clauses.append("substr(timestamp, 1, 10) >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("substr(timestamp, 1, 10) <= ?")
            params.append(end_date)
        if status and status != "TODOS":
            clauses.append("overall_status = ?")
            params.append(status)
        if search_id:
            clauses.append("inspection_id LIKE ?")
            params.append(f"%{search_id.strip()}%")
        if not include_demo:
            clauses.append("is_demo_mode = 0")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT * FROM inspections
            {where_sql}
            ORDER BY timestamp DESC
            LIMIT ?
        """
        params.append(int(limit))

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            ids = [r["inspection_id"] for r in rows]
            det_map: dict[str, list[dict[str, Any]]] = {iid: [] for iid in ids}
            if ids:
                placeholders = ",".join("?" for _ in ids)
                det_rows = conn.execute(
                    f"SELECT * FROM detections WHERE inspection_id IN ({placeholders}) ORDER BY id ASC",
                    ids,
                ).fetchall()
                for d in det_rows:
                    det_map[d["inspection_id"]].append(
                        {
                            "class_id": d["class_id"],
                            "class_name": d["class_name"],
                            "display_label": d["display_label"],
                            "confidence": d["confidence"],
                            "bbox_xyxy": [d["x1"], d["y1"], d["x2"], d["y2"]],
                            "bbox_norm": [d["cx_norm"], d["cy_norm"], d["w_norm"], d["h_norm"]],
                        }
                    )

            return [self._hydrate_row(r, det_map.get(r["inspection_id"], [])) for r in rows]

    def get_dashboard_kpis(self, include_demo: bool = True) -> dict[str, Any]:
        """Calcula indicadores globais de qualidade para os cards do dashboard."""
        filter_sql = "" if include_demo else "WHERE is_demo_mode = 0"
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN overall_status = ? THEN 1 ELSE 0 END) AS approved,
                    SUM(CASE WHEN overall_status = ? THEN 1 ELSE 0 END) AS rejected,
                    SUM(CASE WHEN overall_status = ? THEN 1 ELSE 0 END) AS indeterminate,
                    COALESCE(SUM(defect_count), 0) AS total_defects,
                    COALESCE(AVG(processing_time_ms), 0.0) AS avg_time_ms
                FROM inspections
                {filter_sql}
                """,
                (STATUS_APPROVED, STATUS_REJECTED, STATUS_INDETERMINATE),
            ).fetchone()

        total = int(row["total"] or 0)
        approved = int(row["approved"] or 0)
        rejected = int(row["rejected"] or 0)
        indeterminate = int(row["indeterminate"] or 0)
        total_defects = int(row["total_defects"] or 0)
        avg_time_ms = float(row["avg_time_ms"] or 0.0)

        approval_rate = (approved / total * 100.0) if total > 0 else 0.0
        rejection_rate = (rejected / total * 100.0) if total > 0 else 0.0

        return {
            "total": total,
            "approved": approved,
            "rejected": rejected,
            "indeterminate": indeterminate,
            "approval_rate": round(approval_rate, 1),
            "rejection_rate": round(rejection_rate, 1),
            "total_defects": total_defects,
            "avg_time_ms": round(avg_time_ms, 1),
        }

    def get_defect_statistics(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        include_demo: bool = True,
    ) -> dict[str, Any]:
        """Retorna estatísticas agregadas para gráficos de qualidade e ranking de defeitos."""
        clauses: list[str] = []
        params: list[Any] = []
        if start_date:
            clauses.append("substr(i.timestamp, 1, 10) >= ?")
            params.append(start_date)
        if end_date:
            clauses.append("substr(i.timestamp, 1, 10) <= ?")
            params.append(end_date)
        if not include_demo:
            clauses.append("i.is_demo_mode = 0")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._connect() as conn:
            defect_rows = conn.execute(
                f"""
                SELECT d.class_name, d.display_label, COUNT(*) AS qty, AVG(d.confidence) AS avg_conf
                FROM detections d
                JOIN inspections i ON i.inspection_id = d.inspection_id
                {where_sql}
                GROUP BY d.class_name, d.display_label
                ORDER BY qty DESC
                """,
                params,
            ).fetchall()

            timeline_rows = conn.execute(
                f"""
                SELECT
                    substr(i.timestamp, 1, 10) AS day,
                    COUNT(*) AS total,
                    SUM(CASE WHEN i.overall_status = ? THEN 1 ELSE 0 END) AS approved,
                    SUM(CASE WHEN i.overall_status = ? THEN 1 ELSE 0 END) AS rejected,
                    SUM(CASE WHEN i.overall_status = ? THEN 1 ELSE 0 END) AS indeterminate,
                    AVG(i.processing_time_ms) AS avg_time_ms,
                    SUM(i.defect_count) AS defects
                FROM inspections i
                {where_sql}
                GROUP BY substr(i.timestamp, 1, 10)
                ORDER BY day ASC
                """,
                [STATUS_APPROVED, STATUS_REJECTED, STATUS_INDETERMINATE, *params],
            ).fetchall()

        defect_ranking = [
            {
                "class_name": r["class_name"],
                "display_label": r["display_label"],
                "count": int(r["qty"]),
                "avg_confidence": round(float(r["avg_conf"] or 0.0) * 100.0, 1),
            }
            for r in defect_rows
        ]

        timeline = []
        for r in timeline_rows:
            tot = int(r["total"] or 0)
            app = int(r["approved"] or 0)
            timeline.append(
                {
                    "day": r["day"],
                    "total": tot,
                    "approved": app,
                    "rejected": int(r["rejected"] or 0),
                    "indeterminate": int(r["indeterminate"] or 0),
                    "approval_rate": round((app / tot * 100.0) if tot > 0 else 0.0, 1),
                    "avg_time_ms": round(float(r["avg_time_ms"] or 0.0), 1),
                    "defects": int(r["defects"] or 0),
                }
            )

        return {"defect_ranking": defect_ranking, "timeline": timeline}

    def delete_inspection(self, inspection_id: str) -> bool:
        """Exclui uma inspeção pelo ID."""
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM inspections WHERE inspection_id = ?",
                (inspection_id,),
            )
            return cur.rowcount > 0
