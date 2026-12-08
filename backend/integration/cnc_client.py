"""Worker HTTP persistente para transmitir inspeções ao CNC sem bloquear a câmera."""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import requests
from dotenv import load_dotenv

from backend.database.database import InspectionDatabase
from backend.integration.payload_builder import build_inspection_payload
from config import BASE_DIR

logger = logging.getLogger("smartvision.cnc")
DEFAULT_API_URL = "http://10.129.227.166:8001"
INSPECTIONS_PATH = "/api/v1/quality/inspections"
ACTIVE_OP_PATH = "/api/v1/rfid/current"


def get_cnc_config() -> dict[str, Any]:
    load_dotenv(BASE_DIR / ".env", override=False)
    base_url = os.getenv("CNC_API_URL", DEFAULT_API_URL).strip().rstrip("/")
    try:
        timeout = int(os.getenv("CNC_API_TIMEOUT", "10"))
    except ValueError:
        timeout = 10
    return {
        "enabled": os.getenv("CNC_INTEGRATION_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"},
        "base_url": base_url,
        "token": os.getenv("CNC_API_TOKEN", "").strip(),
        "timeout": max(1, min(timeout, 60)),
        "inspections_path": os.getenv("CNC_INSPECTIONS_PATH", INSPECTIONS_PATH).strip(),
        "active_op_path": os.getenv("CNC_ACTIVE_OP_PATH", ACTIVE_OP_PATH).strip(),
    }


class CNCClient:
    def __init__(self, db: InspectionDatabase, config: dict[str, Any] | None = None):
        self.db = db
        self.config = config or get_cnc_config()
        self.session = requests.Session()
        # CNC está na LAN: não deixe variáveis HTTP_PROXY da estação desviar o tráfego local.
        self.session.trust_env = False
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._api_check_at = 0.0
        self._api_available: bool | None = None

    @property
    def configured(self) -> bool:
        return bool(self.config["enabled"] and self.config["token"] and self.config["base_url"])

    def preflight(self) -> tuple[bool, str]:
        """Verifica por GET se o backend publica o endpoint POST acordado."""
        if not self.config["token"]:
            return False, "Configure CNC_API_TOKEN no arquivo .env."
        url = urljoin(self.config["base_url"] + "/", "openapi.json")
        try:
            response = self.session.get(url, headers=self._headers(), timeout=self.config["timeout"])
            response.raise_for_status()
            paths = response.json().get("paths", {})
            path = self.config["inspections_path"]
            if "post" not in paths.get(path, {}):
                return False, f"A API ainda não publica POST {path}; solicite ao responsável CNC a implementação do endpoint por inspeção."
            return True, f"Endpoint POST {path} encontrado na documentação OpenAPI."
        except (requests.RequestException, ValueError) as exc:
            return False, f"Não foi possível validar a API: {exc}"

    def start(self) -> None:
        if not self.configured:
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="cnc-outbox", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.config['token']}", "Accept": "application/json"}

    def _run(self) -> None:
        while not self._stop.wait(2.0):
            item = self.db.claim_next_cnc_outbox_item()
            if not item:
                continue
            try:
                self._deliver(
                    str(item["inspection_id"]), int(item["attempts"]),
                    int(item["op_id"]) if item["op_id"] is not None else None,
                    str(item["created_at"]),
                )
            except Exception as exc:  # Worker nunca deve derrubar a inspeção local.
                logger.exception("Falha no worker CNC")
                self.db.update_cnc_outbox_item(
                    str(item["inspection_id"]), "PENDENTE", error=str(exc), retry_after_sec=30
                )

    def _deliver(self, inspection_id: str, attempts: int, op_id: int | None, created_at: str) -> None:
        if self._api_available is None or time.monotonic() - self._api_check_at > 60:
            self._api_check_at = time.monotonic()
            available, message = self.preflight()
            self._api_available = available
            if not available:
                status = "AGUARDANDO_API" if "não publica POST" in message else "PENDENTE"
                self.db.update_cnc_outbox_item(inspection_id, status, error=message, retry_after_sec=60)
                return

        headers = self._headers()
        if op_id is None:
            # Não associe inspeções antigas à OP que estiver ativa posteriormente.
            try:
                queued_at = time.mktime(time.strptime(created_at, "%Y-%m-%d %H:%M:%S"))
            except ValueError:
                queued_at = time.time()
            if time.time() - queued_at > 60:
                self.db.update_cnc_outbox_item(
                    inspection_id, "ERRO",
                    error="OP não foi capturada perto do momento da inspeção; associação automática bloqueada para evitar vincular à OP errada.",
                )
                return
            op_url = urljoin(self.config["base_url"] + "/", self.config["active_op_path"].lstrip("/"))
            response = self.session.get(op_url, headers=headers, timeout=self.config["timeout"])
            if response.status_code in (401, 403):
                self.db.update_cnc_outbox_item(inspection_id, "ERRO", error="Autenticação CNC recusada.", http_status=response.status_code)
                return
            response.raise_for_status()
            body = response.json()
            order = body.get("ordem") if isinstance(body, dict) else None
            op_id = order.get("id") if isinstance(order, dict) else None
            if op_id is None:
                self.db.update_cnc_outbox_item(inspection_id, "AGUARDANDO_OP", error="Nenhuma OP ativa foi retornada pelo CNC.", retry_after_sec=10)
                return
            op_id = int(op_id)
            # Congela a OP no primeiro instante em que ela foi obtida; retries mantêm essa associação.
            self.db.update_cnc_outbox_item(inspection_id, "ENVIANDO", op_id=op_id)

        inspection = self.db.get_inspection_by_id(inspection_id)
        if not inspection:
            self.db.update_cnc_outbox_item(inspection_id, "ERRO", error="Inspeção local não encontrada.")
            return
        payload = build_inspection_payload(inspection, op_id)
        post_url = urljoin(self.config["base_url"] + "/", self.config["inspections_path"].lstrip("/"))
        headers.update({"Content-Type": "application/json", "Idempotency-Key": inspection_id})
        try:
            result = self.session.post(post_url, json=payload, headers=headers, timeout=self.config["timeout"])
        except requests.RequestException as exc:
            delay = min(900, 2 ** min(attempts, 9))
            self.db.update_cnc_outbox_item(inspection_id, "PENDENTE", error=str(exc), op_id=op_id, retry_after_sec=delay)
            return
        if result.status_code in (200, 201):
            self.db.update_cnc_outbox_item(inspection_id, "ENVIADA", http_status=result.status_code, op_id=op_id)
        elif result.status_code == 404:
            self._api_available = False
            self.db.update_cnc_outbox_item(inspection_id, "AGUARDANDO_API", error="Endpoint de inspeções retornou 404.", http_status=404, retry_after_sec=60)
        elif result.status_code in (408, 425, 429) or result.status_code >= 500:
            delay = min(900, 2 ** min(attempts, 9))
            self.db.update_cnc_outbox_item(inspection_id, "PENDENTE", error=result.text, http_status=result.status_code, op_id=op_id, retry_after_sec=delay)
        else:
            self.db.update_cnc_outbox_item(inspection_id, "ERRO", error=result.text, http_status=result.status_code, op_id=op_id)


_worker_lock = threading.Lock()
_worker: CNCClient | None = None


def start_cnc_worker(db: InspectionDatabase) -> CNCClient:
    global _worker
    with _worker_lock:
        if _worker is None:
            _worker = CNCClient(db)
        _worker.start()
        return _worker
