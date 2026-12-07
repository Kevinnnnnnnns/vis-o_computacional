"""Módulo de comunicação USB/Serial com a ESP32-CAM AI Thinker.

Implementa o parser binário confiável do protocolo SMARTVISION QC, com
validação por cabeçalho mágico, tamanho de payload, CRC32, marcador de fim,
reconexão automática, listagem de portas COM e fila thread-safe de frames.
"""

from __future__ import annotations

import hashlib
import json
import queue
import struct
import threading
import time
import zlib
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

import cv2
import numpy as np
import serial
from serial.tools import list_ports

from config import (
    DEFAULT_BAUDRATE,
    PACKET_TYPE_ACK,
    PACKET_TYPE_IMAGE,
    PACKET_TYPE_STATUS,
    SERIAL_END_MARKER,
    SERIAL_MAGIC_HEADER,
    get_logger,
)

logger = get_logger("smartvision.serial")

MAX_PAYLOAD_BYTES = 2 * 1024 * 1024  # 2 MB máximo para JPEG da OV2640

USB_BRIDGE_VIDS: dict[int, str] = {
    0x1A86: "WCH CH340/CH341/CH9102",
    0x10C4: "Silicon Labs CP210x",
    0x0403: "FTDI FT232/FT2232",
    0x303A: "Espressif USB Serial",
    0x067B: "Prolific PL2303",
    0x2341: "Arduino / USB CDC",
}


@dataclass
class SerialPacket:
    """Pacote validado recebido da ESP32-CAM."""

    packet_type: int
    sequence_id: int
    payload: bytes
    crc32: int
    received_at: datetime = field(default_factory=datetime.now)
    sha256: str = ""

    def as_json(self) -> dict[str, Any] | None:
        if self.packet_type not in (PACKET_TYPE_STATUS, PACKET_TYPE_ACK):
            return None
        try:
            return json.loads(self.payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None


def encode_protocol_packet(packet_type: int, sequence_id: int, payload: bytes) -> bytes:
    """Codifica um pacote no formato binário exato do firmware (útil para testes e simulação)."""
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = (
        SERIAL_MAGIC_HEADER
        + struct.pack("<BII", packet_type, sequence_id, len(payload))
    )
    footer = struct.pack("<I", crc) + SERIAL_END_MARKER
    return header + payload + footer


class SerialProtocolParser:
    """Máquina de estados incremental para extrair pacotes válidos de um stream de bytes."""

    def __init__(self, max_payload_bytes: int = MAX_PAYLOAD_BYTES) -> None:
        self._buffer = bytearray()
        self.max_payload_bytes = max_payload_bytes
        self.crc_errors = 0
        self.framing_errors = 0
        self.packets_ok = 0

    def feed(self, chunk: bytes, include_image_hash: bool = True) -> list[SerialPacket]:
        """Alimenta bytes recebidos e retorna lista de pacotes íntegros extraídos."""
        if not chunk:
            return []
        self._buffer.extend(chunk)
        packets: list[SerialPacket] = []

        while True:
            magic_idx = self._buffer.find(SERIAL_MAGIC_HEADER)
            if magic_idx == -1:
                # Mantém últimos 3 bytes caso o magic header esteja quebrado entre leituras
                if len(self._buffer) > 3:
                    del self._buffer[:-3]
                break

            if magic_idx > 0:
                del self._buffer[:magic_idx]

            # Cabeçalho completo tem 13 bytes: 4 magic + 1 type + 4 seq + 4 length
            if len(self._buffer) < 13:
                break

            pkt_type, seq_id, payload_len = struct.unpack_from("<BII", self._buffer, 4)

            if pkt_type not in (PACKET_TYPE_IMAGE, PACKET_TYPE_STATUS, PACKET_TYPE_ACK):
                self.framing_errors += 1
                del self._buffer[:1]
                continue

            if payload_len > self.max_payload_bytes:
                self.framing_errors += 1
                logger.warning("Payload excede limite (%d bytes). Ressincronizando.", payload_len)
                del self._buffer[:4]
                continue

            total_len = 13 + payload_len + 8  # + 4 CRC32 + 4 END_MARKER
            if len(self._buffer) < total_len:
                break

            payload = bytes(self._buffer[13 : 13 + payload_len])
            received_crc = struct.unpack_from("<I", self._buffer, 13 + payload_len)[0]
            end_marker = bytes(self._buffer[13 + payload_len + 4 : total_len])

            if end_marker != SERIAL_END_MARKER:
                self.framing_errors += 1
                logger.warning("Marcador de fim inválido após payload; descartando cabeçalho.")
                del self._buffer[:4]
                continue

            computed_crc = zlib.crc32(payload) & 0xFFFFFFFF
            if computed_crc != received_crc:
                self.crc_errors += 1
                logger.warning(
                    "Erro de CRC32 no pacote seq=%d (esperado=%08X, obtido=%08X).",
                    seq_id,
                    computed_crc,
                    received_crc,
                )
                del self._buffer[:total_len]
                continue

            # Pacote validado com sucesso
            del self._buffer[:total_len]
            self.packets_ok += 1
            digest = (
                hashlib.sha256(payload).hexdigest()
                if pkt_type == PACKET_TYPE_IMAGE and include_image_hash
                else ""
            )
            packets.append(
                SerialPacket(
                    packet_type=pkt_type,
                    sequence_id=seq_id,
                    payload=payload,
                    crc32=received_crc,
                    sha256=digest,
                )
            )

        return packets


def list_serial_ports() -> list[dict[str, Any]]:
    """Lista portas seriais/COM identificando adaptadores USB-TTL e ESP32-CAM."""
    ports: list[dict[str, Any]] = []
    for p in list_ports.comports():
        hwid = p.hwid or ""
        desc = p.description or "Porta Serial"
        vid = getattr(p, "vid", None)
        pid = getattr(p, "pid", None)
        is_usb = (vid is not None) or ("USB" in hwid.upper()) or ("USB" in desc.upper())

        chip_family = ""
        if vid in USB_BRIDGE_VIDS:
            chip_family = USB_BRIDGE_VIDS[vid]
        elif is_usb:
            chip_family = getattr(p, "manufacturer", None) or "Adaptador USB-Serial"
        else:
            chip_family = "Porta interna / sistema"

        ports.append(
            {
                "device": p.device,
                "description": desc,
                "hwid": hwid,
                "is_usb": is_usb,
                "esp32_likely": (vid in USB_BRIDGE_VIDS) or is_usb,
                "vid": f"{vid:04X}" if vid is not None else "",
                "pid": f"{pid:04X}" if pid is not None else "",
                "vid_pid": f"{vid:04X}:{pid:04X}" if (vid is not None and pid is not None) else "-",
                "manufacturer": getattr(p, "manufacturer", None) or "",
                "serial_number": getattr(p, "serial_number", None) or "",
                "chip_family": chip_family,
            }
        )

    # Prioriza dispositivos USB-TTL compatíveis com ESP32-CAM antes de portas internas (ex: COM1)
    ports.sort(key=lambda item: (not item["esp32_likely"], not item["is_usb"], item["device"]))
    return ports


def probe_esp32_cam_port(port: str, baudrate: int = DEFAULT_BAUDRATE, timeout: float = 0.65) -> dict[str, Any] | None:
    """Envia CMD:PING rápido para confirmar se o dispositivo USB responde ao protocolo SMARTVISION QC."""
    parser = SerialProtocolParser()
    try:
        with serial.Serial(port=port, baudrate=baudrate, timeout=0.1, write_timeout=0.5) as ser:
            time.sleep(0.15)
            ser.reset_input_buffer()
            ser.write(b"CMD:PING\n")
            ser.flush()
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                waiting = ser.in_waiting
                chunk = ser.read(waiting if waiting > 0 else 1)
                if chunk:
                    for pkt in parser.feed(chunk):
                        if pkt.packet_type == PACKET_TYPE_STATUS:
                            return pkt.as_json() or {"camera_ready": True}
    except serial.SerialException:
        return None
    return None


def detect_usb_camera_port(
    baudrate: int = DEFAULT_BAUDRATE,
    probe_firmware: bool = False,
) -> dict[str, Any]:
    """Detecta dispositivos USB-Serial conectados e indica a porta recomendada."""
    all_ports = list_serial_ports()
    usb_ports = [p for p in all_ports if p["is_usb"]]

    if not usb_ports:
        return {
            "usb_detected": False,
            "firmware_verified": False,
            "recommended_port": None,
            "recommended_info": None,
            "usb_ports": [],
            "all_ports": all_ports,
            "message": "Nenhum adaptador USB-Serial / ESP32-CAM detectado.",
        }

    if probe_firmware:
        for candidate in usb_ports:
            status = probe_esp32_cam_port(candidate["device"], baudrate=baudrate)
            if status is not None:
                return {
                    "usb_detected": True,
                    "firmware_verified": True,
                    "recommended_port": candidate["device"],
                    "recommended_info": candidate,
                    "usb_ports": usb_ports,
                    "all_ports": all_ports,
                    "message": f"ESP32-CAM confirmada em {candidate['device']} ({candidate['chip_family']}).",
                }

    best = usb_ports[0]
    return {
        "usb_detected": True,
        "firmware_verified": False,
        "recommended_port": best["device"],
        "recommended_info": best,
        "usb_ports": usb_ports,
        "all_ports": all_ports,
        "message": f"USB conectado em {best['device']} ({best['chip_family']}).",
    }


class ESP32CamSerialClient:
    """Gerenciador de conexão serial com a ESP32-CAM e fila de imagens."""

    def __init__(
        self,
        port: str | None = None,
        baudrate: int = DEFAULT_BAUDRATE,
        auto_reconnect: bool = True,
        duplicate_cooldown_sec: float = 1.5,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.auto_reconnect = auto_reconnect
        self.duplicate_cooldown_sec = duplicate_cooldown_sec

        self._serial: serial.Serial | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._reader_thread: threading.Thread | None = None
        self._wifi_stop_event = threading.Event()
        self._wifi_thread: threading.Thread | None = None
        self.video_transport = "serial"
        self.wifi_endpoint = "http://192.168.4.1/frame.jpg"
        self.wifi_error: str = ""
        self._wifi_last_sequence = 0

        self._parser = SerialProtocolParser()
        self.image_queue: queue.Queue[SerialPacket] = queue.Queue(maxsize=16)

        self.connected = False
        self.last_error: str = ""
        self.bytes_received: int = 0
        self.firmware_responded: bool = False
        self.raw_text_lines: deque[str] = deque(maxlen=20)
        self._ascii_buf = bytearray()

        self.latest_frame_bytes: bytes | None = None
        self.latest_frame_image: np.ndarray | None = None
        self.latest_frame_at: datetime | None = None
        self.latest_frame_seq: int = 0
        self.last_inspection_at: float = 0.0
        self.last_inspection_phash: int | None = None
        self.last_inspection_skip_reason: str = ""
        self.invalid_jpeg_frames: int = 0
        self._frame_times: deque[float] = deque(maxlen=12)
        self.latest_frame_size: int = 0
        self.camera_status: dict[str, Any] = {
            "camera_ready": False,
            "streaming": False,
            "resolution": "QVGA",
            "interval_ms": 0,
            "quality": 63,
            "flash": False,
            "psram": False,
            "wifi_ready": False,
            "wifi_ssid": "SMARTVISION-CAM",
            "wifi_ip": "192.168.4.1",
            "sequence": 0,
            "message": "Aguardando conexão",
        }
        self.last_ack: dict[str, Any] | None = None
        self.last_packet_time: datetime | None = None

        self._last_frame_hash: str = ""
        self._last_frame_seq: int = -1
        self._last_frame_ts: float = 0.0

    def connect(self, port: str | None = None, baudrate: int | None = None) -> tuple[bool, str]:
        """Abre a porta COM e inicia a thread de recepção."""
        if port:
            self.port = port
        if baudrate:
            self.baudrate = baudrate

        if not self.port:
            self.last_error = "Nenhuma porta COM selecionada."
            return False, self.last_error

        self.disconnect()

        try:
            ser = self._open_serial_port()
            # Pequena pausa após abertura da porta caso DTR/RTS reinicie a placa
            time.sleep(0.35)
            ser.reset_input_buffer()

            with self._lock:
                self._serial = ser
                self.connected = True
                self.last_error = ""
                self.bytes_received = 0
                self.firmware_responded = False
                self.raw_text_lines.clear()
                self._ascii_buf.clear()
                self._wifi_last_sequence = 0
                # Não misture erros da conexão anterior com o diagnóstico atual.
                self._parser = SerialProtocolParser()
                self.last_ack = None
                self.last_packet_time = None
                self.last_error = ""
                self.camera_status.update(
                    {
                        "camera_ready": False,
                        "streaming": False,
                        "message": "Aguardando resposta da câmera",
                    }
                )
                self.latest_frame_bytes = None
                self.latest_frame_image = None
                self.latest_frame_at = None
                self.latest_frame_seq = 0
                self.latest_frame_size = 0
                self.last_inspection_at = 0.0
                self.last_inspection_phash = None
                self.last_inspection_skip_reason = ""
                self._frame_times.clear()
                self.invalid_jpeg_frames = 0
                while not self.image_queue.empty():
                    try:
                        self.image_queue.get_nowait()
                    except queue.Empty:
                        break

            self._stop_event.clear()
            self._reader_thread = threading.Thread(
                target=self._read_loop,
                name="ESP32CamSerialReader",
                daemon=True,
            )
            self._reader_thread.start()

            logger.info("Conectado à ESP32-CAM em %s @ %d bps.", self.port, self.baudrate)
            self.send_command("CMD:PING")
            if self.video_transport == "wifi":
                self.send_command("CMD:SET_TRANSPORT:WIFI")
                self.start_wifi_receiver()
            return True, f"Conectado em {self.port} ({self.baudrate} bps)"
        except serial.SerialException as exc:
            self.connected = False
            self.last_error = f"Erro ao abrir porta {self.port}: {exc}"
            logger.error(self.last_error)
            return False, self.last_error

    def disconnect(self) -> None:
        """Encerra a thread de leitura e fecha a porta serial com segurança."""
        self.stop_wifi_receiver()
        self._stop_event.set()
        if self._reader_thread and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.5)
        self._reader_thread = None

        with self._lock:
            if self._serial and self._serial.is_open:
                try:
                    self._serial.close()
                except serial.SerialException:
                    pass
            self._serial = None
            self.connected = False
        logger.info("Conexão serial encerrada.")

    def auto_connect_usb(
        self,
        baudrate: int | None = None,
        probe_firmware: bool = False,
    ) -> tuple[bool, str]:
        """Detecta automaticamente o cabo USB-TTL/ESP32-CAM conectado e realiza a conexão."""
        target_baud = baudrate or self.baudrate
        detection = detect_usb_camera_port(baudrate=target_baud, probe_firmware=probe_firmware)
        if not detection["usb_detected"] or not detection["recommended_port"]:
            self.last_error = detection["message"]
            return False, detection["message"]
        return self.connect(port=detection["recommended_port"], baudrate=target_baud)

    def send_command(self, command: str) -> bool:
        """Envia comando textual terminado em '\\n' para a ESP32-CAM."""
        with self._lock:
            if not self._serial or not self._serial.is_open:
                self.last_error = "Porta serial desconectada."
                return False
            try:
                msg = (command.strip() + "\n").encode("utf-8")
                self._serial.write(msg)
                self._serial.flush()
                return True
            except serial.SerialException as exc:
                self.last_error = f"Falha ao enviar comando '{command}': {exc}"
                self.connected = False
                logger.error(self.last_error)
                return False

    def request_capture(self) -> bool:
        return self.send_command("CMD:CAPTURE")

    def start_auto_capture(self) -> bool:
        return self.send_command("CMD:START")

    def stop_auto_capture(self) -> bool:
        return self.send_command("CMD:STOP")

    def request_status(self) -> bool:
        return self.send_command("CMD:STATUS")

    def set_resolution(self, resolution_code: str) -> bool:
        return self.send_command(f"CMD:SET_RES:{resolution_code}")

    def set_interval_ms(self, interval_ms: int) -> bool:
        return self.send_command(f"CMD:SET_INTERVAL:{int(interval_ms)}")

    def set_quality(self, quality: int) -> bool:
        return self.send_command(f"CMD:SET_QUALITY:{int(quality)}")

    def set_flash(self, enabled: bool) -> bool:
        return self.send_command(f"CMD:FLASH:{1 if enabled else 0}")

    def set_video_transport(self, transport: str) -> tuple[bool, str]:
        """Seleciona envio de imagens pela UART ou pelo ponto de acesso Wi-Fi da placa."""
        target = transport.strip().lower()
        if target not in {"serial", "wifi"}:
            return False, "Transporte inválido. Use 'serial' ou 'wifi'."
        if not self.connected:
            return False, "Conecte a porta COM antes de trocar o transporte de vídeo."
        if target == self.video_transport:
            if target == "wifi":
                self.start_wifi_receiver()
            return True, f"Transporte de vídeo: {target}"

        command = "CMD:SET_TRANSPORT:WIFI" if target == "wifi" else "CMD:SET_TRANSPORT:SERIAL"
        if not self.send_command(command):
            return False, self.last_error or "Não foi possível enviar o comando à câmera."

        self.video_transport = target
        while not self.image_queue.empty():
            try:
                self.image_queue.get_nowait()
            except queue.Empty:
                break
        self._wifi_last_sequence = 0
        if target == "wifi":
            self.wifi_error = ""
            self.start_wifi_receiver()
        else:
            self.stop_wifi_receiver()
        return True, f"Transporte de vídeo alterado para {target.upper()}."

    def start_wifi_receiver(self) -> None:
        """Inicia uma thread que busca somente frames novos do endpoint da ESP32-CAM."""
        if self._wifi_thread and self._wifi_thread.is_alive():
            return
        self._wifi_stop_event.clear()
        self._wifi_thread = threading.Thread(
            target=self._wifi_read_loop,
            name="ESP32CamWifiReader",
            daemon=True,
        )
        self._wifi_thread.start()

    def stop_wifi_receiver(self) -> None:
        self._wifi_stop_event.set()
        if self._wifi_thread and self._wifi_thread.is_alive():
            self._wifi_thread.join(timeout=1.0)
        self._wifi_thread = None

    def _wifi_read_loop(self) -> None:
        while not self._wifi_stop_event.is_set():
            url = f"{self.wifi_endpoint}?after={self._wifi_last_sequence}"
            try:
                with urlopen(url, timeout=0.6) as response:
                    if response.status != 200:
                        time.sleep(0.03)
                        continue
                    payload = response.read(MAX_PAYLOAD_BYTES + 1)
                    sequence = int(response.headers.get("X-Frame-Sequence", "0"))

                if not payload or len(payload) > MAX_PAYLOAD_BYTES or not payload.startswith(b"\xff\xd8"):
                    self.wifi_error = "A câmera enviou um frame Wi-Fi inválido."
                    time.sleep(0.05)
                    continue
                if sequence <= self._wifi_last_sequence:
                    time.sleep(0.02)
                    continue

                self._wifi_last_sequence = sequence
                now_mono = time.monotonic()
                now = datetime.now()
                packet = SerialPacket(
                    packet_type=PACKET_TYPE_IMAGE,
                    sequence_id=sequence,
                    payload=payload,
                    crc32=0,
                    received_at=now,
                    sha256=hashlib.sha256(payload).hexdigest(),
                )
                self.latest_frame_bytes = payload
                self.latest_frame_at = now
                self.latest_frame_seq = sequence
                self.latest_frame_size = len(payload)
                self._frame_times.append(now_mono)
                self.wifi_error = ""

                if self.image_queue.full():
                    try:
                        self.image_queue.get_nowait()
                    except queue.Empty:
                        pass
                self.image_queue.put_nowait(packet)
            except (URLError, TimeoutError, OSError, ValueError) as exc:
                self.wifi_error = f"Sem conexão com {self.wifi_endpoint}: {exc}"
                time.sleep(0.25)
            except Exception as exc:
                self.wifi_error = f"Falha no receptor Wi-Fi: {exc}"
                logger.warning(self.wifi_error)
                time.sleep(0.25)

    def get_next_image(self, timeout: float = 0.05) -> SerialPacket | None:
        """Obtém o próximo frame de imagem validado da fila."""
        try:
            return self.image_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def get_diagnostics(self) -> dict[str, Any]:
        """Retorna estatísticas de integridade da comunicação serial."""
        frame_times = list(self._frame_times)
        fps = (
            (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])
            if len(frame_times) >= 2 and frame_times[-1] > frame_times[0]
            else 0.0
        )
        return {
            "port": self.port or "Não selecionada",
            "baudrate": self.baudrate,
            "connected": self.connected,
            "firmware_responded": self.firmware_responded,
            "bytes_received": self.bytes_received,
            "packets_ok": self._parser.packets_ok,
            "crc_errors": self._parser.crc_errors,
            "framing_errors": self._parser.framing_errors,
            "queue_size": self.image_queue.qsize(),
            "video_transport": self.video_transport,
            "wifi_error": self.wifi_error,
            "preview_fps": round(fps, 1),
            "frame_size_bytes": self.latest_frame_size,
            "invalid_jpeg_frames": self.invalid_jpeg_frames,
            "last_error": self.last_error,
            "last_ack": dict(self.last_ack) if self.last_ack else None,
            "last_packet_time": (
                self.last_packet_time.strftime("%H:%M:%S")
                if self.last_packet_time
                else "-"
            ),
            "raw_text_tail": list(self.raw_text_lines),
            "camera_status": dict(self.camera_status),
        }

    def _open_serial_port(self) -> serial.Serial:
        """Open UART with DTR/RTS inactive to avoid unintentionally resetting ESP32."""
        ser = serial.Serial(
            port=None,
            baudrate=self.baudrate,
            timeout=0.01,
            write_timeout=1.0,
            rtscts=False,
            dsrdtr=False,
        )
        ser.dtr = False
        ser.rts = False
        ser.port = self.port
        ser.open()
        return ser

    def _capture_ascii_diagnostics(self, data: bytes) -> None:
        """Captura eventuais linhas de texto ASCII (ex: boot ESP32 ou firmware antigo)."""
        if self.firmware_responded:
            return
        for b in data:
            if b == 10:  # '\n'
                line = self._ascii_buf.decode("utf-8", errors="ignore").strip()
                self._ascii_buf.clear()
                if line and any(ch.isalpha() for ch in line):
                    self.raw_text_lines.append(line[:180])
            elif 32 <= b <= 126:
                if len(self._ascii_buf) < 200:
                    self._ascii_buf.append(b)
            elif b not in (13, 9):
                self._ascii_buf.clear()

    def _is_duplicate_frame(self, packet: SerialPacket) -> bool:
        """Protege contra inspeções duplicadas causadas por falhas/retransmissões seriais."""
        now = time.monotonic()
        if packet.sequence_id == self._last_frame_seq and packet.sequence_id > 0:
            return True
        if (
            packet.sha256
            and packet.sha256 == self._last_frame_hash
            and (now - self._last_frame_ts) < self.duplicate_cooldown_sec
        ):
            return True
        self._last_frame_seq = packet.sequence_id
        self._last_frame_hash = packet.sha256
        self._last_frame_ts = now
        return False

    def _read_loop(self) -> None:
        while not self._stop_event.is_set():
            ser = None
            with self._lock:
                ser = self._serial

            if ser is None or not ser.is_open:
                if self.auto_reconnect and self.port:
                    self._attempt_reconnect()
                    time.sleep(1.0)
                    continue
                break

            try:
                waiting = ser.in_waiting
                data = ser.read(waiting if waiting > 0 else 1)
                if not data:
                    continue

                self.bytes_received += len(data)
                # A maioria dos blocos do vídeo é binária; evitar percorrer cada
                # byte JPEG em Python só para procurar mensagens ASCII de boot.
                if data.isascii() and b"\n" in data:
                    self._capture_ascii_diagnostics(data)

                packets = self._parser.feed(data)
                for pkt in packets:
                    self.firmware_responded = True
                    self.last_packet_time = pkt.received_at
                    if pkt.packet_type == PACKET_TYPE_STATUS:
                        info = pkt.as_json()
                        if info:
                            self.camera_status.update(info)
                    elif pkt.packet_type == PACKET_TYPE_ACK:
                        ack = pkt.as_json()
                        if ack:
                            self.last_ack = ack
                            if not ack.get("ok", True):
                                self.last_error = ack.get("detail", "Erro na ESP32-CAM")
                    elif pkt.packet_type == PACKET_TYPE_IMAGE:
                        # CRC confirma o transporte, mas não garante que o
                        # codificador produziu um JPEG completo. Não publique
                        # frames truncados para o navegador.
                        if not (pkt.payload.startswith(b"\xff\xd8") and pkt.payload.endswith(b"\xff\xd9")):
                            self.invalid_jpeg_frames += 1
                            continue
                        decoded = cv2.imdecode(
                            np.frombuffer(pkt.payload, dtype=np.uint8),
                            cv2.IMREAD_COLOR,
                        )
                        if decoded is None or decoded.size == 0:
                            self.invalid_jpeg_frames += 1
                            continue

                        # Normalize the received stream as a browser-friendly JPEG
                        # before each fast Streamlit image update.
                        ok, normalized = cv2.imencode(
                            ".jpg",
                            decoded,
                            [cv2.IMWRITE_JPEG_QUALITY, 88],
                        )
                        if not ok:
                            self.invalid_jpeg_frames += 1
                            continue

                        self.latest_frame_bytes = normalized.tobytes()
                        self.latest_frame_image = decoded
                        self.latest_frame_at = pkt.received_at
                        self.latest_frame_seq = pkt.sequence_id
                        self.latest_frame_size = len(pkt.payload)
                        self._frame_times.append(time.monotonic())
                        if self._is_duplicate_frame(pkt):
                            logger.warning(
                                "Frame duplicado descartado (seq=%d).", pkt.sequence_id
                            )
                            continue
                        if self.image_queue.full():
                            try:
                                self.image_queue.get_nowait()
                            except queue.Empty:
                                pass
                        self.image_queue.put_nowait(pkt)
            except serial.SerialException as exc:
                self.connected = False
                self.last_error = f"Conexão serial perdida: {exc}"
                logger.warning(self.last_error)
                with self._lock:
                    if self._serial:
                        try:
                            self._serial.close()
                        except serial.SerialException:
                            pass
                        self._serial = None
                if self.auto_reconnect:
                    time.sleep(1.5)
                    self._attempt_reconnect()
                else:
                    break

    def _attempt_reconnect(self) -> None:
        if not self.port or self._stop_event.is_set():
            return
        try:
            ser = self._open_serial_port()
            with self._lock:
                self._serial = ser
                self.connected = True
                self.last_error = ""
            logger.info("ESP32-CAM reconectada em %s.", self.port)
            self.send_command("CMD:PING")
        except serial.SerialException:
            self.connected = False
