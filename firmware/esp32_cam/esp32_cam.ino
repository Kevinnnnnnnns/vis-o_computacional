/*
 * SMARTVISION QC - Firmware ESP32-CAM (AI Thinker / OV2640)
 * Protocolo Serial Binário Confiável v1.0
 *
 * Estrutura do Pacote (ESP32 -> PC):
 *   [0..3]   Magic Header: 0xAA 0x55 'S' 'V'
 *   [4]      Packet Type : 0x01=IMAGE(JPEG), 0x02=STATUS(JSON), 0x03=ACK(JSON)
 *   [5..8]   Sequence ID : uint32 little-endian
 *   [9..12]  Payload Len : uint32 little-endian
 *   [13..N]  Payload     : JPEG bytes ou JSON UTF-8
 *   [N+1..4] CRC32       : uint32 little-endian (IEEE 802.3 sobre Payload)
 *   [N+5..8] End Marker  : 0x55 0xAA 0x0D 0x0A
 *
 * Comandos (PC -> ESP32, terminados em '\n'):
 *   CMD:PING
 *   CMD:STATUS
 *   CMD:CAPTURE
 *   CMD:START
 *   CMD:STOP
 *   CMD:SET_RES:<QVGA|VGA|SVGA|XGA|SXGA|UXGA>
 *   CMD:SET_INTERVAL:<ms>
 *   CMD:SET_QUALITY:<10..63>
 *   CMD:SET_TRANSPORT:<WIFI|SERIAL>
 *   CMD:FLASH:<0|1>
 */

#include "esp_camera.h"
#include "Arduino.h"
#include "WiFi.h"
#include "WiFiServer.h"
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"

// ============================================================================
// CONFIGURAÇÃO DE HARDWARE (ESP32-CAM AI THINKER)
// ============================================================================
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27

#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

#define FLASH_GPIO_NUM     4
#define STATUS_LED_PIN    33  // LED vermelho onboard (nível lógico invertido)

// Taxa serial padrão (deve coincidir com a selecionada no SMARTVISION QC)
#define SERIAL_BAUDRATE   921600
#define WIFI_AP_SSID      "SMARTVISION-CAM"

// ============================================================================
// CONSTANTES DO PROTOCOLO
// ============================================================================
static const uint8_t MAGIC_HEADER[4] = {0xAA, 0x55, 0x53, 0x56}; // AA 55 'S' 'V'
static const uint8_t END_MARKER[4]   = {0x55, 0xAA, 0x0D, 0x0A};

static const uint8_t PKT_IMAGE  = 0x01;
static const uint8_t PKT_STATUS = 0x02;
static const uint8_t PKT_ACK    = 0x03;

// ============================================================================
// ESTADO DA ESTAÇÃO DE CAPTURA
// ============================================================================
bool cameraReady = false;
bool autoCaptureEnabled = false;
bool flashEnabled = false;
bool wifiVideoTransport = false;
bool wifiApReady = false;
unsigned long captureIntervalMs = 0;
unsigned long lastCaptureTime = 0;
uint32_t sequenceCounter = 0;
String currentResolution = "QQVGA";
int currentQuality = 63;
framesize_t activeFrameSize = FRAMESIZE_QQVGA;
WiFiServer frameServer(80);
uint8_t* latestJpegBuffer = nullptr;
size_t latestJpegLength = 0;
uint32_t latestJpegSequence = 0;

String rxBuffer = "";

// ============================================================================
// CRC32 IEEE 802.3 (compatível com zlib.crc32 no Python)
// ============================================================================
uint32_t computeCRC32(const uint8_t* data, size_t length) {
  // Tabela nibble: reduz de 8 passos por byte para 2, acelerando o CRC dos JPEGs.
  static const uint32_t table[16] = {
    0x00000000, 0x1DB71064, 0x3B6E20C8, 0x26D930AC,
    0x76DC4190, 0x6B6B51F4, 0x4DB26158, 0x5005713C,
    0xEDB88320, 0xF00F9344, 0xD6D6A3E8, 0xCB61B38C,
    0x9B64C2B0, 0x86D3D2D4, 0xA00AE278, 0xBDBDF21C
  };
  uint32_t crc = 0xFFFFFFFF;
  for (size_t i = 0; i < length; i++) {
    crc ^= data[i];
    crc = (crc >> 4) ^ table[crc & 0x0F];
    crc = (crc >> 4) ^ table[crc & 0x0F];
  }
  return ~crc;
}

void writeUint32LE(uint32_t value) {
  uint8_t buf[4];
  buf[0] = (uint8_t)(value & 0xFF);
  buf[1] = (uint8_t)((value >> 8) & 0xFF);
  buf[2] = (uint8_t)((value >> 16) & 0xFF);
  buf[3] = (uint8_t)((value >> 24) & 0xFF);
  Serial.write(buf, 4);
}

void sendPacket(uint8_t pktType, const uint8_t* payload, uint32_t length) {
  sequenceCounter++;
  uint32_t crc = computeCRC32(payload, length);

  Serial.write(MAGIC_HEADER, 4);
  Serial.write(&pktType, 1);
  writeUint32LE(sequenceCounter);
  writeUint32LE(length);

  if (length > 0 && payload != nullptr) {
    // Envio em blocos para estabilidade do buffer UART
    const size_t CHUNK_SIZE = 4096;
    size_t offset = 0;
    while (offset < length) {
      size_t toWrite = length - offset;
      if (toWrite > CHUNK_SIZE) toWrite = CHUNK_SIZE;
      Serial.write(payload + offset, toWrite);
      offset += toWrite;
    }
  }

  writeUint32LE(crc);
  Serial.write(END_MARKER, 4);
  Serial.flush();
}

void sendStatusPacket(const String& eventMsg = "OK") {
  String json = "{";
  json += "\"camera_ready\":" + String(cameraReady ? "true" : "false") + ",";
  json += "\"streaming\":" + String(autoCaptureEnabled ? "true" : "false") + ",";
  json += "\"resolution\":\"" + currentResolution + "\",";
  json += "\"interval_ms\":" + String(captureIntervalMs) + ",";
  json += "\"quality\":" + String(currentQuality) + ",";
  json += "\"flash\":" + String(flashEnabled ? "true" : "false") + ",";
  json += "\"psram\":" + String(psramFound() ? "true" : "false") + ",";
  json += "\"wifi_ready\":" + String(wifiApReady ? "true" : "false") + ",";
  json += "\"wifi_ssid\":\"" WIFI_AP_SSID "\",\"wifi_ip\":\"192.168.4.1\",";
  json += "\"sequence\":" + String(sequenceCounter) + ",";
  json += "\"message\":\"" + eventMsg + "\"";
  json += "}";

  sendPacket(PKT_STATUS, (const uint8_t*)json.c_str(), json.length());
}

void sendAckPacket(bool ok, const String& command, const String& detail) {
  String json = "{";
  json += "\"ok\":" + String(ok ? "true" : "false") + ",";
  json += "\"command\":\"" + command + "\",";
  json += "\"detail\":\"" + detail + "\"";
  json += "}";

  sendPacket(PKT_ACK, (const uint8_t*)json.c_str(), json.length());
}

framesize_t parseFrameSize(const String& resName, String& normalized) {
  String upper = resName;
  upper.trim();
  upper.toUpperCase();
  if (upper == "QQVGA") { normalized = "QQVGA"; return FRAMESIZE_QQVGA; }
  if (upper == "QVGA") { normalized = "QVGA"; return FRAMESIZE_QVGA; }
  if (upper == "VGA")  { normalized = "VGA";  return FRAMESIZE_VGA; }
  if (upper == "SVGA") { normalized = "SVGA"; return FRAMESIZE_SVGA; }
  if (upper == "XGA")  { normalized = "XGA";  return FRAMESIZE_XGA; }
  if (upper == "SXGA") { normalized = "SXGA"; return FRAMESIZE_SXGA; }
  if (upper == "UXGA") { normalized = "UXGA"; return FRAMESIZE_UXGA; }
  normalized = "VGA";
  return FRAMESIZE_VGA;
}

bool initCamera(framesize_t frameSize, const String& resolutionName) {
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  // Capture in RGB565, then encode JPEG in software before serial transmission.
  config.pixel_format = PIXFORMAT_RGB565;

  if (psramFound()) {
    config.frame_size   = frameSize;
    config.jpeg_quality = 12; // Unused by RGB565 capture; frame2jpg uses currentQuality.
    // Dois buffers deixam a captura do sensor avançar enquanto o firmware
    // converte o frame anterior de RGB565 para JPEG e o envia pela serial.
    config.fb_count     = 2;
    config.grab_mode    = CAMERA_GRAB_LATEST;
  } else {
    config.frame_size   = frameSize;
    config.jpeg_quality = 12;
    config.fb_count     = 1;
    config.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;
    currentQuality      = 40;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    return false;
  }
  activeFrameSize = frameSize;
  currentResolution = resolutionName;

  sensor_t* s = esp_camera_sensor_get();
  if (s != nullptr) {
    s->set_brightness(s, 0);
    s->set_contrast(s, 0);
    s->set_saturation(s, 0);
    s->set_whitebal(s, 1);
    s->set_awb_gain(s, 1);
    s->set_exposure_ctrl(s, 1);
    s->set_gain_ctrl(s, 1);
  }

  // Descarta primeiros frames para estabilizar exposição
  for (int i = 0; i < 2; i++) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (fb) esp_camera_fb_return(fb);
  }
  return true;
}

bool captureAndSendFrame() {
  if (!cameraReady) {
    sendAckPacket(false, "CAPTURE", "Camera OV2640 nao inicializada");
    return false;
  }

  digitalWrite(STATUS_LED_PIN, LOW); // Acende LED status durante captura

  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    digitalWrite(STATUS_LED_PIN, HIGH);
    sendAckPacket(false, "CAPTURE", "Falha ao obter framebuffer da OV2640");
    return false;
  }

  if (fb->len == 0 || fb->buf == nullptr) {
    esp_camera_fb_return(fb);
    digitalWrite(STATUS_LED_PIN, HIGH);
    sendAckPacket(false, "CAPTURE", "Frame vazio recebido do sensor");
    return false;
  }

  uint8_t* jpegBuffer = nullptr;
  size_t jpegLength = 0;
  int jpegQuality = map(currentQuality, 10, 63, 95, 30);
  jpegQuality = constrain(jpegQuality, 30, 95);

  bool converted = frame2jpg(fb, (uint8_t)jpegQuality, &jpegBuffer, &jpegLength);
  esp_camera_fb_return(fb);

  if (!converted || jpegBuffer == nullptr || jpegLength == 0) {
    if (jpegBuffer != nullptr) free(jpegBuffer);
    digitalWrite(STATUS_LED_PIN, HIGH);
    sendAckPacket(false, "CAPTURE", "Falha ao converter RGB565 para JPEG");
    return false;
  }

  if (wifiVideoTransport) {
    if (latestJpegBuffer != nullptr) free(latestJpegBuffer);
    latestJpegBuffer = jpegBuffer;
    latestJpegLength = jpegLength;
    latestJpegSequence = ++sequenceCounter;
  } else {
    sendPacket(PKT_IMAGE, jpegBuffer, (uint32_t)jpegLength);
    free(jpegBuffer);
  }

  digitalWrite(STATUS_LED_PIN, HIGH);
  return true;
}

void handleCommand(String cmd) {
  cmd.trim();
  if (cmd.length() == 0) return;

  if (cmd == "CMD:PING" || cmd == "CMD:STATUS") {
    sendStatusPacket("STATUS_OK");
    return;
  }

  if (cmd == "CMD:CAPTURE") {
    captureAndSendFrame();
    return;
  }

  if (cmd == "CMD:START") {
    autoCaptureEnabled = true;
    lastCaptureTime = 0; // Captura imediatamente no próximo ciclo
    sendStatusPacket("AUTO_CAPTURE_STARTED");
    return;
  }

  if (cmd == "CMD:STOP") {
    autoCaptureEnabled = false;
    sendStatusPacket("AUTO_CAPTURE_STOPPED");
    return;
  }

  if (cmd == "CMD:SET_TRANSPORT:WIFI") {
    wifiVideoTransport = true;
    sendStatusPacket("TRANSPORT_WIFI");
    return;
  }

  if (cmd == "CMD:SET_TRANSPORT:SERIAL") {
    wifiVideoTransport = false;
    if (latestJpegBuffer != nullptr) free(latestJpegBuffer);
    latestJpegBuffer = nullptr;
    latestJpegLength = 0;
    latestJpegSequence = 0;
    sendStatusPacket("TRANSPORT_SERIAL");
    return;
  }

  if (cmd.startsWith("CMD:SET_RES:")) {
    String arg = cmd.substring(12);
    String norm;
    framesize_t fsize = parseFrameSize(arg, norm);
    if (!cameraReady) {
      sendAckPacket(false, "SET_RES", "Camera nao inicializada");
    } else if (fsize == activeFrameSize) {
      sendStatusPacket("RESOLUTION_UPDATED");
    } else {
      bool resumeStreaming = autoCaptureEnabled;
      framesize_t previousSize = activeFrameSize;
      String previousResolution = currentResolution;
      autoCaptureEnabled = false;
      cameraReady = false;
      esp_camera_deinit();

      if (initCamera(fsize, norm)) {
        cameraReady = true;
        autoCaptureEnabled = resumeStreaming;
        lastCaptureTime = 0;
        sendStatusPacket("RESOLUTION_UPDATED");
      } else {
        cameraReady = initCamera(previousSize, previousResolution);
        autoCaptureEnabled = resumeStreaming && cameraReady;
        sendAckPacket(false, "SET_RES", "Falha ao reinicializar camera na resolucao solicitada");
      }
    }
    return;
  }

  if (cmd.startsWith("CMD:SET_INTERVAL:")) {
    long val = cmd.substring(17).toInt();
    if (val < 0) val = 0;
    if (val > 60000) val = 60000;
    captureIntervalMs = (unsigned long)val;
    sendStatusPacket("INTERVAL_UPDATED");
    return;
  }

  if (cmd.startsWith("CMD:SET_QUALITY:")) {
    int q = cmd.substring(16).toInt();
    if (q < 10) q = 10;
    if (q > 63) q = 63;
    // Apply this setting in the RGB565-to-JPEG conversion step.
    currentQuality = q;
    sendStatusPacket("QUALITY_UPDATED");
    return;
  }

  if (cmd.startsWith("CMD:FLASH:")) {
    int state = cmd.substring(10).toInt();
    flashEnabled = (state != 0);
    digitalWrite(FLASH_GPIO_NUM, flashEnabled ? HIGH : LOW);
    sendStatusPacket("FLASH_UPDATED");
    return;
  }

  sendAckPacket(false, cmd, "Comando desconhecido");
}

void handleWifiFrameRequest() {
  WiFiClient client = frameServer.available();
  if (!client) return;

  client.setTimeout(100);
  String requestLine = client.readStringUntil('\n');
  requestLine.trim();
  int firstSpace = requestLine.indexOf(' ');
  int secondSpace = requestLine.indexOf(' ', firstSpace + 1);
  String path = (firstSpace >= 0 && secondSpace > firstSpace)
      ? requestLine.substring(firstSpace + 1, secondSpace)
      : String("");

  while (client.connected()) {
    String headerLine = client.readStringUntil('\n');
    if (headerLine.length() <= 1) break;
  }

  if (!path.startsWith("/frame.jpg")) {
    client.print("HTTP/1.1 404 Not Found\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
    client.stop();
    return;
  }

  uint32_t afterSequence = 0;
  int afterPos = path.indexOf("after=");
  if (afterPos >= 0) afterSequence = (uint32_t)path.substring(afterPos + 6).toInt();

  if (latestJpegBuffer == nullptr || latestJpegLength == 0 || latestJpegSequence <= afterSequence) {
    client.print("HTTP/1.1 204 No Content\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
    client.stop();
    return;
  }

  client.print("HTTP/1.1 200 OK\r\nContent-Type: image/jpeg\r\nCache-Control: no-store\r\nConnection: close\r\n");
  client.print("Content-Length: ");
  client.print(latestJpegLength);
  client.print("\r\nX-Frame-Sequence: ");
  client.print(latestJpegSequence);
  client.print("\r\n\r\n");
  client.write(latestJpegBuffer, latestJpegLength);
  client.flush();
  client.stop();
}

void processSerialInput() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      handleCommand(rxBuffer);
      rxBuffer = "";
    } else if (c != '\r') {
      if (rxBuffer.length() < 128) {
        rxBuffer += c;
      } else {
        rxBuffer = "";
      }
    }
  }
}

void setup() {
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0); // Evita reset por queda momentânea de tensão

  pinMode(FLASH_GPIO_NUM, OUTPUT);
  digitalWrite(FLASH_GPIO_NUM, LOW);
  pinMode(STATUS_LED_PIN, OUTPUT);
  digitalWrite(STATUS_LED_PIN, HIGH);

  Serial.setRxBufferSize(1024);
  Serial.begin(SERIAL_BAUDRATE);
  delay(300);

  // O PC desta instalação usa Ethernet. Desative o rádio Wi-Fi para liberar
  // memória e tempo de CPU para a conversão RGB565->JPEG e a UART.
  WiFi.mode(WIFI_OFF);
  wifiApReady = false;

  cameraReady = initCamera(activeFrameSize, currentResolution);
  sendStatusPacket(cameraReady ? "BOOT_OK" : "CAMERA_INIT_FAILED");
}

void loop() {
  processSerialInput();
  if (autoCaptureEnabled && cameraReady) {
    unsigned long now = millis();
    if (lastCaptureTime == 0 || (now - lastCaptureTime >= captureIntervalMs)) {
      lastCaptureTime = now;
      captureAndSendFrame();
    }
  }

  delay(1);
}
