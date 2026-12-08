#include <Arduino.h>
#include "esp_camera.h"
#include <WiFi.h>
#include <WebServer.h>
#include "esp_http_server.h"

const char *ssid = "POCO M3";
const char *password = "ayamgoreng";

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

#define LED_FLASH_PIN      4  // Lampu flash bawaan (dimatikan)
const int STATUS_OUT_PIN = 13; // Pin IO13 terhubung ke D19 ESP32

// Server perintah dari Python (Port 82) & Server streaming kamera (Port 81)
WebServer cmdServer(82);
httpd_handle_t stream_httpd = NULL;

// 3. HANDLER STREAMING MJPEG (http://<IP>:81/stream)
static esp_err_t stream_handler(httpd_req_t *req) {
  camera_fb_t *fb = NULL;
  esp_err_t res = httpd_resp_set_type(req, "multipart/x-mixed-replace;boundary=frame");
  if (res != ESP_OK) {
    return res;
  }

  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  char part_buf[64];

  while (true) {
    fb = esp_camera_fb_get();
    if (!fb) {
      Serial.println("[ERROR] Gagal membaca frame dari sensor kamera");
      res = ESP_FAIL;
    } else {
      if (fb->format != PIXFORMAT_JPEG) {
        esp_camera_fb_return(fb);
        fb = NULL;
        continue;
      }

      size_t hlen = snprintf(
        part_buf,
        sizeof(part_buf),
        "\r\n--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n",
        fb->len
      );

      res = httpd_resp_send_chunk(req, part_buf, hlen);
      if (res == ESP_OK) {
        res = httpd_resp_send_chunk(req, (const char *)fb->buf, fb->len);
      }

      esp_camera_fb_return(fb);
      fb = NULL;
    }

    if (res != ESP_OK) {
      break;
    }
  }
  return res;
}

void startCameraStreamServer() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 81;
  config.ctrl_port = 32769;

  httpd_uri_t stream_uri = {
    .uri      = "/stream",
    .method   = HTTP_GET,
    .handler  = stream_handler,
    .user_ctx = NULL
  };

  if (httpd_start(&stream_httpd, &config) == ESP_OK) {
    httpd_register_uri_handler(stream_httpd, &stream_uri);
    Serial.println("[OK] Server MJPEG Stream aktif di port 81 (/stream)");
  } else {
    Serial.println("[ERROR] Gagal memulai server streaming port 81");
  }
}
// 4. HANDLER SINYAL DETEKSI WAJAH DARI PYTHON (Port 82)
void handleFaceSignal() {
  if (cmdServer.hasArg("detected") && cmdServer.arg("detected") == "1") {
    digitalWrite(STATUS_OUT_PIN, HIGH);
    cmdServer.send(200, "text/plain", "IO13=HIGH");
  } else {
    digitalWrite(STATUS_OUT_PIN, LOW);
    cmdServer.send(200, "text/plain", "IO13=LOW");
  }
}

void handleRootStatus() {
  cmdServer.send(200, "text/plain", "ESP32-CAM Smart TV Guardian Aktif");
}

// 5. SETUP & LOOP UTAMA

void setup() {
  Serial.begin(115200);
  Serial.setDebugOutput(false);
  Serial.println();

  // Pastikan flash mati dan pin sinyal IO13 dalam kondisi LOW saat mulai
  pinMode(LED_FLASH_PIN, OUTPUT);
  digitalWrite(LED_FLASH_PIN, LOW);

  pinMode(STATUS_OUT_PIN, OUTPUT);
  digitalWrite(STATUS_OUT_PIN, LOW);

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
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size   = FRAMESIZE_VGA; // Resolusi 640x480 optimal untuk YuNet CV
  config.jpeg_quality = 12;
  config.fb_count     = 1;
  config.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;
  config.fb_location  = CAMERA_FB_IN_PSRAM;

  if (psramFound()) {
    config.jpeg_quality = 10;
    config.fb_count     = 2;
    config.grab_mode    = CAMERA_GRAB_LATEST; // Selalu ambil frame terbaru (anti-delay)
  } else {
    config.frame_size   = FRAMESIZE_SVGA;
    config.fb_location  = CAMERA_FB_IN_DRAM;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("[ERROR] Inisialisasi kamera gagal: 0x%x\n", err);
    return;
  }

  sensor_t *s = esp_camera_sensor_get();
  if (s != NULL) {
    s->set_framesize(s, FRAMESIZE_VGA);
    s->set_brightness(s, 1);
    s->set_contrast(s, 1);
  }

  WiFi.begin(ssid, password);
  WiFi.setSleep(false);

  Serial.print("Menghubungkan ke Wi-Fi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println("\n[OK] Wi-Fi terhubung!");

  // Jalankan server streaming port 81 & server perintah IO13 port 82
  startCameraStreamServer();

  cmdServer.on("/", handleRootStatus);
  cmdServer.on("/face", handleFaceSignal);
  cmdServer.begin();

  Serial.println("=========================================");
  Serial.print("IP ESP32-CAM : ");
  Serial.println(WiFi.localIP());
  Serial.print("Stream URL   : http://");
  Serial.print(WiFi.localIP());
  Serial.println(":81/stream");
  Serial.println("=========================================");
}

void loop() {
  cmdServer.handleClient();
  delay(5);
}