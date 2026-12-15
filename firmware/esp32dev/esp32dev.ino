 #include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <IRremoteESP8266.h>
#include <IRsend.h>

const char* ssid = "POCO M3";
const char* password = "ayamgoreng";
// Pastikan IP ini sama dengan IPv4 Laptop kamu (cek via ipconfig di CMD)
const char* serverUrl = "http://10.172.68.174:5000/api/telemetry";

const int trigPin = 2;       
const int echoPin = 4;
const int camInputPin = 19;  
const int buzzerPin = 26;    
const uint16_t irPin = 13;   

IRsend irsend(irPin, false);

unsigned long lastSampleMs = 0;
const unsigned long SAMPLE_INTERVAL_MS = 500; // Interval 500 ms (2 Hz)

unsigned long waktuTerakhirTembakIR = 0;
const unsigned long IR_COOLDOWN_MS = 6000;    // Jeda 6 detik agar tombol power tidak memicu ulang

// Kontrol Buzzer Aktif via Transistor NPN BC547 (HIGH = Nyala, LOW = Mati)
void setBuzzer(bool nyala) {
  digitalWrite(buzzerPin, nyala ? HIGH : LOW);
}

void setup() {
  // Matikan Buzzer secepat mungkin saat ESP32 baru mendapat daya (mengatasi strapping D14)
  pinMode(buzzerPin, OUTPUT);
  digitalWrite(buzzerPin, LOW);

  Serial.begin(115200);
  pinMode(trigPin, OUTPUT);
  pinMode(echoPin, INPUT);
  pinMode(camInputPin, INPUT_PULLDOWN);

  irsend.begin();

  WiFi.begin(ssid, password);
  Serial.print("Menghubungkan ESP32 Utama ke Wi-Fi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println("\nTerhubung! IP ESP32 Utama: " + WiFi.localIP().toString());
}

// Baca jarak HC-SR04; kembalikan -1.0 jika timeout/di luar rentang (dicatat sebagai NaN)
float bacaJarak() {
  digitalWrite(trigPin, LOW);
  delayMicroseconds(2);
  digitalWrite(trigPin, HIGH);
  delayMicroseconds(10);
  digitalWrite(trigPin, LOW);

  long durasi = pulseIn(echoPin, HIGH, 30000);
  if (durasi == 0) return -1.0;

  float cm = durasi * 0.034 / 2.0;
  if (cm < 2.0 || cm > 400.0) return -1.0;
  return cm;
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    setBuzzer(false); 
    WiFi.reconnect();
    delay(1000);
    return;
  }

  if (millis() - lastSampleMs >= SAMPLE_INTERVAL_MS) {
    lastSampleMs = millis();

    float jarak = bacaJarak();
    int camState = digitalRead(camInputPin); 

    HTTPClient http;
    http.begin(serverUrl);
    http.addHeader("Content-Type", "application/json");
    http.setTimeout(1500);

    StaticJsonDocument<128> doc;
    if (jarak < 0) {
      doc["distance_cm"] = nullptr; 
    } else {
      doc["distance_cm"] = round(jarak * 10.0) / 10.0;
    }
    doc["cam_pin"] = (camState == HIGH) ? 1 : 0;

    String payload;
    serializeJson(doc, payload);
    int code = http.POST(payload);

    if (code == 200) {
      String resp = http.getString();
      StaticJsonDocument<256> resDoc;
      if (!deserializeJson(resDoc, resp)) {
        bool buzzerOn = resDoc["buzzer"] | false;
        bool irOff = resDoc["ir_off"] | false;

        setBuzzer(buzzerOn);

        if (irOff && (millis() - waktuTerakhirTembakIR >= IR_COOLDOWN_MS)) {
          Serial.println(">>> KEPUTUSAN AI: TEMBAK IR (0x20DF10EF) MATIKAN TV! <<<");
          // Kode 0x20DF10EF adalah kode Power standar TV LG (protokol NEC 32-bit)
          irsend.sendNEC(0x20DF10EF, 32);
          waktuTerakhirTembakIR = millis();
        }
      }
    } else {
      setBuzzer(false); // Matikan buzzer otomatis jika server Flask tidak merespons
      Serial.println("[ERROR] Gagal konek ke Flask. HTTP Code: " + String(code));
    }
    http.end();
  }
}