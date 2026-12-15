# Smart TV Guardian

Sistem pemantauan jarak aman dan durasi menonton televisi (*screen time*) secara *real-time* berbasis **Edge Computer Vision**, **sensor ultrasonik**, dan **Machine Learning (Decision Tree)** dengan mekanisme peringatan bertahap (*buzzer* dan pematian TV otomatis melalui sinyal inframerah).

---
## Screenshoot & Prototipe
![Tampilan Dashboard](assets/preview1.jpeg)
![Tampilan Dashboard](assets/preview2.jpeg)

## Fitur Utama

* **Deteksi Kehadiran & Proksi Jarak Visual:** Menggunakan **ESP32-CAM** dan mesin **OpenCV YuNet AI (5-Point)** untuk mendeteksi wajah serta menghitung rasio luas area wajah (`face_area_pct`) secara *real-time*.
* **Pengukuran Jarak Presisi:** Menggunakan sensor ultrasonik **HC-SR04** yang terhubung ke **ESP32 Utama** dengan toleransi pembersihan *missing value* (`NaN`) otomatis.
* **Jembatan Sinyal Perangkat Keras:** Komunikasi fisik langsung antara pin `IO13` (ESP32-CAM) ke pin `D19` (ESP32 Utama) untuk sinkronisasi status keberadaan penonton.
* **Klasifikasi Cerdas & Perbandingan Baseline:** Mendukung **Mode Akuisisi Dataset (CSV)** dan **Mode Inferensi AI** menggunakan model `DecisionTreeClassifier` yang dievaluasi langsung terhadap aturan *threshold* konvensional.
* **Mitigasi Bertahap Berbasis Driver Transistor:**
  * **Tahap 1 (Bahaya $\ge 1,5\text{ detik}$):** Mengaktifkan **Buzzer Pasif** (`D13`) sebagai peringatan audio.
  * **Tahap 2 (Bahaya $\ge 3,0\text{ detik}$):** Menembakkan sinyal **IR Transmitter** (`D14`) untuk mematikan TV secara otomatis.
* **Dashboard Operasional Web:** Dilengkapi *live stream* kamera, grafik garis *real-time* (**Chart.js**), pengatur parameter ambang batas, pelatihan model satu klik dari data rekaman maupun CSV impor, dan log diagnostik.

---

## Struktur Repositori

```text
smart-tv-guardian/
├── .gitignore
├── README.md
├── firmware/
│   ├── esp32_utama/
│   │   └── esp32_utama.ino       # Firmware sensor HC-SR04, driver Buzzer & IR, HTTP telemetry
│   └── esp32_cam/
│       └── esp32_cam.ino         # Firmware MJPEG stream (:81) & kontrol sinyal IO13 (:82)
└── dashboard/
    ├── app.py                    # Backend Flask, YuNet CV worker, CSV logger & Decision Tree
    ├── requirements.txt          # Daftar pustaka Python
    ├── dataset_guardian.csv      # Dataset hasil akuisisi (opsional)
    └── templates/
        └── index.html            # Antarmuka dashboard & grafik real-time Chart.js
```

---

## Arsitektur Perangkat Keras & Pinout

Seluruh sistem beroperasi pada tegangan rendah **5V DC (Adaptor 5V 3A)** dengan jalur *common ground* (`GND`) terpadu di atas PCB bolong.

### 1. Distribusi Daya Utama
| Sumber Daya | Tujuan Koneksi | Keterangan |
| :--- | :--- | :--- |
| **Rel `+5V` Adaptor** | `VIN` (ESP32 Utama), Pin `5V` (ESP32-CAM), `VCC` (HC-SR04), Kaki `+` Buzzer, Resistor `100 Ω` KY-005 | **Wajib** masuk ke pin `5V` pada ESP32-CAM (jangan ke `VCC` atau `3V3`).  |
| **Rel `GND` Adaptor** | Seluruh pin `GND` modul & kaki `Emitter (E)` transistor BC547 | Jalur referensi negatif bersama. |

### 2. Pemetaan Pin ESP32 Utama & Driver Transistor (`BC547`)
* **Jembatan Kamera:** Pin `D19` (ESP32 Utama) $\leftarrow$ Pin `IO13` (ESP32-CAM).
* **Sensor Ultrasonik HC-SR04:** `Trig` $\rightarrow$ `D2`, `Echo` $\rightarrow$ `D4` (melalui pembagi tegangan).
* **Driver Buzzer Aktif (Pin `D26`):**
  * Kaki `+` Buzzer $\rightarrow$ Rel `+5V`
  * Kaki `-` Buzzer $\rightarrow$ Kaki `Collector (C)` **BC547 #1**
  * Kaki `Base (B)` **BC547 #1** $\rightarrow$ Resistor `1 kΩ` $\rightarrow$ Pin `D26`
  * Kaki `Emitter (E)` **BC547 #1** $\rightarrow$ Rel `GND`
* **Driver IR Transmitter KY-005 (Pin `D14`):**
  * Pin `S` (KY-005) $\rightarrow$ Titik cabang antara output Resistor `100 Ω` (dari `+5V`) dan `Collector (C)` **BC547 #2**
  * Pin `-` (KY-005) $\rightarrow$ Rel `GND` *(pin tengah dibiarkan kosong)*
  * Kaki `Base (B)` **BC547 #2** $\rightarrow$ Resistor `1 kΩ` $\rightarrow$ Pin `D14`
  * Kaki `Emitter (E)` **BC547 #2** $\rightarrow$ Rel `GND`
  * *(Catatan kode: Gunakan `IRsend irsend(irPin, true);` karena rangkaian NPN membalik logika sinyal).*

---

## Panduan Instalasi & Menjalankan Sistem (Setup Laptop Baru)

### 1. Clone Repositori & Instalasi Backend Python
```bash
git clone https://github.com/azmilramadhan/SmartTVGuardian.git
cd SmartTVGuardian/dashboard

# Buat dan aktifkan virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

# Instal dependensi
pip install -r requirements.txt
```

### 2. Konfigurasi & Upload Firmware ESP32
1. Buka `firmware/esp32dev/esp32dev.ino` dan `firmware/CameraWebServer/CameraWebServer.ino` menggunakan **Arduino IDE**.
2. Sesuaikan nama Wi-Fi (`ssid`), kata sandi (`password`), serta alamat **IPv4 laptop** (`ipconfig` pada Windows) di dalam `esp32_utama.ino`.
3. Unggah kode ke masing-masing papan *(khusus ESP32-CAM, hubungkan pin `IO0` ke `GND` hanya saat proses upload, lalu lepaskan sebelum menjalankan alat)*.
4. Catat alamat IP lokal ESP32-CAM yang muncul pada **Serial Monitor** (`115200` baud).

### 3. Pengaturan Jaringan & Firewall Windows
* Pastikan laptop, ESP32 Utama, dan ESP32-CAM terhubung ke jaringan Wi-Fi **2.4 GHz** yang sama (nonaktifkan *AP Isolation* jika memakai router).
* Atur profil jaringan Wi-Fi Windows ke **Private** dan izinkan koneksi masuk pada **Port TCP `5000`** di *Windows Defender Firewall*.

### 4. Jalankan Dashboard Operasional
```bash
python app.py
```
Buka browser dan akses **`http://localhost:5000`**, masukkan alamat IP ESP32-CAM pada panel kamera, lalu klik **Konek**.

Untuk memakai **Photobooth dengan kamera laptop**, buka dashboard melalui `http://localhost:5000` (atau HTTPS), lalu klik **Aktifkan Kamera Laptop** dan izinkan akses kamera pada dialog browser. Tombol **Mirror sumbu Y** membalik pratinjau sekaligus foto hasil. Jika izin pernah ditolak, ubah izin kamera situs di pengaturan browser dan coba lagi. Kamera laptop ini dipakai langsung oleh browser untuk pratinjau dan foto; stream kamera ESP32 pada panel pemantauan tetap terpisah.

### Simpan otomatis ke Google Drive
1. Di Google Cloud Console, pilih/buat project dan aktifkan **Google Drive API**.
2. Konfigurasikan OAuth consent screen. Jika aplikasi berstatus *Testing*, tambahkan akun Google yang akan dipakai sebagai test user.
3. Buat OAuth Client ID bertipe **Web application** dan tambahkan redirect URI `http://localhost:5000/oauth2callback`.
4. Unduh file client JSON dan simpan sebagai `dashboard/google_oauth_client.json`. File token hasil login disimpan lokal sebagai `dashboard/google_drive_token.json`; keduanya sudah diabaikan Git.
5. Pastikan akun Google yang akan login memiliki akses **Editor** ke [folder photobooth ini](https://drive.google.com/drive/folders/1yWlpPZGpLPwXLRdlIq1LFNrJPodeMIB0). Jalankan ulang dashboard, klik **Hubungkan Google Drive**, lalu setujui izin Google. Setelah terhubung, opsi **Simpan otomatis ke Drive** mengunggah setiap strip yang selesai ke folder tersebut; tombol unduh PNG tetap tersedia.

Login menggunakan izin Google Drive untuk menyimpan berkas ke folder yang sudah ada. Gunakan hanya file OAuth client milik project Google Cloud Anda dan jangan membagikan file credential/token.

Untuk melatih model dari dataset eksternal, pilih file CSV pada panel **Akuisisi Dataset & Model AI**, klik **Impor CSV**, lalu pilih **Data impor** sebagai sumber pelatihan. CSV harus memiliki kolom `distance_cm`, `cam_pin_d19`, `face_area_pct`, `screen_time_sec`, dan `label`; `session_id` bersifat opsional. File impor dibatasi 16 MB dan tersedia selama dashboard berjalan. Data rekaman di `dataset_guardian.csv` tidak ditimpa oleh proses impor.

---

## Definisi Kelas Klasifikasi

| Kelas | Label | Kriteria Kondisi | Aksi Sistem |
| :---: | :--- | :--- | :--- |
| **`0`** | **Aman** | Tidak ada penonton (`CV = 0`) atau jarak aman ($> 80\text{ cm}$) dengan *screen time* di bawah batas | Standby (`Buzzer OFF`, `IR Standby`) |
| **`1`** | **Bahaya Jarak Dekat** | Penonton terdeteksi dengan jarak $\le 80\text{ cm}$ | Buzzer aktif ($\ge 1,5\text{s}$), Tembak IR TV ($\ge 3,0\text{s}$) |
| **`2`** | **Screen Time Habis** | Penonton terdeteksi melewati batas akumulasi waktu menonton | Buzzer aktif ($\ge 1,5\text{s}$), Tembak IR TV ($\ge 3,0\text{s}$) |