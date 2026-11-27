"""
Smart TV Guardian - Terhubung ke Hardware

Mendeteksi wajah dari video (stream ESP32-CAM atau webcam) menggunakan
MediaPipe Face Detection, menghitung screen time (total waktu saat wajah
terdeteksi), lalu mengirim kode status ke Arduino lewat Serial (USB).

Kode yang dikirim ke Arduino:
    '0' -> Tidak ada wajah (aman)
    '1' -> Wajah terdeteksi (ada yang menonton)
    '2' -> Batas screen time terlampaui (matikan TV)

Tekan 'q' pada jendela preview untuk keluar.
"""

import time

import cv2
import mediapipe as mp
import serial

# ======================== KONFIGURASI ========================
# Sumber video:
#   - ESP32-CAM : "http://<IP_ESP32>:81/stream"  (contoh firmware CameraWebServer)
#   - Webcam    : 0
VIDEO_SOURCE = "http://192.168.1.50:81/stream"

# Port Serial Arduino:
#   - Windows : "COM3" (cek di Device Manager / Arduino IDE)
#   - Linux   : "/dev/ttyUSB0" atau "/dev/ttyACM0"
#   - macOS   : "/dev/cu.usbmodemXXXX"
SERIAL_PORT = "COM3"
BAUD_RATE = 115200          # Harus sama dengan Serial.begin(...) di sketch Arduino

CONFIDENCE_THRESHOLD = 0.6  # Ambang confidence wajah (60%)
MODEL_SELECTION = 0         # 0 = jarak dekat (<2 m), 1 = jarak jauh (<5 m)
WINDOW_NAME = "Smart TV Guardian"

# Batas screen time dalam detik (1800 = 30 menit).
# Untuk uji coba, ubah ke nilai kecil, misalnya 30.
SCREEN_TIME_LIMIT_DETIK = 1800

COLOR_RED = (0, 0, 255)     # Format BGR (OpenCV)
COLOR_GREEN = (0, 255, 0)
COLOR_WHITE = (255, 255, 255)


def format_waktu(detik: float) -> str:
    """Ubah detik menjadi teks MM:SS."""
    detik = int(detik)
    return f"{detik // 60:02d}:{detik % 60:02d}"


# ===================== KOMUNIKASI SERIAL =====================
def kirim_serial(arduino: serial.Serial, status: str) -> None:
    """Kirim kode status ke Arduino (1 karakter) dan cetak log."""
    if status == "BATAS_WAKTU":
        kode, keterangan = "2", "Batas Screen Time Terlampaui"
    elif status == "WAJAH":
        kode, keterangan = "1", "Wajah Terdeteksi"
    else:
        kode, keterangan = "0", "Aman"

    arduino.write(kode.encode())
    print(f"[SERIAL] -> Mengirim kode '{kode}' ({keterangan})")


def main() -> None:
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print("[ERROR] Sumber video tidak dapat dibuka. Periksa VIDEO_SOURCE (IP ESP32-CAM / webcam).")
        return

    try:
        arduino = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    except serial.SerialException as e:
        print(f"[ERROR] Gagal membuka port serial {SERIAL_PORT}: {e}")
        cap.release()
        return
    time.sleep(2)  # Arduino reset otomatis saat port dibuka; tunggu sampai siap

    face_detection = mp.solutions.face_detection.FaceDetection(
        model_selection=MODEL_SELECTION,
        min_detection_confidence=CONFIDENCE_THRESHOLD,
    )

    status_sebelumnya = None  # None agar status awal terkirim satu kali
    prev_time = time.perf_counter()
    fps = 0.0
    screen_time = 0.0         # Total detik wajah terdeteksi (tidak pernah reset selama program jalan)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[ERROR] Gagal membaca frame dari sumber video.")
                break

            # Selisih waktu antar frame (dipakai untuk FPS dan screen time)
            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = 1.0 / dt

            # MediaPipe memerlukan RGB; menonaktifkan writeable mempercepat pemrosesan
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            hasil = face_detection.process(rgb)

            h, w, _ = frame.shape
            wajah_ada = False

            if hasil.detections:
                for det in hasil.detections:
                    skor = det.score[0]
                    if skor <= CONFIDENCE_THRESHOLD:
                        continue

                    wajah_ada = True

                    # Koordinat bounding box relatif (0-1) -> piksel
                    box = det.location_data.relative_bounding_box
                    x = max(0, int(box.xmin * w))
                    y = max(0, int(box.ymin * h))
                    bw = int(box.width * w)
                    bh = int(box.height * h)

                    cv2.rectangle(frame, (x, y), (x + bw, y + bh), COLOR_RED, 2)
                    cv2.putText(frame, f"{skor * 100:.0f}%", (x, max(20, y - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_RED, 2)

            # Screen time bertambah hanya saat ada wajah terdeteksi
            if wajah_ada:
                screen_time += dt
            batas_terlampaui = screen_time >= SCREEN_TIME_LIMIT_DETIK

            # Tentukan status (batas waktu diprioritaskan)
            if batas_terlampaui:
                status = "BATAS_WAKTU"
            elif wajah_ada:
                status = "WAJAH"
            else:
                status = "AMAN"

            # Kirim ke Arduino hanya saat status berubah
            if status != status_sebelumnya:
                kirim_serial(arduino, status)
                status_sebelumnya = status

            # Overlay status
            if status == "BATAS_WAKTU":
                teks, warna = "WARNING: TIME LIMIT", COLOR_RED
            elif status == "WAJAH":
                teks, warna = "WARNING: FACE DETECTED", COLOR_RED
            else:
                teks, warna = "SAFE: NO FACE", COLOR_GREEN
            cv2.putText(frame, teks, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, warna, 2)
            cv2.putText(frame,
                        f"Screen time: {format_waktu(screen_time)} / "
                        f"{format_waktu(SCREEN_TIME_LIMIT_DETIK)}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        COLOR_RED if batas_terlampaui else COLOR_WHITE, 2)
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_WHITE, 2)

            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        # Pastikan sumber daya selalu dilepas
        face_detection.close()
        cap.release()
        arduino.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
