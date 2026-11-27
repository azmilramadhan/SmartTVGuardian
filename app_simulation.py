"""
Smart TV Guardian - Simulasi Software (tanpa hardware)

Mendeteksi wajah dari webcam laptop menggunakan MediaPipe Face Detection,
memperkirakan jarak dari lebar bounding box wajah, menghitung screen time
(total waktu saat wajah terdeteksi), lalu MENSIMULASIKAN pengiriman perintah
Serial ke mikrokontroler lewat print().

Kode status:
    '1' -> Bahaya: wajah terlalu dekat ATAU batas screen time terlampaui
    '0' -> Aman

Tekan 'q' pada jendela preview untuk keluar.
"""

import time

import cv2
import mediapipe as mp

# ======================== KONFIGURASI ========================
CAMERA_INDEX = 0            # 0 = webcam bawaan laptop
CONFIDENCE_THRESHOLD = 0.6  # Ambang confidence wajah (60%)
MODEL_SELECTION = 0         # 0 = jarak dekat (<2 m), 1 = jarak jauh (<5 m)
WINDOW_NAME = "Smart TV Guardian - Simulasi"

# Ambang "terlalu dekat": lebar bounding box wajah dibagi lebar frame (0-1).
# KALIBRASI MANUAL: berdiri di jarak batas yang diinginkan, lihat nilai rasio
# di layar, lalu isi nilainya di sini.
TOO_CLOSE_RATIO = 0.25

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


# ================= SIMULASI KOMUNIKASI SERIAL =================
def kirim_serial(status: str) -> None:
    """Mock pengiriman Serial. Nanti diganti dengan pyserial."""
    if status == "BATAS_WAKTU":
        print("[SIMULASI SERIAL] -> Mengirim kode '1' (Batas Screen Time Terlampaui)")
    elif status == "TERLALU_DEKAT":
        print("[SIMULASI SERIAL] -> Mengirim kode '1' (Wajah Terlalu Dekat)")
    else:
        print("[SIMULASI SERIAL] -> Mengirim kode '0' (Aman)")


def main() -> None:
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("[ERROR] Kamera tidak dapat dibuka. Periksa CAMERA_INDEX atau izin kamera.")
        return

    face_detection = mp.solutions.face_detection.FaceDetection(
        model_selection=MODEL_SELECTION,
        min_detection_confidence=CONFIDENCE_THRESHOLD,
    )

    status_sebelumnya = None  # None agar status awal tercetak satu kali
    prev_time = time.perf_counter()
    fps = 0.0
    screen_time = 0.0         # Total detik wajah terdeteksi (tidak pernah reset selama program jalan)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[ERROR] Gagal membaca frame dari kamera.")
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
            terlalu_dekat = False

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

                    # Estimasi jarak: lebar wajah relatif terhadap lebar frame
                    rasio = box.width
                    wajah_dekat = rasio >= TOO_CLOSE_RATIO
                    if wajah_dekat:
                        terlalu_dekat = True

                    warna_box = COLOR_RED if wajah_dekat else COLOR_GREEN
                    cv2.rectangle(frame, (x, y), (x + bw, y + bh), warna_box, 2)
                    cv2.putText(frame, f"{skor * 100:.0f}% | rasio {rasio:.2f}",
                                (x, max(20, y - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, warna_box, 2)

            # Screen time bertambah hanya saat ada wajah terdeteksi
            if wajah_ada:
                screen_time += dt
            batas_terlampaui = screen_time >= SCREEN_TIME_LIMIT_DETIK

            # Tentukan status (batas waktu diprioritaskan)
            if batas_terlampaui:
                status = "BATAS_WAKTU"
            elif terlalu_dekat:
                status = "TERLALU_DEKAT"
            else:
                status = "AMAN"

            # Kirim (print) hanya saat status berubah
            if status != status_sebelumnya:
                kirim_serial(status)
                status_sebelumnya = status

            # Overlay status
            if status == "BATAS_WAKTU":
                teks, warna = "WARNING: TIME LIMIT", COLOR_RED
            elif status == "TERLALU_DEKAT":
                teks, warna = "WARNING: TOO CLOSE", COLOR_RED
            else:
                teks, warna = "SAFE", COLOR_GREEN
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
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
