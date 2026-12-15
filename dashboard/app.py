import os
import csv
import io
import math
import time
import pickle
import threading
import urllib.request
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify, Response, send_file
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from werkzeug.utils import secure_filename
from google.auth.exceptions import GoogleAuthError
from google.auth.transport.requests import Request as GoogleAuthRequest
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseUpload
from oauthlib.oauth2.rfc6749.errors import OAuth2Error
from requests.exceptions import RequestException

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

DRIVE_FOLDER_ID = "1yWlpPZGpLPwXLRdlIq1LFNrJPodeMIB0"
DRIVE_CLIENT_SECRETS = os.path.join(app.root_path, "google_oauth_client.json")
DRIVE_TOKEN_FILE = os.path.join(app.root_path, "google_drive_token.json")
DRIVE_REDIRECT_URI = "http://localhost:5000/oauth2callback"
DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive"]
drive_oauth_flows = {}
drive_oauth_lock = threading.Lock()
drive_credentials_lock = threading.Lock()
oauth_transport_lock = threading.Lock()

CSV_FILE = "dataset_guardian.csv"
MODEL_FILE = "model_ai.pkl"
TRAINING_FEATURES = ["distance_cm", "cam_pin_d19", "face_area_pct", "screen_time_sec"]
YUNET_MODEL = "face_detection_yunet_2023mar.onnx"
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SAMPLE_INTERVAL = 0.5  # 2 Hz (500 ms)

# INISIALISASI ENGINE AI (YUNET -> MEDIAPIPE -> HAAR) 
DETECTOR_ENGINE = "Unknown"
yunet_detector = None
mp_detector = None
haar_cascade = None


def init_face_engine():
    global DETECTOR_ENGINE, yunet_detector, mp_detector, haar_cascade

    # 1. Prioritas Utama: OpenCV YuNet (Akurat, cepat, tahan miring, ada 5 titik wajah)
    if not os.path.exists(YUNET_MODEL):
        try:
            print("[INFO] Mengunduh model AI YuNet (230 KB)...")
            urllib.request.urlretrieve(YUNET_URL, YUNET_MODEL)
        except Exception as e:
            print(f"[WARNING] Gagal unduh YuNet (cek internet): {e}")

    if os.path.exists(YUNET_MODEL) and hasattr(cv2, "FaceDetectorYN"):
        try:
            yunet_detector = cv2.FaceDetectorYN.create(
                YUNET_MODEL, "", (480, 360),
                score_threshold=0.55,
                nms_threshold=0.3,
                top_k=5
            )
            DETECTOR_ENGINE = "YuNet AI (5-Point)"
            print(f"[OK] Mesin Deteksi Aktif: {DETECTOR_ENGINE}")
            return
        except Exception as e:
            print(f"[WARNING] Gagal muat YuNet: {e}")

    # 2. Cadangan: MediaPipe Face Detection
    try:
        import mediapipe as mp
        mp_detector = mp.solutions.face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.45
        )
        DETECTOR_ENGINE = "MediaPipe BlazeFace"
        print(f"[OK] Mesin Deteksi Aktif: {DETECTOR_ENGINE}")
        return
    except Exception:
        pass

    # 3. Cadangan Terakhir: Haar Cascade
    haar_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    DETECTOR_ENGINE = "OpenCV Haar (Fallback)"
    print(f"[WARNING] Mesin Deteksi Aktif: {DETECTOR_ENGINE}")


init_face_engine()

# STATE GLOBAL SISTEM 
state_lock = threading.Lock()
system_state = {
    "mode": "inference",          # "inference" atau "acquisition"
    "cam_ip": "",
    "cam_connected": False,
    "cam_status_msg": "Masukkan IP ESP32-CAM dari Serial Monitor lalu klik Konek.",
    "conf_threshold": 0.55,       # Slider 30%-85% dari dashboard
    "brightness_offset": 8,
    "flip_camera": False,

    "max_distance_cm": 80.0,
    "max_screentime_sec": 30.0,

    "session_id": "sesi_1",
    "target_label": 0,

    "hw_connected": False,
    "last_hw_ts": 0.0,
    "distance_cm": None,
    "cam_pin_d19": 0,
    "face_detected_cv": 0,
    "face_confidence": 0.0,
    "face_area_pct": 0.0,
    "screen_time_sec": 0.0,

    "danger_start_ts": None,
    "baseline_class": 0,
    "final_class": 0,
    "decision_source": "Baseline (Threshold)",
    "buzzer_active": False,
    "ir_off_active": False
}

CSV_HEADERS = [
    "timestamp", "session_id", "distance_cm", "cam_pin_d19",
    "face_confidence", "face_area_pct", "screen_time_sec", "label"
]
imported_dataset_lock = threading.Lock()
imported_dataset = None
imported_dataset_name = None

if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, mode="w", newline="") as f:
        csv.writer(f).writerow(CSV_HEADERS)

ai_model = None
if os.path.exists(MODEL_FILE):
    with open(MODEL_FILE, "rb") as f:
        ai_model = pickle.load(f)


def sanitize_distance(val):
    """Ubah NaN / Inf / string invalid menjadi None agar JSON & AI aman."""
    if val is None:
        return None
    try:
        fval = float(val)
        if math.isnan(fval) or math.isinf(fval):
            return None
        return round(fval, 1)
    except (ValueError, TypeError):
        return None


def enhance_frame(img, brightness_boost=8):
    adjusted = cv2.convertScaleAbs(img, alpha=1.08, beta=brightness_boost)
    lab = cv2.cvtColor(adjusted, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.3, tileGridSize=(8, 8))
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)


def send_io13_signal(cam_ip, state_int):
    if not cam_ip or cam_ip.isdigit():
        return

    def _task():
        try:
            urllib.request.urlopen(f"http://{cam_ip}:82/face?detected={state_int}", timeout=0.6)
        except Exception:
            pass

    threading.Thread(target=_task, daemon=True).start()


# GENERATOR FRAME 
def mjpeg_frame_generator(cam_ip):
    if cam_ip.isdigit():
        cap = cv2.VideoCapture(int(cam_ip))
        if cap.isOpened():
            with state_lock:
                system_state["cam_connected"] = True
                system_state["cam_status_msg"] = f"Terhubung ke Webcam Lokal (Index {cam_ip})"
        try:
            while True:
                with state_lock:
                    if system_state["cam_ip"].strip() != cam_ip:
                        break
                ret, frame = cap.read()
                if ret:
                    yield frame
                else:
                    time.sleep(0.05)
        finally:
            cap.release()
            with state_lock:
                system_state["cam_connected"] = False
        return

    stream_candidates = [f"http://{cam_ip}:81/stream", f"http://{cam_ip}/stream"]
    url_idx = 0

    while True:
        with state_lock:
            if system_state["cam_ip"].strip() != cam_ip:
                break

        url = stream_candidates[url_idx % len(stream_candidates)]
        try:
            stream = urllib.request.urlopen(url, timeout=3.5)
            with state_lock:
                system_state["cam_connected"] = True
                system_state["cam_status_msg"] = f"Terhubung Live Stream: {url}"

            byte_buf = b""
            while True:
                with state_lock:
                    if system_state["cam_ip"].strip() != cam_ip:
                        stream.close()
                        return
                chunk = stream.read(4096)
                if not chunk:
                    break
                byte_buf += chunk
                end_idx = byte_buf.rfind(b"\xff\xd9")
                if end_idx != -1:
                    start_idx = byte_buf.rfind(b"\xff\xd8", 0, end_idx)
                    if start_idx != -1:
                        jpg_bytes = byte_buf[start_idx:end_idx + 2]
                        byte_buf = byte_buf[end_idx + 2:]
                        img = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if img is not None:
                            yield img
                if len(byte_buf) > 200000:
                    byte_buf = b""
        except Exception:
            with state_lock:
                if system_state["cam_ip"].strip() == cam_ip:
                    system_state["cam_connected"] = False
                    system_state["cam_status_msg"] = f"Mencoba menyambung ke {url} (Cek pin 5V & Wi-Fi)..."
            url_idx += 1
            time.sleep(0.5)


# WORKER 1: DETEKSI WAJAH (30-60 FPS) 
latest_frame = None
frame_lock = threading.Lock()

# Frame mentah tanpa kotak deteksi / status bar, khusus untuk Photobooth.
latest_raw = None
latest_raw_ts = 0.0


def camera_worker():
    global latest_frame, latest_raw, latest_raw_ts
    last_sent_io13 = -1
    last_valid_face_ts = 0.0
    consecutive_hits = 0
    prev_ts = time.time()

    while True:
        with state_lock:
            cam_ip = system_state["cam_ip"].strip()

        if not cam_ip:
            blank = np.zeros((360, 480, 3), dtype=np.uint8)
            cv2.putText(blank, "Masukkan IP ESP32-CAM lalu klik Konek", (55, 170),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (200, 200, 200), 1)
            cv2.putText(blank, f"Engine Siap: {DETECTOR_ENGINE}", (110, 205),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (56, 189, 248), 1)
            with frame_lock:
                latest_frame = blank
                latest_raw = None
            time.sleep(0.3)
            continue

        for raw_frame in mjpeg_frame_generator(cam_ip):
            with state_lock:
                conf_thresh = system_state["conf_threshold"]
                b_offset = system_state["brightness_offset"]
                do_flip = system_state["flip_camera"]

            # Simpan frame bersih (resolusi asli kamera) untuk Photobooth
            photo_src = cv2.flip(raw_frame, -1) if do_flip else raw_frame
            with frame_lock:
                latest_raw = photo_src
                latest_raw_ts = time.time()

            frame = cv2.resize(raw_frame, (480, 360))
            if do_flip:
                frame = cv2.flip(frame, -1)

            proc = enhance_frame(frame, b_offset)
            h, w, _ = proc.shape

            valid_face = False
            best_conf = 0.0
            best_area = 0.0

            # EKSEKUSI DETEKTOR 
            if yunet_detector is not None:
                yunet_detector.setInputSize((w, h))
                yunet_detector.setScoreThreshold(conf_thresh)
                _, faces = yunet_detector.detect(proc)

                if faces is not None and len(faces) > 0:
                    face = max(faces, key=lambda f: f[14])
                    fx, fy, fw, fh = int(face[0]), int(face[1]), int(face[2]), int(face[3])
                    score = float(face[14])

                    aspect = fw / max(1.0, float(fh))
                    if 0.55 <= aspect <= 1.45 and fw >= 28 and fh >= 28:
                        valid_face = True
                        best_conf = round(score, 3)
                        best_area = round(((fw * fh) / float(w * h)) * 100.0, 2)

                        x1, y1 = max(0, fx), max(0, fy)
                        x2, y2 = min(w, fx + fw), min(h, fy + fh)
                        cv2.rectangle(proc, (x1, y1), (x2, y2), (16, 185, 129), 2)
                        cv2.putText(proc, f"Wajah {int(score*100)}%", (x1, max(22, y1 - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (16, 185, 129), 2)

                        for idx in range(4, 14, 2):
                            lx, ly = int(face[idx]), int(face[idx + 1])
                            cv2.circle(proc, (lx, ly), 3, (56, 189, 248), -1)

            elif mp_detector is not None:
                res = mp_detector.process(cv2.cvtColor(proc, cv2.COLOR_BGR2RGB))
                if res.detections:
                    det = res.detections[0]
                    score = float(det.score[0])
                    if score >= conf_thresh:
                        bb = det.location_data.relative_bounding_box
                        fw, fh = int(bb.width * w), int(bb.height * h)
                        aspect = fw / max(1.0, float(fh))
                        if 0.55 <= aspect <= 1.45:
                            valid_face = True
                            best_conf = round(score, 3)
                            best_area = round(max(0.0, bb.width * bb.height) * 100.0, 2)
                            x1, y1 = max(0, int(bb.xmin * w)), max(0, int(bb.ymin * h))
                            cv2.rectangle(proc, (x1, y1), (min(w, x1 + fw), min(h, y1 + fh)), (16, 185, 129), 2)
                            cv2.putText(proc, f"Wajah {int(score*100)}%", (x1, max(22, y1 - 8)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (16, 185, 129), 2)

            elif haar_cascade is not None:
                gray = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)
                faces = haar_cascade.detectMultiScale(gray, 1.15, 5, minSize=(45, 45))
                if len(faces) > 0:
                    (fx, fy, fw, fh) = faces[0]
                    valid_face = True
                    best_conf = 0.80
                    best_area = round(((fw * fh) / float(w * h)) * 100.0, 2)
                    cv2.rectangle(proc, (fx, fy), (fx + fw, fy + fh), (16, 185, 129), 2)

            # LOGIKA RESPONSIF
            now = time.time()
            if valid_face:
                consecutive_hits += 1
                if consecutive_hits >= 2:
                    last_valid_face_ts = now
            else:
                consecutive_hits = 0

            confirmed_face = 1 if (now - last_valid_face_ts) <= 0.45 else 0

            if confirmed_face != last_sent_io13:
                send_io13_signal(cam_ip, confirmed_face)
                last_sent_io13 = confirmed_face

            fps = 1.0 / max(0.001, now - prev_ts)
            prev_ts = now

            cv2.rectangle(proc, (0, 0), (480, 28), (15, 23, 42), -1)
            cv2.putText(proc, f"{DETECTOR_ENGINE} | {fps:.1f} FPS | Ambang: {int(conf_thresh*100)}%",
                        (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (148, 163, 184), 1)

            with state_lock:
                system_state["face_detected_cv"] = confirmed_face
                system_state["face_confidence"] = best_conf if valid_face else 0.0
                system_state["face_area_pct"] = best_area if valid_face else 0.0

            with frame_lock:
                latest_frame = proc


# WORKER 2: AKUISISI CSV & INFERENSI AI (500 ms) 
def analytics_worker():
    while True:
        time.sleep(SAMPLE_INTERVAL)
        now = time.time()

        with state_lock:
            system_state["hw_connected"] = (now - system_state["last_hw_ts"]) <= 2.5
            person_present = (
                system_state["cam_pin_d19"]
                if system_state["hw_connected"]
                else system_state["face_detected_cv"]
            )

            if person_present == 1:
                system_state["screen_time_sec"] = round(system_state["screen_time_sec"] + SAMPLE_INTERVAL, 1)

            dist = system_state["distance_cm"]
            conf = system_state["face_confidence"]
            area = system_state["face_area_pct"]
            st = system_state["screen_time_sec"]
            max_dist = system_state["max_distance_cm"]
            max_st = system_state["max_screentime_sec"]

            if system_state["mode"] == "acquisition":
                with open(CSV_FILE, mode="a", newline="") as f:
                    csv.writer(f).writerow([
                        datetime.now().isoformat(timespec="milliseconds"),
                        system_state["session_id"],
                        dist if dist is not None else "NaN",
                        person_present,
                        conf,
                        area,
                        st,
                        system_state["target_label"]
                    ])
                system_state["buzzer_active"] = False
                system_state["ir_off_active"] = False
                system_state["danger_start_ts"] = None
            else:
                clean_dist = float(dist) if dist is not None else 999.0

                if person_present == 1 and clean_dist <= max_dist:
                    b_pred = 1
                elif person_present == 1 and st >= max_st:
                    b_pred = 2
                else:
                    b_pred = 0
                system_state["baseline_class"] = b_pred

                if ai_model is not None:
                    features = np.array([[clean_dist, person_present, area, st]])
                    pred = int(ai_model.predict(features)[0])
                    system_state["final_class"] = pred
                    system_state["decision_source"] = "Model AI (Decision Tree)"
                else:
                    system_state["final_class"] = b_pred
                    system_state["decision_source"] = "Baseline (Threshold)"

                if system_state["final_class"] in [1, 2]:
                    if system_state["danger_start_ts"] is None:
                        system_state["danger_start_ts"] = now
                    durasi_bahaya = now - system_state["danger_start_ts"]
                    system_state["buzzer_active"] = (durasi_bahaya >= 1.5)
                    system_state["ir_off_active"] = (durasi_bahaya >= 3.0)
                else:
                    system_state["danger_start_ts"] = None
                    system_state["buzzer_active"] = False
                    system_state["ir_off_active"] = False


threading.Thread(target=camera_worker, daemon=True).start()
threading.Thread(target=analytics_worker, daemon=True).start()


def generate_mjpeg():
    while True:
        with frame_lock:
            frame = latest_frame.copy() if latest_frame is not None else None
        if frame is not None:
            _, buf = cv2.imencode(".jpg", frame)
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
        time.sleep(0.04)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")


# PHOTOBOOTH
PHOTO_TEMPLATE_FILE = "photobooth_frame.png"   # taruh sejajar dengan app.py
RAW_STALE_SEC = 3.0                            # frame lebih lama dari ini dianggap kamera putus


def get_clean_frame(max_width=None):
    """Frame kamera terbaru TANPA kotak deteksi/status bar. Return (gambar, timestamp) atau (None, 0)."""
    with frame_lock:
        raw = latest_raw
        ts = latest_raw_ts
    if raw is None or (time.time() - ts) > RAW_STALE_SEC:
        return None, 0.0
    with state_lock:
        b_offset = system_state["brightness_offset"]
    img = raw
    if max_width and img.shape[1] > max_width:
        scale = max_width / float(img.shape[1])
        img = cv2.resize(img, (max_width, int(round(img.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    return enhance_frame(img, b_offset), ts


def generate_clean_mjpeg():
    """Pratinjau Photobooth: gambar kamera bersih ~12 FPS (placeholder jika kamera belum aktif)."""
    last_ts = -1.0
    last_placeholder = 0.0
    while True:
        img, ts = get_clean_frame(max_width=640)
        if img is not None:
            if ts == last_ts:
                time.sleep(0.04)
                continue
            last_ts = ts
        else:
            if time.time() - last_placeholder < 0.5:
                time.sleep(0.1)
                continue
            last_placeholder = time.time()
            last_ts = -1.0
            img = np.full((480, 640, 3), (42, 23, 15), dtype=np.uint8)
            cv2.putText(img, "Menunggu kamera...", (190, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
        time.sleep(0.08)


@app.route("/clean_feed")
def clean_feed():
    return Response(generate_clean_mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/snapshot")
def snapshot():
    img, _ = get_clean_frame(max_width=1280)
    if img is None:
        return jsonify({"ok": False, "message": "Kamera belum mengirim gambar. Hubungkan kamera dulu."}), 503
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 93])
    if not ok:
        return jsonify({"ok": False, "message": "Gagal mengenkode foto."}), 500
    resp = Response(buf.tobytes(), mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/photobooth_frame.png")
def photobooth_frame():
    path = os.path.join(app.root_path, PHOTO_TEMPLATE_FILE)
    if not os.path.exists(path):
        return jsonify({"ok": False, "message": f"{PHOTO_TEMPLATE_FILE} tidak ditemukan di folder app.py."}), 404
    return send_file(path, mimetype="image/png", max_age=3600)


def load_drive_credentials():
    if not os.path.exists(DRIVE_TOKEN_FILE):
        return None

    with drive_credentials_lock:
        credentials = Credentials.from_authorized_user_file(DRIVE_TOKEN_FILE, DRIVE_SCOPES)
        if credentials.expired and credentials.refresh_token:
            credentials.refresh(GoogleAuthRequest())
            temporary_path = DRIVE_TOKEN_FILE + ".tmp"
            with open(temporary_path, "w", encoding="utf-8") as token_file:
                token_file.write(credentials.to_json())
            os.replace(temporary_path, DRIVE_TOKEN_FILE)
        return credentials if credentials.valid else None


def is_local_drive_request():
    return request.remote_addr in ("127.0.0.1", "::1")


def fetch_local_oauth_token(flow, authorization_response):
    env_key = "OAUTHLIB_INSECURE_TRANSPORT"
    with oauth_transport_lock:
        previous_value = os.environ.get(env_key)
        os.environ[env_key] = "1"
        try:
            flow.fetch_token(authorization_response=authorization_response)
        finally:
            if previous_value is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = previous_value


@app.route("/api/drive/status")
def drive_status():
    if not os.path.isfile(DRIVE_CLIENT_SECRETS):
        return jsonify({
            "configured": False,
            "connected": False,
            "message": "File google_oauth_client.json belum dipasang di folder dashboard."
        })

    try:
        credentials = load_drive_credentials()
    except (GoogleAuthError, OSError, ValueError, RequestException) as error:
        return jsonify({
            "configured": True,
            "connected": False,
            "message": f"Sesi Google Drive perlu disambungkan ulang: {error}"
        })

    return jsonify({
        "configured": True,
        "connected": credentials is not None,
        "message": "Google Drive tersambung." if credentials else "Google Drive belum tersambung."
    })


@app.route("/api/drive/auth", methods=["POST"])
def drive_auth():
    if not is_local_drive_request():
        return jsonify({"ok": False, "message": "Akses Google Drive hanya tersedia dari komputer dashboard."}), 403
    if not os.path.isfile(DRIVE_CLIENT_SECRETS):
        return jsonify({
            "ok": False,
            "message": "File OAuth belum tersedia. Ikuti petunjuk konfigurasi Google Drive pada README."
        }), 400

    try:
        flow = Flow.from_client_secrets_file(
            DRIVE_CLIENT_SECRETS,
            scopes=DRIVE_SCOPES,
            redirect_uri=DRIVE_REDIRECT_URI
        )
        authorization_url, state = flow.authorization_url(
            access_type="offline",
            include_granted_scopes="true",
            prompt="consent"
        )
    except (GoogleAuthError, OSError, ValueError) as error:
        return jsonify({"ok": False, "message": f"Gagal menyiapkan OAuth Google: {error}"}), 500

    now = time.time()
    with drive_oauth_lock:
        expired_states = [
            flow_state for flow_state, (_, created_at) in drive_oauth_flows.items()
            if now - created_at > 600
        ]
        for flow_state in expired_states:
            del drive_oauth_flows[flow_state]
        drive_oauth_flows[state] = (flow, now)

    return jsonify({"ok": True, "authorization_url": authorization_url})


@app.route("/oauth2callback")
def drive_oauth_callback():
    if not is_local_drive_request():
        return jsonify({"ok": False, "message": "Callback OAuth hanya tersedia dari komputer dashboard."}), 403
    if request.base_url != DRIVE_REDIRECT_URI:
        return jsonify({"ok": False, "message": "Redirect OAuth harus menggunakan localhost:5000."}), 400
    state = request.args.get("state", "")
    with drive_oauth_lock:
        stored_flow = drive_oauth_flows.pop(state, None)

    if not stored_flow:
        return jsonify({
            "ok": False,
            "message": "Sesi OAuth tidak ditemukan atau sudah kedaluwarsa. Mulai sambungkan Google Drive lagi."
        }), 400

    flow, _ = stored_flow
    if request.args.get("error"):
        return jsonify({
            "ok": False,
            "message": "Izin Google Drive tidak diberikan. Tutup jendela ini dan coba sambungkan lagi jika perlu."
        }), 400

    try:
        fetch_local_oauth_token(flow, request.url)
        credentials = flow.credentials
        temporary_path = DRIVE_TOKEN_FILE + ".tmp"
        with open(temporary_path, "w", encoding="utf-8") as token_file:
            token_file.write(credentials.to_json())
        os.replace(temporary_path, DRIVE_TOKEN_FILE)
    except (GoogleAuthError, OAuth2Error, OSError, RequestException, ValueError) as error:
        return jsonify({"ok": False, "message": f"Google OAuth gagal: {error}"}), 400

    return Response(
        "<!doctype html><html lang='id'><meta charset='utf-8'>"
        "<title>Google Drive tersambung</title>"
        "<p>Google Drive berhasil disambungkan. Tab ini boleh ditutup.</p>"
        "<script>window.close();</script></html>",
        mimetype="text/html"
    )


@app.route("/api/drive/upload", methods=["POST"])
def drive_upload():
    if not is_local_drive_request():
        return jsonify({"ok": False, "message": "Upload Google Drive hanya tersedia dari komputer dashboard."}), 403
    photo = request.files.get("file")
    if photo is None or not photo.filename:
        return jsonify({"ok": False, "message": "File PNG photobooth tidak ditemukan."}), 400

    filename = secure_filename(photo.filename)
    if not filename.lower().endswith(".png") or photo.mimetype != "image/png":
        return jsonify({"ok": False, "message": "File yang diunggah harus berupa PNG."}), 400

    photo_bytes = photo.read()
    if not photo_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return jsonify({"ok": False, "message": "Isi file bukan gambar PNG yang valid."}), 400

    try:
        credentials = load_drive_credentials()
    except (GoogleAuthError, OSError, ValueError, RequestException) as error:
        return jsonify({
            "ok": False,
            "message": f"Sesi Google Drive perlu disambungkan ulang: {error}"
        }), 401
    if credentials is None:
        return jsonify({
            "ok": False,
            "message": "Google Drive belum tersambung. Hubungkan akun Google terlebih dahulu."
        }), 401

    media = MediaIoBaseUpload(io.BytesIO(photo_bytes), mimetype="image/png", resumable=False)
    try:
        result = build("drive", "v3", credentials=credentials, cache_discovery=False).files().create(
            body={
                "name": filename,
                "mimeType": "image/png",
                "parents": [DRIVE_FOLDER_ID]
            },
            media_body=media,
            fields="id,name,webViewLink"
        ).execute()
    except HttpError as error:
        return jsonify({
            "ok": False,
            "message": f"Google Drive menolak upload (HTTP {error.resp.status}). Pastikan akun memiliki akses Editor ke folder."
        }), 502
    except (GoogleAuthError, RequestException) as error:
        return jsonify({"ok": False, "message": f"Upload ke Google Drive gagal: {error}"}), 502

    return jsonify({
        "ok": True,
        "name": result["name"],
        "url": result.get("webViewLink")
    })


@app.route("/api/telemetry", methods=["POST"])
def telemetry():
    data = request.get_json(silent=True) or {}
    clean_dist = sanitize_distance(data.get("distance_cm", None))
    with state_lock:
        system_state["last_hw_ts"] = time.time()
        system_state["distance_cm"] = clean_dist
        system_state["cam_pin_d19"] = int(data.get("cam_pin", 0))
        return jsonify({
            "buzzer": system_state["buzzer_active"],
            "ir_off": system_state["ir_off_active"]
        })


@app.route("/api/status", methods=["GET"])
def status():
    with state_lock:
        data = dict(system_state)
        data["distance_cm"] = sanitize_distance(data.get("distance_cm"))
        if data["danger_start_ts"] is not None:
            data["danger_duration"] = round(max(0.0, time.time() - data["danger_start_ts"]), 1)
        else:
            data["danger_duration"] = 0.0

    row_count = 0
    if os.path.exists(CSV_FILE):
        with open(CSV_FILE, "r") as f:
            row_count = max(0, sum(1 for _ in f) - 1)
    data["total_rows"] = row_count
    return jsonify(data)


@app.route("/api/test_cam", methods=["POST"])
def test_cam():
    data = request.get_json(silent=True) or {}
    raw_ip = str(data.get("cam_ip", "")).strip()
    clean_ip = raw_ip.replace("http://", "").replace("https://", "").split(":")[0].rstrip("/")

    with state_lock:
        system_state["cam_ip"] = clean_ip
        system_state["cam_connected"] = False

    if not clean_ip:
        return jsonify({"ok": False, "message": "Alamat IP kamera kosong."})

    if clean_ip.isdigit():
        cap = cv2.VideoCapture(int(clean_ip))
        ok = cap.isOpened()
        cap.release()
        if ok:
            return jsonify({"ok": True, "message": f"Webcam lokal index {clean_ip} siap."})
        return jsonify({"ok": False, "message": f"Webcam lokal index {clean_ip} tidak ditemukan."})

    # Uji jangkauan HTTP ke ESP32-CAM (:81/stream atau /stream)
    for url in [f"http://{clean_ip}:81/stream", f"http://{clean_ip}/stream"]:
        try:
            resp = urllib.request.urlopen(url, timeout=2.5)
            chunk = resp.read(256)
            resp.close()
            if chunk:
                return jsonify({"ok": True, "message": f"Kamera merespon aktif di {url}"})
        except Exception:
            continue

    return jsonify({
        "ok": False,
        "message": f"Tidak ada respon dari {clean_ip} (:81/stream). Pastikan pin 5V ESP32-CAM terpasang & satu Wi-Fi."
    })


@app.route("/api/config", methods=["POST"])
def config():
    data = request.get_json(silent=True) or {}
    with state_lock:
        if "mode" in data:
            system_state["mode"] = data["mode"]
        if "cam_ip" in data:
            clean_ip = str(data["cam_ip"]).strip().replace("http://", "").replace("https://", "").split(":")[0].rstrip("/")
            system_state["cam_ip"] = clean_ip
        if "conf_threshold" in data:
            system_state["conf_threshold"] = float(data["conf_threshold"])
        if "brightness_offset" in data:
            system_state["brightness_offset"] = int(data["brightness_offset"])
        if "flip_camera" in data:
            system_state["flip_camera"] = bool(data["flip_camera"])
        if "max_distance_cm" in data:
            system_state["max_distance_cm"] = float(data["max_distance_cm"])
        if "max_screentime_sec" in data:
            system_state["max_screentime_sec"] = float(data["max_screentime_sec"])
        if "session_id" in data:
            system_state["session_id"] = str(data["session_id"])
        if "target_label" in data:
            system_state["target_label"] = int(data["target_label"])
        if data.get("reset_screentime"):
            system_state["screen_time_sec"] = 0.0
    return jsonify({"ok": True})


@app.route("/api/import_dataset", methods=["POST"])
def import_dataset():
    global imported_dataset, imported_dataset_name

    uploaded_file = request.files.get("file")
    if uploaded_file is None or not uploaded_file.filename:
        return jsonify({"ok": False, "message": "Pilih file CSV untuk diimpor."}), 400
    if not uploaded_file.filename.lower().endswith(".csv"):
        return jsonify({"ok": False, "message": "Format file harus CSV."}), 400

    try:
        df = pd.read_csv(uploaded_file)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, ValueError):
        return jsonify({"ok": False, "message": "File tidak dapat dibaca sebagai CSV yang valid."}), 400

    required_columns = set(TRAINING_FEATURES + ["label"])
    missing_columns = sorted(required_columns.difference(df.columns))
    if missing_columns:
        return jsonify({
            "ok": False,
            "message": f"Kolom wajib tidak ditemukan: {', '.join(missing_columns)}."
        }), 400
    if df.empty:
        return jsonify({"ok": False, "message": "File CSV tidak berisi data."}), 400

    with imported_dataset_lock:
        imported_dataset = df
        imported_dataset_name = secure_filename(uploaded_file.filename)

    return jsonify({
        "ok": True,
        "filename": imported_dataset_name,
        "rows": len(df)
    })


@app.errorhandler(413)
def request_entity_too_large(_error):
    return jsonify({"ok": False, "message": "Ukuran file CSV maksimal 16 MB."}), _error.code or 413


@app.route("/api/train_and_eval", methods=["POST"])
def train_and_eval():
    global ai_model
    data = request.get_json(silent=True) or {}
    source = data.get("source", "session")
    if source == "session":
        if not os.path.exists(CSV_FILE):
            return jsonify({"ok": False, "message": "File CSV sesi belum ada."}), 400
        df_raw = pd.read_csv(CSV_FILE)
        source_name = "Data rekaman sesi"
    elif source == "imported":
        with imported_dataset_lock:
            if imported_dataset is None:
                return jsonify({"ok": False, "message": "Impor file CSV terlebih dahulu."}), 400
            df_raw = imported_dataset.copy()
            source_name = imported_dataset_name or "Data impor"
    else:
        return jsonify({"ok": False, "message": "Sumber data pelatihan tidak valid."}), 400

    total_raw = len(df_raw)
    for column in TRAINING_FEATURES + ["label"]:
        df_raw[column] = pd.to_numeric(df_raw[column], errors="coerce")
    nan_count = int(df_raw["distance_cm"].isna().sum())
    df = df_raw.dropna(subset=TRAINING_FEATURES + ["label"]).copy()

    if len(df) < 20 or df["label"].nunique() < 2:
        return jsonify({
            "ok": False,
            "message": f"Data valid baru {len(df)} baris ({df['label'].nunique()} kelas). Sediakan minimal 20 baris valid dan 2 kelas berbeda."
        }), 400

    X = df[TRAINING_FEATURES].values
    y = df["label"].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if len(df) >= 30 else None
    )

    with state_lock:
        max_d = system_state["max_distance_cm"]
        max_s = system_state["max_screentime_sec"]

    y_pred_base = [
        1 if (r[1] == 1 and r[0] <= max_d) else (2 if (r[1] == 1 and r[3] >= max_s) else 0)
        for r in X_test
    ]
    acc_base = round(accuracy_score(y_test, y_pred_base) * 100, 1)

    clf = DecisionTreeClassifier(max_depth=4, random_state=42)
    clf.fit(X_train, y_train)
    acc_ai = round(accuracy_score(y_test, clf.predict(X_test)) * 100, 1)

    with open(MODEL_FILE, "wb") as f:
        pickle.dump(clf, f)
    ai_model = clf

    return jsonify({
        "ok": True,
        "stats": {
            "total_raw": total_raw,
            "nan_removed": nan_count,
            "valid_rows": len(df),
            "sessions": int(df["session_id"].nunique()) if "session_id" in df else 1,
            "source": source_name,
            "acc_baseline": acc_base,
            "acc_ai": acc_ai
        }
    })


@app.route("/download_csv")
def download_csv():
    return send_file(CSV_FILE, as_attachment=True)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)