"""
RehabVision — Realtime Pose Estimation untuk Rehabilitasi
==========================================================
Sistem deteksi pose realtime menggunakan ViTPose (Vision Transformer) dengan:
- Deteksi 17 keypoint COCO secara realtime dari kamera
- Person detector: YOLOv8n (Ultralytics) — top-down pipeline
- Pose estimator: ViTPose-Base (HuggingFace Transformers)
- Analisis sudut sendi (bahu, siku, lutut, pinggul)
- Sesi latihan dengan hitungan repetisi otomatis
- Feedback visual dan status postur
- UI klinis yang bersih dan informatif

Instalasi dependensi (jalankan sekali):
  # 1. OpenCV (wajib versi GUI, bukan headless)
  pip install opencv-python numpy pillow

  # 2. PyTorch (pilih salah satu sesuai hardware):
  #    CPU only:
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  #    GPU (CUDA 11.8):
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
  #    GPU (CUDA 12.1):
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

  # 3. HuggingFace Transformers >= 4.45 (berisi ViTPose)
  pip install "transformers>=4.45.0" accelerate

  # 4. Ultralytics YOLO (person detector)
  pip install ultralytics

  # Catatan performa:
  #   CPU  → ~3-8 FPS  (real-time kurang optimal)
  #   GPU  → ~15-30 FPS (disarankan)
  #   Model lebih cepat: ganti MODEL_NAME ke "usyd-community/vitpose-small-simple"

Penggunaan:
  python main_vitpose.py
  python main_vitpose.py --camera 0 --width 1280 --height 720
  python main_vitpose.py --device cuda   # paksa GPU
  python main_vitpose.py --device cpu    # paksa CPU

Kontrol keyboard:
  q / ESC  : Keluar
  s        : Screenshot
  r        : Reset sesi
  1-5      : Pilih mode latihan

Model ViTPose yang tersedia (HuggingFace):
  usyd-community/vitpose-base-simple    ← default, akurasi baik
  usyd-community/vitpose-small-simple   ← lebih cepat, akurasi sedikit turun
  usyd-community/vitpose-plus-base-coco ← akurasi terbaik, lebih lambat
"""

import argparse
import math
import time
import sys
import datetime
from pathlib import Path
from collections import deque

import numpy as np

# ── Deteksi & fix konflik opencv sebelum import cv2 ──────────
def _check_and_fix_opencv():
    """
    Deteksi apakah opencv-python-headless ter-install (menyebabkan
    AttributeError / cv2.error saat GUI digunakan).
    Keluar dengan instruksi jelas jika ditemukan masalah.
    """
    try:
        import cv2 as _cv2
        # Coba akses atribut GUI — akan gagal di headless
        _ = _cv2.FONT_HERSHEY_SIMPLEX
        _ = _cv2.WINDOW_NORMAL
    except AttributeError:
        print("\n" + "=" * 62)
        print("  ERROR: opencv-python-headless ter-install!")
        print("  Versi ini tidak punya dukungan GUI/display.")
        print("=" * 62)
        print("  Jalankan perintah berikut untuk memperbaiki:\n")
        print("    pip uninstall opencv-python-headless opencv-python -y")
        print("    pip install opencv-python")
        print("=" * 62 + "\n")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Gagal import cv2: {e}")
        print("  Install dengan: pip install opencv-python\n")
        sys.exit(1)

_check_and_fix_opencv()
import cv2

# ── Cek dependensi ViTPose saat startup ──────────────────────
def _check_vitpose_deps():
    missing = []
    try:
        import torch          # noqa: F401
    except ImportError:
        missing.append("torch")
    try:
        import transformers   # noqa: F401
        try:
            from packaging.version import Version
            if Version(transformers.__version__) < Version("4.45.0"):
                print(f"\n[WARN] transformers versi {transformers.__version__} mungkin "
                      "tidak mendukung VitPoseForPoseEstimation. "
                      "Update: pip install 'transformers>=4.45.0'")
        except ImportError:
            pass
    except ImportError:
        missing.append("transformers>=4.45.0")
    try:
        import ultralytics    # noqa: F401
    except ImportError:
        missing.append("ultralytics")
    try:
        from PIL import Image  # noqa: F401
    except ImportError:
        missing.append("pillow")

    if missing:
        print("\n" + "=" * 62)
        print("  ERROR: Dependensi ViTPose tidak ditemukan!")
        print("=" * 62)
        print("  Install paket berikut:\n")
        for pkg in missing:
            print(f"    pip install {pkg}")
        print("\n  Untuk PyTorch GPU (CUDA 11.8):")
        print("    pip install torch torchvision "
              "--index-url https://download.pytorch.org/whl/cu118")
        print("=" * 62 + "\n")
        sys.exit(1)

_check_vitpose_deps()

# ══════════════════════════════════════════════════════════════
# KONSTANTA & KONFIGURASI
# ══════════════════════════════════════════════════════════════

# COCO 17 keypoints
KP = {
    "nose": 0, "left_eye": 1, "right_eye": 2,
    "left_ear": 3, "right_ear": 4,
    "left_shoulder": 5, "right_shoulder": 6,
    "left_elbow": 7, "right_elbow": 8,
    "left_wrist": 9, "right_wrist": 10,
    "left_hip": 11, "right_hip": 12,
    "left_knee": 13, "right_knee": 14,
    "left_ankle": 15, "right_ankle": 16,
}

SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

# Palet warna klinis (BGR)
C = {
    "bg"        : (30,  22,  18),
    "panel"     : (46,  34,  28),
    "accent"    : (160, 210,  0),
    "accent2"   : (255, 160,  0),
    "warn"      : (0,  190, 255),
    "danger"    : (60,  60, 220),
    "white"     : (245, 245, 245),
    "gray"      : (155, 140, 130),
    "skeleton"  : [(160,210,0),(255,180,0),(80,160,255),(255,80,200),(80,255,120)],
    "joint_ok"  : (150, 230,  0),
    "joint_warn": (0,  200, 255),
    "joint_bad" : (60,  60, 220),
}

# Mode latihan rehabilitasi
REHAB_MODES = {
    1: {
        "name"       : "Fleksi Bahu",
        "desc"       : "Angkat lengan ke depan / atas",
        "angle_key"  : "shoulder",
        "target_min" : 80,
        "target_max" : 180,
        "rep_trigger": 120,
        "icon"       : "[1]",
    },
    2: {
        "name"       : "Fleksi Siku",
        "desc"       : "Tekuk dan luruskan siku",
        "angle_key"  : "elbow",
        "target_min" : 30,
        "target_max" : 170,
        "rep_trigger": 100,
        "icon"       : "[2]",
    },
    3: {
        "name"       : "Fleksi Lutut",
        "desc"       : "Tekuk lutut perlahan (squat)",
        "angle_key"  : "knee",
        "target_min" : 60,
        "target_max" : 170,
        "rep_trigger": 110,
        "icon"       : "[3]",
    },
    4: {
        "name"       : "Fleksi Pinggul",
        "desc"       : "Angkat lutut setinggi pinggang",
        "angle_key"  : "hip",
        "target_min" : 60,
        "target_max" : 160,
        "rep_trigger": 100,
        "icon"       : "[4]",
    },
    5: {
        "name"       : "Rotasi Leher",
        "desc"       : "Gerakkan kepala ke kiri-kanan",
        "angle_key"  : "neck",
        "target_min" : 0,
        "target_max" : 45,
        "rep_trigger": 20,
        "icon"       : "[5]",
    },
}

# ══════════════════════════════════════════════════════════════
# ANALISIS SUDUT SENDI
# ══════════════════════════════════════════════════════════════

def angle_3pts(a, b, c):
    """Hitung sudut di titik b (dalam derajat)."""
    ax, ay = a[0] - b[0], a[1] - b[1]
    cx, cy = c[0] - b[0], c[1] - b[1]
    dot    = ax * cx + ay * cy
    mag_a  = math.hypot(ax, ay)
    mag_c  = math.hypot(cx, cy)
    if mag_a * mag_c == 0:
        return 0.0
    cos_val = max(-1.0, min(1.0, dot / (mag_a * mag_c)))
    return math.degrees(math.acos(cos_val))


def compute_angles(kps, conf_thresh=0.3):
    """
    Hitung sudut sendi utama dari keypoint.
    kps: list of (x, y, conf)
    Return dict nama_sendi -> derajat
    """
    def get(name):
        idx  = KP[name]
        x, y, c = kps[idx]
        return (x, y) if c >= conf_thresh else None

    angles = {}

    # Siku kiri
    ls, le, lw = get("left_shoulder"), get("left_elbow"), get("left_wrist")
    if ls and le and lw:
        angles["left_elbow"] = angle_3pts(ls, le, lw)

    # Siku kanan
    rs, re, rw = get("right_shoulder"), get("right_elbow"), get("right_wrist")
    if rs and re and rw:
        angles["right_elbow"] = angle_3pts(rs, re, rw)

    # Lutut kiri
    lh, lk, la = get("left_hip"), get("left_knee"), get("left_ankle")
    if lh and lk and la:
        angles["left_knee"] = angle_3pts(lh, lk, la)

    # Lutut kanan
    rh, rk, ra = get("right_hip"), get("right_knee"), get("right_ankle")
    if rh and rk and ra:
        angles["right_knee"] = angle_3pts(rh, rk, ra)

    # Pinggul kiri (bahu-pinggul-lutut)
    if ls and lh and lk:
        angles["left_hip"] = angle_3pts(ls, lh, lk)

    # Pinggul kanan
    if rs and rh and rk:
        angles["right_hip"] = angle_3pts(rs, rh, rk)

    # Fleksi bahu kiri (pinggul-bahu-siku)
    if lh and ls and le:
        angles["left_shoulder"] = angle_3pts(lh, ls, le)

    # Fleksi bahu kanan
    if rh and rs and re:
        angles["right_shoulder"] = angle_3pts(rh, rs, re)

    return angles


def get_mode_angle(angles: dict, angle_key: str):
    """
    Rata-rata sudut kiri & kanan untuk key tertentu.
    Misal angle_key='elbow' -> rata-rata left_elbow & right_elbow.
    """
    relevant = []
    for side in ("left_", "right_"):
        k = side + angle_key
        if k in angles:
            relevant.append(angles[k])
    if not relevant:
        # Coba exact match (misal 'neck' tidak punya side)
        if angle_key in angles:
            relevant.append(angles[angle_key])
    return sum(relevant) / len(relevant) if relevant else None


# ══════════════════════════════════════════════════════════════
# SESI REHABILITASI
# ══════════════════════════════════════════════════════════════

class RehabSession:
    def __init__(self):
        self.mode          = 1
        self.reps          = 0
        self.sets          = 0
        self.target_reps   = 10
        self.target_sets   = 3
        self.start_time    = time.time()
        self.rep_state     = "down"
        self.angle_history = deque(maxlen=30)
        self.feedback      = "Siap memulai latihan"
        self.feedback_clr  = C["accent"]
        self.score         = 0
        self.score_history = deque(maxlen=60)
        self.last_rep_t    = 0.0

    def reset(self):
        self.reps          = 0
        self.sets          = 0
        self.start_time    = time.time()
        self.rep_state     = "down"
        self.score         = 0
        self.score_history.clear()
        self.angle_history.clear()
        self.feedback      = "Sesi direset. Siap mulai!"
        self.feedback_clr  = C["accent"]

    def set_mode(self, m: int):
        self.mode      = m
        self.rep_state = "down"
        self.feedback  = f"Mode: {REHAB_MODES[m]['name']}"
        self.feedback_clr = C["accent2"]

    def update(self, angles: dict):
        mode_cfg  = REHAB_MODES[self.mode]
        avg_angle = get_mode_angle(angles, mode_cfg["angle_key"])

        if avg_angle is None:
            self.feedback     = "Posisi tubuh tidak terdeteksi"
            self.feedback_clr = C["warn"]
            return None

        self.angle_history.append(avg_angle)

        tmin    = mode_cfg["target_min"]
        tmax    = mode_cfg["target_max"]
        trigger = mode_cfg["rep_trigger"]

        # Skor kualitas range gerak (0-100)
        if tmax - tmin > 0:
            raw = (avg_angle - tmin) / (tmax - tmin) * 100
            self.score = max(0, min(100, int(raw)))
        self.score_history.append(self.score)

        # Hitung repetisi
        now = time.time()
        if self.rep_state == "down" and avg_angle >= trigger:
            self.rep_state    = "up"
            self.feedback     = "Bagus! Tahan posisi..."
            self.feedback_clr = C["accent"]
        elif self.rep_state == "up" and avg_angle < trigger - 15:
            self.rep_state = "down"
            if now - self.last_rep_t > 0.8:   # debounce 0.8 detik
                self.reps += 1
                self.last_rep_t = now
                if self.reps >= self.target_reps:
                    self.reps          = 0
                    self.sets         += 1
                    self.feedback      = f"Set {self.sets} selesai! Istirahat."
                    self.feedback_clr  = C["accent2"]
                else:
                    self.feedback     = f"Rep {self.reps}/{self.target_reps} OK"
                    self.feedback_clr = C["accent"]

        # Feedback postur berdasarkan range
        if avg_angle < tmin:
            self.feedback     = "Gerakkan lebih lebar"
            self.feedback_clr = C["warn"]
        elif avg_angle > tmax:
            self.feedback     = "Jangan berlebihan"
            self.feedback_clr = C["danger"]

        return avg_angle


# ══════════════════════════════════════════════════════════════
# BACKEND VITPOSE
# ══════════════════════════════════════════════════════════════

class ViTPoseBackend:
    """
    Deteksi pose dua-tahap (top-down pipeline):
      1. YOLOv8n  → bounding box orang
      2. ViTPose  → 17 keypoint COCO per orang

    Output sama persis seperti MediaPipeBackend:
      list of 17 tuples (x_px, y_px, confidence)
    """

    # Model default — bisa diubah via argumen --model
    DEFAULT_MODEL = "usyd-community/vitpose-base-simple"

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None):
        import torch
        from transformers import VitPoseForPoseEstimation, VitPoseImageProcessor
        from ultralytics import YOLO
        from PIL import Image as _PILImage

        # Simpan referensi modul (lazy import sudah selesai di atas)
        self._torch     = torch
        self._PILImage  = _PILImage

        # ── Device ──────────────────────────────────────────
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        print(f"[INFO] ViTPose backend — device : {self.device}")

        # ── Stage 1: Person detector (YOLOv8n) ──────────────
        # File yolov8n.pt (~6 MB) diunduh otomatis ke ~/.cache/ultralytics
        print("[INFO] Memuat YOLOv8n person detector …")
        self.detector = YOLO("yolov8n.pt")
        print("[INFO] Person detector siap.")

        # ── Stage 2: ViTPose ─────────────────────────────────
        # Model (~300 MB) diunduh otomatis ke ~/.cache/huggingface
        print(f"[INFO] Memuat ViTPose  : {model_name}")
        print("[INFO] (Unduhan ~300 MB saat pertama kali, harap tunggu …)")
        self.processor = VitPoseImageProcessor.from_pretrained(model_name)
        self.model     = VitPoseForPoseEstimation.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        print("[INFO] ViTPose siap.")

    # ── Prediksi satu frame ──────────────────────────────────
    def predict(self, frame: np.ndarray) -> list:
        """
        Deteksi pose dari frame BGR.
        Return: list of 17 tuple (x_pixel, y_pixel, confidence)
                confidence ∈ [0, 1], sama seperti MediaPipe visibility.
        """
        kps = [(0, 0, 0.0)] * 17

        # ── Tahap 1: deteksi orang ───────────────────────────
        # classes=[0] → hanya kelas "person" pada YOLO COCO
        det = self.detector(frame, classes=[0], verbose=False)
        if not det or len(det[0].boxes) == 0:
            return kps

        # Pilih orang dengan confidence deteksi tertinggi
        boxes_tensor = det[0].boxes
        best_idx     = int(boxes_tensor.conf.argmax())
        xyxy         = boxes_tensor.xyxy[best_idx].cpu().numpy()  # [x1,y1,x2,y2]
        x1, y1, x2, y2 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])

        # Format yang diharapkan VitPoseImageProcessor: [x_min, y_min, width, height]
        box_xywh = [x1, y1, x2 - x1, y2 - y1]

        # ── Tahap 2: estimasi pose ───────────────────────────
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = self._PILImage.fromarray(rgb)

        # processor menerima:
        #   images : PIL Image (satu gambar)
        #   boxes  : [list-of-boxes-per-image]
        #            → satu gambar, satu orang: [[box_xywh]]
        inputs = self.processor(
            images=pil_img,
            boxes=[[box_xywh]],
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with self._torch.no_grad():
            outputs = self.model(**inputs)

        # Post-process → list[list[dict]]
        #   [image_0][person_0]["keypoints"] : tensor (17, 2)  pixel coords
        #   [image_0][person_0]["scores"]    : tensor (17,)    confidence
        pose_results = self.processor.post_process_pose_estimation(
            outputs,
            boxes=[[box_xywh]],
        )

        if not pose_results or not pose_results[0]:
            return kps

        person    = pose_results[0][0]
        keypoints = person["keypoints"].cpu().numpy()   # (17, 2)
        scores    = person["scores"].cpu().numpy()       # (17,)

        kps = [
            (int(keypoints[i][0]), int(keypoints[i][1]), float(scores[i]))
            for i in range(17)
        ]
        return kps

    def close(self):
        # HuggingFace model tidak butuh close eksplisit
        pass


# ══════════════════════════════════════════════════════════════
# UI RENDERER
# ══════════════════════════════════════════════════════════════

class UIRenderer:
    # Konstanta layout — semua spacing dihitung dari sini
    PAD        = 12   # padding kiri dalam panel
    LINE_CLR   = (65, 55, 48)
    DIVIDER_H  = 1

    def __init__(self, w: int, h: int):
        self.W       = w
        self.H       = h
        # Panel lebar 30% frame, min 280, max 340
        self.panel_w = max(280, min(340, int(w * 0.30)))

    # ── Helpers ────────────────────────────────────────────────
    @staticmethod
    def _alpha_rect(frame, x1, y1, x2, y2, color, alpha=0.80):
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return
        overlay = np.full_like(roi, color)
        cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)
        frame[y1:y2, x1:x2] = roi

    @staticmethod
    def _text(frame, txt, x, y, scale, color, thick=1, shadow=True):
        font = cv2.FONT_HERSHEY_SIMPLEX
        if shadow:
            cv2.putText(frame, txt, (x + 1, y + 1), font,
                        scale, (0, 0, 0), thick + 1, cv2.LINE_AA)
        cv2.putText(frame, txt, (x, y), font, scale, color, thick, cv2.LINE_AA)

    def _divider(self, frame, y, margin=8):
        """Garis pemisah horizontal di dalam panel."""
        px = self.W - self.panel_w
        cv2.line(frame, (px + margin, y), (self.W - margin, y),
                 self.LINE_CLR, self.DIVIDER_H)

    def _label(self, frame, txt, x, y):
        """Label kecil abu-abu (judul seksi)."""
        self._text(frame, txt, x, y, 0.36, C["gray"], 1, shadow=False)

    def _bar(self, frame, x, y, w, h, fill_ratio, color, bg=(65, 55, 48)):
        """Progress bar generik. fill_ratio: 0.0-1.0"""
        fill = int(np.clip(fill_ratio, 0, 1) * w)
        cv2.rectangle(frame, (x, y), (x + w, y + h), bg, -1)
        if fill > 0:
            cv2.rectangle(frame, (x, y), (x + fill, y + h), color, -1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), C["gray"], 1)

    # ── Skeleton & joint ──────────────────────────────────────
    def draw_skeleton(self, frame, keypoints, conf_thresh=0.3):
        for idx, (i, j) in enumerate(SKELETON):
            x1, y1, c1 = keypoints[i]
            x2, y2, c2 = keypoints[j]
            if c1 >= conf_thresh and c2 >= conf_thresh:
                color = C["skeleton"][idx % len(C["skeleton"])]
                cv2.line(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        for x, y, conf in keypoints:
            if conf >= conf_thresh:
                cv2.circle(frame, (x, y), 7, (0, 0, 0), -1)
                col = C["joint_ok"] if conf > 0.6 else C["joint_warn"]
                cv2.circle(frame, (x, y), 5, col, -1)

    # ── Label sudut di joint ──────────────────────────────────
    def draw_angle_labels(self, frame, keypoints, angles, conf_thresh=0.3):
        label_map = {
            "left_elbow"    : "left_elbow",
            "right_elbow"   : "right_elbow",
            "left_knee"     : "left_knee",
            "right_knee"    : "right_knee",
            "left_shoulder" : "left_shoulder",
            "right_shoulder": "right_shoulder",
            "left_hip"      : "left_hip",
            "right_hip"     : "right_hip",
        }
        for aname, kp_name in label_map.items():
            if aname not in angles:
                continue
            idx = KP[kp_name]
            x, y, conf = keypoints[idx]
            if conf < conf_thresh:
                continue
            ang = angles[aname]
            col = C["accent"] if 30 < ang < 170 else C["warn"]
            self._text(frame, f"{ang:.0f}d", x + 8, y - 8, 0.42, col, 1)

    # ── Panel kanan ────────────────────────────────────────────
    def draw_panel(self, frame, session: RehabSession, fps: float, avg_angle):
        PW   = self.panel_w
        W, H = self.W, self.H
        px   = W - PW          # x awal panel
        PAD  = self.PAD
        IW   = PW - PAD * 2    # inner width (lebar konten)

        # Background panel
        self._alpha_rect(frame, px, 0, W, H, C["panel"], alpha=0.88)
        cv2.line(frame, (px, 0), (px, H), C["accent"], 2)

        # ── Kursor vertikal ──────────────────────────────────
        y = PAD + 6

        # ── 1. HEADER ────────────────────────────────────────
        # "REHAB" + "VISION" berdampingan
        cv2.putText(frame, "REHAB",  (px + PAD,     y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.80, C["accent"], 2, cv2.LINE_AA)
        cv2.putText(frame, "VISION", (px + PAD + 102, y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.80, C["white"], 2, cv2.LINE_AA)
        y += 30
        self._divider(frame, y)
        y += 10

        # ── 2. MODE ──────────────────────────────────────────
        mode = REHAB_MODES[session.mode]
        self._text(frame, f"{mode['icon']} {mode['name']}",
                   px + PAD, y + 14, 0.52, C["accent2"], 1)
        y += 20
        self._text(frame, mode["desc"], px + PAD, y + 12, 0.37, C["gray"], 1)
        y += 20
        self._divider(frame, y)
        y += 10

        # ── 3. REPETISI & SET (dua kolom) ────────────────────
        col2 = px + PAD + IW // 2   # x kolom kanan
        self._label(frame, "REPETISI", px + PAD, y + 12)
        self._label(frame, "SET",      col2,      y + 12)
        y += 18
        self._text(frame, f"{session.reps}/{session.target_reps}",
                   px + PAD, y + 26, 0.95, C["white"], 2)
        self._text(frame, f"{session.sets}/{session.target_sets}",
                   col2, y + 26, 0.95, C["accent"], 2)
        y += 38
        self._divider(frame, y)
        y += 10

        # ── 4. SUDUT ─────────────────────────────────────────
        self._label(frame, "SUDUT", px + PAD, y + 12)
        y += 18
        if avg_angle is not None:
            tmin = mode["target_min"]
            tmax = mode["target_max"]

            # Nilai sudut besar di kiri, range di kanan
            self._text(frame, f"{avg_angle:.1f}",
                       px + PAD, y + 22, 0.90, C["accent2"], 2)
            self._text(frame, "derajat",
                       px + PAD + 70, y + 22, 0.38, C["gray"], 1)
            range_txt = f"Range: {tmin}-{tmax}"
            self._text(frame, range_txt,
                       px + PAD, y + 36, 0.34, C["gray"], 1)
            y += 44

            # Progress bar
            ratio   = (avg_angle - tmin) / max(1, tmax - tmin)
            bar_col = C["accent"] if tmin <= avg_angle <= tmax else C["warn"]
            self._bar(frame, px + PAD, y, IW, 10, ratio, bar_col)
            # Label min/max di bawah bar
            y += 12
            self._text(frame, str(tmin), px + PAD,          y + 10, 0.30, C["gray"], 1)
            self._text(frame, str(tmax), px + PAD + IW - 22, y + 10, 0.30, C["gray"], 1)
            y += 18
        else:
            self._text(frame, "--", px + PAD, y + 22, 0.85, C["gray"], 1)
            y += 30

        self._divider(frame, y)
        y += 10

        # ── 5. KUALITAS GERAKAN ───────────────────────────────
        self._label(frame, "KUALITAS GERAKAN", px + PAD, y + 12)
        y += 18
        avg_score = int(np.mean(session.score_history)) if session.score_history else 0
        score_col = (C["accent"] if avg_score > 70 else
                     C["warn"]   if avg_score > 40 else C["danger"])

        # Angka % di kiri, bar di kanan
        pct_txt = f"{avg_score}%"
        self._text(frame, pct_txt, px + PAD, y + 20, 0.80, score_col, 2)
        # Bar di sebelah kanan angka
        bar_x = px + PAD + 52
        bar_w = IW - 52
        bar_y = y + 8
        self._bar(frame, bar_x, bar_y, bar_w, 12,
                  avg_score / 100, score_col)
        y += 30
        self._divider(frame, y)
        y += 10

        # ── 6. FEEDBACK ───────────────────────────────────────
        self._label(frame, "FEEDBACK", px + PAD, y + 12)
        y += 18

        # Word-wrap: maks ~28 karakter per baris, font 0.42
        words, line, lines = session.feedback.split(), "", []
        for w in words:
            trial = (line + " " + w).strip()
            if len(trial) <= 28:
                line = trial
            else:
                if line:
                    lines.append(line)
                line = w
        if line:
            lines.append(line)

        for ln in lines[:4]:
            self._text(frame, ln, px + PAD, y + 14, 0.42, session.feedback_clr, 1)
            y += 18

        # ── 7. FOOTER (pin ke bawah) ──────────────────────────
        # Footer selalu di bawah, tidak terpengaruh konten di atas
        footer_h = 80    # tinggi area footer
        fy = H - footer_h
        self._divider(frame, fy)
        fy += 10

        elapsed = int(time.time() - session.start_time)
        mm, ss  = divmod(elapsed, 60)
        self._text(frame, f"Waktu : {mm:02d}:{ss:02d}",
                   px + PAD, fy + 14, 0.42, C["gray"], 1)
        fy += 20
        self._text(frame, f"FPS   : {fps:.1f}",
                   px + PAD, fy + 14, 0.42, C["gray"], 1)
        fy += 20
        self._text(frame, "q:keluar  s:screenshot  r:reset",
                   px + PAD, fy + 12, 0.28, C["gray"], 1)
        fy += 14
        self._text(frame, "1-5: ganti mode latihan",
                   px + PAD, fy + 12, 0.28, C["gray"], 1)

    # ── Header atas (area kamera) ─────────────────────────────
    def draw_header(self, frame, session: RehabSession):
        area_w = self.W - self.panel_w
        self._alpha_rect(frame, 0, 0, area_w, 42, C["bg"], alpha=0.82)
        ts   = datetime.datetime.now().strftime("%H:%M:%S")
        mode = REHAB_MODES[session.mode]
        self._text(frame, f"RehabVision  |  {mode['name']}  |  {ts}",
                   10, 28, 0.46, C["white"], 1)

    # ── Bar mode di bawah (area kamera) ──────────────────────
    def draw_mode_bar(self, frame, current_mode: int):
        area_w = self.W - self.panel_w
        bar_h  = 28
        by     = self.H - bar_h
        self._alpha_rect(frame, 0, by, area_w, self.H, C["bg"], alpha=0.82)

        x = 8
        for m, cfg in REHAB_MODES.items():
            label = f"[{m}] {cfg['name']}"
            col   = C["accent"] if m == current_mode else C["gray"]
            self._text(frame, label, x, self.H - 8, 0.32, col, 1, shadow=False)
            # Estimasi lebar teks: ~7px per karakter pada scale 0.32
            x += len(label) * 7 + 6
            if x > area_w - 80:
                break


# ══════════════════════════════════════════════════════════════
# APLIKASI UTAMA
# ══════════════════════════════════════════════════════════════

class RehabApp:
    def __init__(self, args):
        self.args = args

        # Backend ViTPose
        print("[INFO] Menggunakan ViTPose backend (HuggingFace Transformers + YOLOv8)")
        self.backend = ViTPoseBackend(
            model_name=args.model,
            device=args.device if hasattr(args, "device") else None,
        )

        # Sumber video
        src = args.video if args.video else args.camera
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            sys.exit(f"[ERROR] Tidak bisa membuka sumber video: {src}")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        self.W = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.H = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[INFO] Resolusi: {self.W}x{self.H}")

        self.ui      = UIRenderer(self.W, self.H)
        self.session = RehabSession()

        # FPS tracking
        self.fps_hist = deque(maxlen=30)
        self.t_prev   = time.perf_counter()

        # Rekam video opsional
        self.writer = None
        if args.record:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(args.record, fourcc, 20, (self.W, self.H))
            print(f"[INFO] Merekam ke: {args.record}")

        Path("screenshots").mkdir(exist_ok=True)
        self._last_frame = None

    # ── FPS ────────────────────────────────────────────────────
    def _calc_fps(self) -> float:
        now = time.perf_counter()
        dt  = now - self.t_prev
        self.t_prev = now
        if dt > 0:
            self.fps_hist.append(1.0 / dt)
        return sum(self.fps_hist) / len(self.fps_hist) if self.fps_hist else 0.0

    # ── Keyboard ───────────────────────────────────────────────
    def _handle_key(self, key) -> bool:
        if key in (ord('q'), 27):   # q atau ESC
            return False
        if key == ord('r'):
            self.session.reset()
        if key == ord('s') and self._last_frame is not None:
            ts  = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            pth = f"screenshots/rehab_{ts}.jpg"
            cv2.imwrite(pth, self._last_frame)
            print(f"[SAVED] Screenshot: {pth}")
        for m in range(1, 6):
            if key == ord(str(m)):
                self.session.set_mode(m)
        return True

    # ── Loop utama ─────────────────────────────────────────────
    def run(self):
        print("\n" + "=" * 58)
        print("  RehabVision  —  Deteksi Pose Realtime untuk Rehabilitasi")
        print("=" * 58)
        print("  q / ESC  : Keluar")
        print("  r        : Reset sesi")
        print("  s        : Screenshot")
        print("  1-5      : Pilih mode latihan")
        print("=" * 58 + "\n")

        win_name = "RehabVision - Rehabilitasi Pose"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("[WARN] Frame tidak terbaca, mencoba ulang...")
                time.sleep(0.05)
                continue

            if self.args.mirror:
                frame = cv2.flip(frame, 1)

            # Deteksi pose
            keypoints = self.backend.predict(frame)

            # Hitung sudut
            angles    = compute_angles(keypoints, conf_thresh=self.args.conf)
            avg_angle = self.session.update(angles)

            # FPS
            fps = self._calc_fps()

            # Gambar UI
            self.ui.draw_skeleton(frame, keypoints, conf_thresh=self.args.conf)
            self.ui.draw_angle_labels(frame, keypoints, angles, conf_thresh=self.args.conf)
            self.ui.draw_header(frame, self.session)
            self.ui.draw_panel(frame, self.session, fps, avg_angle)
            self.ui.draw_mode_bar(frame, self.session.mode)

            # Badge "ViTPose"
            badge = " ViTPose "
            bx, by = 8, self.H - 58
            bw     = len(badge) * 8 + 4
            cv2.rectangle(frame, (bx, by), (bx + bw, by + 16), C["accent2"], -1)
            cv2.putText(frame, badge, (bx + 2, by + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, C["bg"], 1, cv2.LINE_AA)

            self._last_frame = frame.copy()

            if self.writer:
                self.writer.write(frame)

            cv2.imshow(win_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if not self._handle_key(key):
                break

        self._cleanup()

    def _cleanup(self):
        self.cap.release()
        self.backend.close()
        if self.writer:
            self.writer.release()
        cv2.destroyAllWindows()

        elapsed = int(time.time() - self.session.start_time)
        mm, ss  = divmod(elapsed, 60)
        print(f"\n[SELESAI] Durasi sesi : {mm:02d}:{ss:02d}")
        print(f"          Total set   : {self.session.sets}/{self.session.target_sets}")
        print(f"          Total rep   : {self.session.reps}/{self.session.target_reps}")


# ══════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="RehabVision — Realtime Pose Rehabilitasi (ViTPose + YOLOv8)")
    p.add_argument("--camera",  type=int,   default=0,
                   help="Index kamera (default: 0)")
    p.add_argument("--video",   type=str,   default=None,
                   help="Path file video sebagai input (opsional)")
    p.add_argument("--width",   type=int,   default=1280,
                   help="Lebar frame kamera (default: 1280)")
    p.add_argument("--height",  type=int,   default=720,
                   help="Tinggi frame kamera (default: 720)")
    p.add_argument("--conf",    type=float, default=0.35,
                   help="Confidence threshold keypoint (default: 0.35)")
    p.add_argument("--record",  type=str,   default=None,
                   help="Simpan sesi ke file .mp4")
    p.add_argument("--mirror",  action="store_true", default=True,
                   help="Mirror horizontal (default: aktif)")
    p.add_argument("--model",   type=str,
                   default=ViTPoseBackend.DEFAULT_MODEL,
                   help="HuggingFace model ID untuk ViTPose "
                        "(default: usyd-community/vitpose-base-simple)")
    p.add_argument("--device",  type=str,   default=None,
                   help="Device PyTorch: 'cuda', 'cpu', atau None=auto (default: None)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app  = RehabApp(args)
    app.run()