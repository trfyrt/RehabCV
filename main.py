"""
RehabVision — Realtime Pose Estimation untuk Rehabilitasi
==========================================================
Sistem deteksi pose realtime menggunakan ViT model dengan:
- Deteksi 17 keypoint COCO secara realtime dari kamera
- Analisis sudut sendi (bahu, siku, lutut, pinggul, pergelangan)
- Sesi latihan dengan hitungan repetisi otomatis
- Feedback visual dan status postur
- Mode fallback MediaPipe jika model .pth belum tersedia
- UI klinis yang bersih dan informatif

Penggunaan:
  python main.py                              # mode MediaPipe (tanpa model)
  python main.py --checkpoint model.pth      # mode ViT

Kontrol keyboard:
  q / ESC  : Keluar
  s        : Screenshot
  r        : Reset sesi
  1-5      : Pilih mode latihan
"""

import argparse
import math
import time
import os
import sys
import datetime
from pathlib import Path
from collections import deque

import cv2
import numpy as np

# ── Coba import ViT model (opsional) ──────────────────────────
VIT_AVAILABLE = False
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import transforms
    from einops import rearrange, repeat
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# ── Coba import MediaPipe (fallback) ──────────────────────────
MP_AVAILABLE = False
try:
    import mediapipe as mp
    MP_AVAILABLE = True
except ImportError:
    pass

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
    (0,1),(0,2),(1,3),(2,4),
    (5,6),(5,7),(7,9),(6,8),(8,10),
    (5,11),(6,12),(11,12),
    (11,13),(13,15),(12,14),(14,16),
]

# Palet warna klinis
C = {
    "bg"        : (18,  22,  30),
    "panel"     : (28,  34,  46),
    "accent"    : (0,  210, 160),
    "accent2"   : (0,  160, 255),
    "warn"      : (0,  190, 255),
    "danger"    : (60,  60, 220),
    "white"     : (245,245,245),
    "gray"      : (130,140,155),
    "skeleton"  : [(0,210,160),(0,180,255),(255,160,80),(200,80,255),(255,80,120)],
    "joint_ok"  : (0, 230, 150),
    "joint_warn": (0, 200, 255),
    "joint_bad" : (60,  60, 220),
}

# Mode latihan rehabilitasi
REHAB_MODES = {
    1: {
        "name"       : "Fleksi Bahu",
        "desc"       : "Angkat lengan ke depan / atas",
        "joints"     : ["left_shoulder", "right_shoulder"],
        "angle_key"  : "shoulder_flex",
        "target_min" : 80,
        "target_max" : 180,
        "rep_trigger": 120,   # sudut untuk hitung rep
        "icon"       : "💪",
    },
    2: {
        "name"       : "Fleksi Siku",
        "desc"       : "Tekuk dan luruskan siku",
        "joints"     : ["left_elbow", "right_elbow"],
        "angle_key"  : "elbow",
        "target_min" : 30,
        "target_max" : 170,
        "rep_trigger": 100,
        "icon"       : "🦾",
    },
    3: {
        "name"       : "Squat / Fleksi Lutut",
        "desc"       : "Tekuk lutut perlahan",
        "joints"     : ["left_knee", "right_knee"],
        "angle_key"  : "knee",
        "target_min" : 60,
        "target_max" : 170,
        "rep_trigger": 110,
        "icon"       : "🦵",
    },
    4: {
        "name"       : "Fleksi Pinggul",
        "desc"       : "Angkat lutut setinggi pinggang",
        "joints"     : ["left_hip", "right_hip"],
        "angle_key"  : "hip",
        "target_min" : 60,
        "target_max" : 160,
        "rep_trigger": 100,
        "icon"       : "🏃",
    },
    5: {
        "name"       : "Rotasi Leher",
        "desc"       : "Gerakkan kepala ke kiri-kanan",
        "joints"     : ["nose"],
        "angle_key"  : "neck",
        "target_min" : 0,
        "target_max" : 45,
        "rep_trigger": 20,
        "icon"       : "🔄",
    },
}

# ══════════════════════════════════════════════════════════════
# ANALISIS SUDUT SENDI
# ══════════════════════════════════════════════════════════════

def angle_3pts(a, b, c):
    """Hitung sudut di titik b (dalam derajat)."""
    ax, ay = a[0]-b[0], a[1]-b[1]
    cx, cy = c[0]-b[0], c[1]-b[1]
    dot = ax*cx + ay*cy
    mag_a = math.hypot(ax, ay)
    mag_c = math.hypot(cx, cy)
    if mag_a * mag_c == 0:
        return 0.0
    cos_val = max(-1.0, min(1.0, dot / (mag_a * mag_c)))
    return math.degrees(math.acos(cos_val))


def compute_angles(kps, conf_thresh=0.3):
    """
    Hitung sudut sendi utama dari keypoint.
    kps: list of (x, y, conf)
    """
    def get(name):
        idx = KP[name]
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


# ══════════════════════════════════════════════════════════════
# SESI REHABILITASI (logika latihan)
# ══════════════════════════════════════════════════════════════

class RehabSession:
    def __init__(self):
        self.mode         = 1
        self.reps         = 0
        self.sets         = 0
        self.target_reps  = 10
        self.target_sets  = 3
        self.start_time   = time.time()
        self.rep_state    = "down"   # "down" atau "up"
        self.angle_history= deque(maxlen=30)
        self.feedback     = "Siap memulai latihan"
        self.feedback_clr = C["accent"]
        self.score        = 0        # 0-100 kualitas gerakan
        self.score_history= deque(maxlen=60)
        self.last_rep_t   = 0.0

    def reset(self):
        self.reps         = 0
        self.sets         = 0
        self.start_time   = time.time()
        self.rep_state    = "down"
        self.score        = 0
        self.score_history.clear()
        self.feedback     = "Sesi direset. Siap mulai!"
        self.feedback_clr = C["accent"]

    def set_mode(self, m: int):
        self.mode = m
        self.rep_state = "down"
        self.feedback  = f"Mode: {REHAB_MODES[m]['name']}"
        self.feedback_clr = C["accent2"]

    def update(self, angles: dict):
        mode_cfg = REHAB_MODES[self.mode]
        angle_key = mode_cfg["angle_key"]

        # Kumpulkan sudut relevan (rata-rata kiri & kanan)
        relevant = []
        for side in ("left_", "right_", ""):
            full_key = side + angle_key if side else angle_key
            if full_key in angles:
                relevant.append(angles[full_key])
        # Juga cek tanpa prefix
        for k, v in angles.items():
            if angle_key in k and v not in relevant:
                relevant.append(v)

        if not relevant:
            self.feedback     = "Posisi tubuh tidak terdeteksi penuh"
            self.feedback_clr = C["warn"]
            return None

        avg_angle = sum(relevant) / len(relevant)
        self.angle_history.append(avg_angle)

        tmin = mode_cfg["target_min"]
        tmax = mode_cfg["target_max"]
        trigger = mode_cfg["rep_trigger"]

        # Hitung skor kualitas (seberapa dalam range gerak)
        if tmax - tmin > 0:
            raw_score = (avg_angle - tmin) / (tmax - tmin) * 100
            self.score = max(0, min(100, int(raw_score)))
        self.score_history.append(self.score)

        # Hitung repetisi
        now = time.time()
        if self.rep_state == "down" and avg_angle >= trigger:
            self.rep_state = "up"
            self.feedback     = "Bagus! Tahan posisi..."
            self.feedback_clr = C["accent"]
        elif self.rep_state == "up" and avg_angle < trigger - 15:
            self.rep_state = "down"
            if now - self.last_rep_t > 0.8:   # debounce
                self.reps += 1
                self.last_rep_t = now
                if self.reps >= self.target_reps:
                    self.reps  = 0
                    self.sets += 1
                    self.feedback     = f"Set {self.sets} selesai! Istirahat 30 detik."
                    self.feedback_clr = C["accent2"]
                else:
                    self.feedback     = f"Rep {self.reps}/{self.target_reps} ✓"
                    self.feedback_clr = C["accent"]

        # Feedback postur
        if avg_angle < tmin:
            self.feedback     = "⚠ Gerakkan lebih lebar"
            self.feedback_clr = C["warn"]
        elif avg_angle > tmax:
            self.feedback     = "⚠ Jangan terlalu berlebihan"
            self.feedback_clr = C["danger"]

        return avg_angle


# ══════════════════════════════════════════════════════════════
# UI RENDERER
# ══════════════════════════════════════════════════════════════

class UIRenderer:
    """Menggambar semua elemen UI klinis di atas frame kamera."""

    FONT      = cv2.FONT_HERSHEY_SIMPLEX
    FONT_MONO = cv2.FONT_HERSHEY_PLAIN

    def __init__(self, w: int, h: int):
        self.W = w
        self.H = h
        self.panel_w = 300

    # ── Primitive helpers ──────────────────────────────────────
    @staticmethod
    def _alpha_rect(frame, x1, y1, x2, y2, color, alpha=0.75):
        sub  = frame[y1:y2, x1:x2]
        rect = np.full_like(sub, color)
        cv2.addWeighted(rect, alpha, sub, 1-alpha, 0, sub)
        frame[y1:y2, x1:x2] = sub

    @staticmethod
    def text(frame, txt, x, y, scale, color, thick=1, shadow=True):
        if shadow:
            cv2.putText(frame, txt, (x+1, y+1), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, (0,0,0), thick+1, cv2.LINE_AA)
        cv2.putText(frame, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thick, cv2.LINE_AA)

    # ── Skeleton ───────────────────────────────────────────────
    def draw_skeleton(self, frame, keypoints, conf_thresh=0.3):
        for idx, (i, j) in enumerate(SKELETON):
            x1, y1, c1 = keypoints[i]
            x2, y2, c2 = keypoints[j]
            if c1 >= conf_thresh and c2 >= conf_thresh:
                color = C["skeleton"][idx % len(C["skeleton"])]
                cv2.line(frame, (x1,y1), (x2,y2), color, 2, cv2.LINE_AA)

        for x, y, conf in keypoints:
            if conf >= conf_thresh:
                r = 5
                cv2.circle(frame, (x,y), r+2, (0,0,0), -1)
                col = C["joint_ok"] if conf > 0.6 else C["joint_warn"]
                cv2.circle(frame, (x,y), r, col, -1)

    # ── Sudut sendi ────────────────────────────────────────────
    def draw_angle_arc(self, frame, keypoints, angles, conf_thresh=0.3):
        arc_map = {
            "left_elbow"   : ("left_shoulder",  "left_elbow",   "left_wrist"),
            "right_elbow"  : ("right_shoulder", "right_elbow",  "right_wrist"),
            "left_knee"    : ("left_hip",        "left_knee",    "left_ankle"),
            "right_knee"   : ("right_hip",       "right_knee",   "right_ankle"),
        }
        for aname, (a, b, c) in arc_map.items():
            if aname not in angles:
                continue
            ia, ib, ic = KP[a], KP[b], KP[c]
            xa, ya, ca = keypoints[ia]
            xb, yb, cb = keypoints[ib]
            xc, yc, cc = keypoints[ic]
            if ca < conf_thresh or cb < conf_thresh or cc < conf_thresh:
                continue
            ang = angles[aname]
            # Label sudut
            col = C["accent"] if 30 < ang < 170 else C["warn"]
            label = f"{ang:.0f}°"
            self.text(frame, label, xb+8, yb-8, 0.5, col, 1)

    # ── Panel kanan ────────────────────────────────────────────
    def draw_panel(self, frame, session: RehabSession, fps: float, avg_angle):
        W, H, PW = self.W, self.H, self.panel_w
        px = W - PW

        # Background panel
        self._alpha_rect(frame, px, 0, W, H, C["panel"], alpha=0.88)
        cv2.line(frame, (px, 0), (px, H), C["accent"], 1)

        y = 24
        # Header
        self.text(frame, "REHAB", px+10, y, 0.9, C["accent"], 2)
        self.text(frame, "VISION", px+88, y, 0.9, C["white"], 2)
        y += 28
        cv2.line(frame, (px+8, y), (W-8, y), C["accent"], 1)
        y += 18

        # Mode latihan
        mode = REHAB_MODES[session.mode]
        self.text(frame, f"{mode['icon']}  {mode['name']}", px+10, y, 0.55, C["accent2"], 1)
        y += 20
        self.text(frame, mode["desc"], px+10, y, 0.38, C["gray"], 1)
        y += 22
        cv2.line(frame, (px+8, y), (W-8, y), (50,60,75), 1)
        y += 14

        # Repetisi & Set
        self.text(frame, "REPETISI", px+10, y, 0.38, C["gray"], 1)
        self.text(frame, "SET", px+PW//2, y, 0.38, C["gray"], 1)
        y += 20
        rep_str = f"{session.reps}/{session.target_reps}"
        set_str = f"{session.sets}/{session.target_sets}"
        self.text(frame, rep_str, px+10, y, 1.0, C["white"], 2)
        self.text(frame, set_str, px+PW//2, y, 1.0, C["accent"], 2)
        y += 38

        # Sudut sendi
        if avg_angle is not None:
            tmin = mode["target_min"]
            tmax = mode["target_max"]
            self.text(frame, f"SUDUT: {avg_angle:.1f}°", px+10, y, 0.55, C["accent2"], 1)
            y += 20
            # Progress bar sudut
            bar_w = PW - 20
            bar_h = 12
            bx, by = px+10, y
            cv2.rectangle(frame, (bx,by), (bx+bar_w, by+bar_h), (50,60,75), -1)
            fill = int(np.clip((avg_angle - tmin) / max(1, tmax-tmin), 0, 1) * bar_w)
            col_bar = C["accent"] if tmin <= avg_angle <= tmax else C["warn"]
            cv2.rectangle(frame, (bx,by), (bx+fill, by+bar_h), col_bar, -1)
            cv2.rectangle(frame, (bx,by), (bx+bar_w, by+bar_h), C["gray"], 1)
            self.text(frame, f"{tmin}°", bx, by+bar_h+12, 0.35, C["gray"], 1)
            self.text(frame, f"{tmax}°", bx+bar_w-24, by+bar_h+12, 0.35, C["gray"], 1)
            y += bar_h + 20

        y += 4
        cv2.line(frame, (px+8, y), (W-8, y), (50,60,75), 1)
        y += 14

        # Skor kualitas
        avg_score = int(np.mean(session.score_history)) if session.score_history else 0
        score_col = C["accent"] if avg_score > 70 else (C["warn"] if avg_score > 40 else C["danger"])
        self.text(frame, f"KUALITAS GERAKAN", px+10, y, 0.38, C["gray"], 1)
        y += 18
        self._draw_gauge(frame, px+PW//2, y+4, avg_score, score_col)
        self.text(frame, f"{avg_score}%", px+10, y+4, 0.9, score_col, 2)
        y += 42

        # Feedback
        cv2.line(frame, (px+8, y), (W-8, y), (50,60,75), 1)
        y += 14
        self.text(frame, "FEEDBACK", px+10, y, 0.38, C["gray"], 1)
        y += 18
        # Wrap feedback text
        words = session.feedback.split()
        line, lines = "", []
        for w in words:
            if len(line + " " + w) <= 24:
                line = (line + " " + w).strip()
            else:
                lines.append(line)
                line = w
        if line:
            lines.append(line)
        for ln in lines[:3]:
            self.text(frame, ln, px+10, y, 0.45, session.feedback_clr, 1)
            y += 18

        # Durasi sesi
        y = H - 90
        elapsed = int(time.time() - session.start_time)
        mm, ss = divmod(elapsed, 60)
        cv2.line(frame, (px+8, y), (W-8, y), (50,60,75), 1)
        y += 14
        self.text(frame, f"⏱  {mm:02d}:{ss:02d}", px+10, y, 0.5, C["gray"], 1)
        y += 22
        self.text(frame, f"FPS: {fps:.1f}", px+10, y, 0.45, C["gray"], 1)
        y += 18
        self.text(frame, "q:keluar  s:screenshot  r:reset", px+10, y, 0.32, C["gray"], 1)
        y += 14
        self.text(frame, "1-5: ganti mode latihan", px+10, y, 0.32, C["gray"], 1)

    def _draw_gauge(self, frame, cx, cy, val, color):
        r = 22
        # Background arc
        cv2.ellipse(frame, (cx,cy), (r,r), -90, 0, 270, (50,60,75), 3)
        # Value arc
        end_angle = int(270 * val / 100)
        cv2.ellipse(frame, (cx,cy), (r,r), -90, 0, end_angle, color, 3)

    # ── Header atas ────────────────────────────────────────────
    def draw_header(self, frame, session: RehabSession, fps: float):
        H = 42
        self._alpha_rect(frame, 0, 0, self.W - self.panel_w, H, C["bg"], alpha=0.82)
        mode = REHAB_MODES[session.mode]
        ts   = datetime.datetime.now().strftime("%H:%M:%S")
        self.text(frame, f"RehabVision  |  {mode['name']}  |  {ts}", 10, 26, 0.5, C["white"], 1)

    # ── Keyboard shortcut hint ─────────────────────────────────
    def draw_mode_bar(self, frame, current_mode: int):
        by = self.H - 36
        self._alpha_rect(frame, 0, by, self.W - self.panel_w, self.H, C["bg"], alpha=0.82)
        x = 10
        for m, cfg in REHAB_MODES.items():
            label = f"[{m}] {cfg['name']}"
            col = C["accent"] if m == current_mode else C["gray"]
            self.text(frame, label, x, self.H - 14, 0.38, col, 1, shadow=False)
            x += len(label)*7 + 10


# ══════════════════════════════════════════════════════════════
# BACKEND DETEKSI — MediaPipe (fallback cepat)
# ══════════════════════════════════════════════════════════════

class MediaPipeBackend:
    """Menggunakan MediaPipe Pose untuk deteksi keypoint."""

    # Map MediaPipe landmark → COCO 17
    MP_TO_COCO = {
        0:0, 2:1, 5:2, 7:3, 8:4,
        11:5, 12:6, 13:7, 14:8, 15:9, 16:10,
        23:11, 24:12, 25:13, 26:14, 27:15, 28:16,
    }

    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose    = self.mp_pose.Pose(
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def predict(self, frame: np.ndarray) -> list:
        """Kembalikan 17 keypoint [(x,y,conf), ...]."""
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)
        H, W   = frame.shape[:2]

        kps = [(0, 0, 0.0)] * 17
        if result.pose_landmarks:
            lms = result.pose_landmarks.landmark
            for mp_idx, coco_idx in self.MP_TO_COCO.items():
                if mp_idx < len(lms):
                    lm = lms[mp_idx]
                    kps[coco_idx] = (
                        int(lm.x * W),
                        int(lm.y * H),
                        float(lm.visibility),
                    )
        return kps

    def close(self):
        self.pose.close()


# ══════════════════════════════════════════════════════════════
# BACKEND DETEKSI — ViT (model .pth)
# ══════════════════════════════════════════════════════════════

if TORCH_AVAILABLE:
    # (Definisi model disalin dari train.py / inference.py)
    try:
        from flash_attn import flash_attn_qkvpacked_func
        FLASH_ATTN_AVAILABLE = True
    except Exception:
        FLASH_ATTN_AVAILABLE = False

    class RotaryEmbedding(nn.Module):
        def __init__(self, dim, max_seq_len=4096):
            super().__init__()
            inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
            self.register_buffer("inv_freq", inv_freq)
            self.max_seq_len = max_seq_len
            self._build_cache(max_seq_len)

        def _build_cache(self, seq_len):
            t    = torch.arange(seq_len, device=self.inv_freq.device).float()
            emb  = torch.cat([torch.einsum("i,j->ij", t, self.inv_freq)]*2, dim=-1)
            self.register_buffer("cos_cached", emb.cos()[None, None])
            self.register_buffer("sin_cached", emb.sin()[None, None])

        def forward(self, x, seq_len):
            if seq_len > self.max_seq_len:
                self._build_cache(seq_len)
            return self.cos_cached[:,:,:seq_len,:], self.sin_cached[:,:,:seq_len,:]

    def rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    def apply_rotary_emb(q, k, cos, sin):
        return (q*cos)+(rotate_half(q)*sin), (k*cos)+(rotate_half(k)*sin)

    class Learnable2DSinusoidalPE(nn.Module):
        def __init__(self, d, H, W):
            super().__init__()
            self.h, self.w, self.d = H, W, d
            dh = d//2
            pe_y, pe_x = torch.zeros(H, dh), torch.zeros(W, dh)
            dt  = torch.exp(torch.arange(0,dh,2).float() * -(math.log(10000)/dh))
            for pe, N in [(pe_y,H),(pe_x,W)]:
                pos = torch.arange(N).unsqueeze(1).float()
                pe[:,0::2] = torch.sin(pos*dt)
                pe[:,1::2] = torch.cos(pos*dt)
            ey = pe_y.unsqueeze(1).expand(H,W,dh)
            ex = pe_x.unsqueeze(0).expand(H,W,dh)
            self.register_buffer("pe_base", torch.cat([ey,ex],dim=-1).view(H*W,d))
            self.pe_offset = nn.Parameter(torch.zeros(1,H*W+1,d))

        def forward(self, cls_token=True):
            pe = torch.cat([torch.zeros(1,1,self.d,device=self.pe_base.device),
                            self.pe_base.unsqueeze(0)], dim=1) if cls_token else self.pe_base.unsqueeze(0)
            return pe + self.pe_offset

    class EfficientMHA(nn.Module):
        def __init__(self, dim, heads, drop=0., rope=True, max_seq=4096):
            super().__init__()
            self.h, self.hd = heads, dim//heads
            self.scale = self.hd**-0.5
            self.qkv   = nn.Linear(dim, 3*dim)
            self.proj  = nn.Linear(dim, dim)
            self.use_rope = rope
            if rope:
                self.rope = RotaryEmbedding(self.hd, max_seq)
            else:
                self.rel_bias = nn.Parameter(torch.zeros(heads,1,1))

        def forward(self, x, mask=None):
            B,N,C = x.shape
            qkv = rearrange(self.qkv(x),"b n (t h d)->t b h n d",t=3,h=self.h)
            q,k,v = qkv.unbind(0)
            if self.use_rope:
                cos,sin = self.rope(q, N)
                q,k = apply_rotary_emb(q,k,cos,sin)
            try:
                out = F.scaled_dot_product_attention(q,k,v,scale=self.scale,dropout_p=0.)
            except Exception:
                attn = torch.einsum("bhnd,bhmd->bhnm",q,k)*self.scale
                attn = F.softmax(attn,-1)
                out  = torch.einsum("bhnm,bhmd->bhnd",attn,v)
            return self.proj(rearrange(out,"b h n d->b n (h d)"))

    class DropPath(nn.Module):
        def __init__(self, p=0.):
            super().__init__()
            self.p = p
        def forward(self, x):
            if not self.training or self.p==0: return x
            keep = 1-self.p
            n = (x.shape[0],)+(1,)*(x.ndim-1)
            return x * torch.bernoulli(torch.full(n,keep,device=x.device)) / keep

    class TBlock(nn.Module):
        def __init__(self, dim, heads, mlp=4., drop=0., dp=0., rope=True, maxs=4096):
            super().__init__()
            self.n1  = nn.LayerNorm(dim)
            self.attn= EfficientMHA(dim, heads, drop, rope, maxs)
            self.n2  = nn.LayerNorm(dim)
            md = int(dim*mlp)
            self.mlp = nn.Sequential(nn.Linear(dim,md),nn.GELU(),nn.Dropout(drop),
                                     nn.Linear(md,dim),nn.Dropout(drop))
            self.dp  = DropPath(dp) if dp>0 else nn.Identity()
        def forward(self, x):
            x = x + self.dp(self.attn(self.n1(x)))
            x = x + self.dp(self.mlp(self.n2(x)))
            return x

    class ViTPoseEstimation(nn.Module):
        def __init__(self, img=256, ps=16, ch=3, dim=768, depth=12,
                     heads=12, mlp=4., kps=17, drop=0.1, dp=0.1, rope=True, gc=False):
            super().__init__()
            Hp = img//ps; Wp = img//ps; N = Hp*Wp
            self.H_patches, self.W_patches = Hp, Wp
            self.patch_embed = nn.Conv2d(ch,dim,ps,ps)
            self.cls_token   = nn.Parameter(torch.zeros(1,1,dim))
            self.pos_enc     = Learnable2DSinusoidalPE(dim,Hp,Wp)
            dpr = [x.item() for x in torch.linspace(0,dp,depth)]
            self.blocks  = nn.ModuleList([TBlock(dim,heads,mlp,drop,dpr[i],rope,N+1) for i in range(depth)])
            self.norm    = nn.LayerNorm(dim)
            self.decoder = nn.Sequential(
                nn.ConvTranspose2d(dim,256,2,2),nn.BatchNorm2d(256),nn.ReLU(True),
                nn.ConvTranspose2d(256,256,2,2),nn.BatchNorm2d(256),nn.ReLU(True),
                nn.Conv2d(256,kps,1))
        def forward(self, x):
            B = x.shape[0]
            x = self.patch_embed(x)
            H,W = x.shape[2], x.shape[3]
            x = rearrange(x,"b d h w->b (h w) d")
            cls = repeat(self.cls_token,"1 1 d->b 1 d",b=B)
            x = torch.cat([cls,x],1) + self.pos_enc()
            for bl in self.blocks: x = bl(x)
            x = self.norm(x)[:,1:]
            x = rearrange(x,"b (h w) d->b d h w",h=H,w=W)
            return self.decoder(x)

    class ViTBackend:
        MEAN = [0.485,0.456,0.406]
        STD  = [0.229,0.224,0.225]

        def __init__(self, ckpt_path, device):
            self.device = device
            ckpt = torch.load(ckpt_path, map_location=device)
            if isinstance(ckpt,dict) and "model_state_dict" in ckpt:
                sd  = ckpt["model_state_dict"]
                cfg = ckpt.get("config",{})
            else:
                sd, cfg = ckpt, {}
            self.img_size = cfg.get("image_size",256)
            self.n_kps    = cfg.get("num_keypoints",17)
            self.model = ViTPoseEstimation(
                img=self.img_size,
                ps=cfg.get("patch_size",16),
                dim=cfg.get("embed_dim",768),
                depth=cfg.get("depth",12),
                heads=cfg.get("num_heads",12),
                kps=self.n_kps,
                rope=cfg.get("use_rope",True),
            ).to(device)
            self.model.load_state_dict(sd)
            self.model.eval()
            self.tfm = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(self.MEAN, self.STD),
            ])

        @torch.no_grad()
        def predict(self, frame: np.ndarray) -> list:
            H, W = frame.shape[:2]
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res   = cv2.resize(rgb, (self.img_size, self.img_size))
            inp   = self.tfm(res).unsqueeze(0).to(self.device)
            with torch.cuda.amp.autocast(enabled=(self.device.type=="cuda")):
                hm = self.model(inp)[0].cpu().float().numpy()  # [K,h,w]
            K, Hh, Wh = hm.shape
            kps = []
            for k in range(K):
                h = hm[k]
                flat = h.flatten()
                exp  = np.exp(flat - flat.max())
                prob = exp / exp.sum()
                xs = np.arange(Wh); ys = np.arange(Hh)
                gx,gy = np.meshgrid(xs,ys)
                sx = float((prob*gx.flatten()).sum()) / Wh * W
                sy = float((prob*gy.flatten()).sum()) / Hh * H
                kps.append((int(sx), int(sy), float(h.max())))
            return kps

        def close(self): pass


# ══════════════════════════════════════════════════════════════
# APLIKASI UTAMA
# ══════════════════════════════════════════════════════════════

class RehabApp:
    def __init__(self, args):
        self.args = args

        # ── Pilih backend ──
        if args.checkpoint and TORCH_AVAILABLE:
            print(f"[INFO] Menggunakan ViT backend: {args.checkpoint}")
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.backend = ViTBackend(args.checkpoint, device)
            self.backend_name = "ViT"
        elif MP_AVAILABLE:
            print("[INFO] Menggunakan MediaPipe backend")
            self.backend = MediaPipeBackend()
            self.backend_name = "MediaPipe"
        else:
            sys.exit("[ERROR] Tidak ada backend tersedia. Install mediapipe atau sediakan --checkpoint")

        # ── Kamera ──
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

        # FPS
        self.fps_hist = deque(maxlen=30)
        self.t_prev   = time.perf_counter()

        # Rekam video opsional
        self.writer = None
        if args.record:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(args.record, fourcc, 20, (self.W, self.H))
            print(f"[INFO] Merekam ke: {args.record}")

        Path("screenshots").mkdir(exist_ok=True)

    def _calc_fps(self):
        now = time.perf_counter()
        self.fps_hist.append(1.0 / max(1e-6, now - self.t_prev))
        self.t_prev = now
        return sum(self.fps_hist) / len(self.fps_hist)

    def _handle_key(self, key):
        if key in (ord('q'), 27):
            return False
        if key == ord('r'):
            self.session.reset()
        if key == ord('s'):
            ts  = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            pth = f"screenshots/rehab_{ts}.jpg"
            cv2.imwrite(pth, self._last_frame)
            print(f"[SAVED] {pth}")
        for m in range(1, 6):
            if key == ord(str(m)):
                self.session.set_mode(m)
        return True

    def run(self):
        print("\n" + "="*55)
        print("  RehabVision — Deteksi Pose Realtime untuk Rehabilitasi")
        print("="*55)
        print("  Kontrol:")
        print("   q / ESC  : Keluar")
        print("   r        : Reset sesi")
        print("   s        : Screenshot")
        print("   1-5      : Pilih mode latihan")
        print("="*55 + "\n")

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            if self.args.mirror:
                frame = cv2.flip(frame, 1)

            # ── Deteksi ──
            keypoints = self.backend.predict(frame)

            # ── Hitung sudut ──
            angles    = compute_angles(keypoints, conf_thresh=self.args.conf)
            avg_angle = self.session.update(angles)

            # ── FPS ──
            fps = self._calc_fps()

            # ── Gambar ──
            self.ui.draw_skeleton(frame, keypoints, conf_thresh=self.args.conf)
            self.ui.draw_angle_arc(frame, keypoints, angles, conf_thresh=self.args.conf)
            self.ui.draw_header(frame, self.session, fps)
            self.ui.draw_panel(frame, self.session, fps, avg_angle)
            self.ui.draw_mode_bar(frame, self.session.mode)

            # Badge backend
            badge = f" {self.backend_name} "
            cv2.rectangle(frame, (8, self.H-60), (8+len(badge)*9, self.H-44), C["accent"], -1)
            cv2.putText(frame, badge, (10, self.H-47), cv2.FONT_HERSHEY_SIMPLEX,
                        0.38, C["bg"], 1, cv2.LINE_AA)

            self._last_frame = frame.copy()

            if self.writer:
                self.writer.write(frame)

            cv2.imshow("RehabVision — Realtime Pose Rehabilitasi", frame)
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
        print(f"\n[SELESAI] Durasi sesi: {mm:02d}:{ss:02d}")
        print(f"          Total set  : {self.session.sets}/{self.session.target_sets}")


# ══════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(description="RehabVision — Realtime Pose Rehabilitasi")
    p.add_argument("--checkpoint", type=str, default=None,
                   help="Path model .pth (opsional, fallback ke MediaPipe)")
    p.add_argument("--camera",  type=int,   default=0,
                   help="Index kamera (default: 0)")
    p.add_argument("--video",   type=str,   default=None,
                   help="Path file video sebagai input")
    p.add_argument("--width",   type=int,   default=1280,
                   help="Lebar frame kamera")
    p.add_argument("--height",  type=int,   default=720,
                   help="Tinggi frame kamera")
    p.add_argument("--conf",    type=float, default=0.35,
                   help="Confidence threshold keypoint (default: 0.35)")
    p.add_argument("--record",  type=str,   default=None,
                   help="Simpan sesi ke file .mp4")
    p.add_argument("--mirror",  action="store_true", default=True,
                   help="Mirror horizontal (default: aktif)")
    p.add_argument("--device",  type=str,   default="auto",
                   choices=["auto","cpu","cuda"])
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app  = RehabApp(args)
    app.run()
