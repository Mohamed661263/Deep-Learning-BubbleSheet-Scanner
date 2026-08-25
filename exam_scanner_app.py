"""
Face-Verified Bubble-Sheet Exam Scanner -- Integrated App
=========================================================
Single Tkinter window combining:
  Stage 1: Face capture (Haar cascade + stability gate)
  Stage 2: Paper capture (Otsu + morphology + quad detection)
  Stage 3: Review thumbnails, retake if needed
  Stage 4: Processing pipeline (background thread)
  Stage 5: Results -- verified/rejected, name, score, breakdown

Tabs: Scan Exam | Register Student | Settings

Run: python exam_scanner_app.py

Requires:
    pip install opencv-python pillow numpy
    (optional) conda install -c conda-forge dlib && pip install face_recognition
"""

from __future__ import annotations

import json
import os
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

try:
    import face_recognition as _fr_check  # noqa
    FACE_RECOGNITION_AVAILABLE = True
except ImportError:
    FACE_RECOGNITION_AVAILABLE = False

# ============================================================
# Config
# ============================================================
CAPTURE_DIR          = "captures"
CAM_INDEX            = 0
FRAME_W, FRAME_H     = 800, 600
WARP_W,  WARP_H      = 800, 1000
STABLE_FRAMES        = 8
FILL_THRESHOLD       = 150
AMBIGUITY_MARGIN     = 12
FACE_MATCH_THRESHOLD = 0.6
DEFAULT_COORDS_PATH  = "bubble_coords.json"
DEFAULT_DB_PATH      = "database.json"
DEFAULT_KEY_PATH     = "answer_key.json"

os.makedirs(CAPTURE_DIR, exist_ok=True)

# ============================================================
# Colours & fonts
# ============================================================
BG       = "#1a1d27"
BG2      = "#22263a"
CARD     = "#2b3050"
ACCENT   = "#5b8dee"
GREEN    = "#3ecf8e"
RED      = "#e05252"
YELLOW   = "#f0b429"
TEXT     = "#e8ecf4"
MUTED    = "#8890a8"
FONT_HDR = ("Segoe UI", 13, "bold")
FONT_LBL = ("Segoe UI", 10)
FONT_SM  = ("Segoe UI", 9)
FONT_BIG = ("Segoe UI", 18, "bold")
FONT_MED = ("Segoe UI", 12, "bold")

# ============================================================
# Image-processing helpers (mirrors app.py / process.py)
# ============================================================
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

STAGE_FACE       = "face"
STAGE_PAPER      = "paper"
STAGE_REVIEW     = "review"
STAGE_PROCESSING = "processing"
STAGE_RESULT     = "result"


def find_paper(contours, frame_area, min_area_ratio=0.05):
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area_ratio * frame_area:
            continue
        peri = cv2.arcLength(contour, True)
        for eps in (0.015, 0.02, 0.03, 0.04, 0.05, 0.06):
            approx = cv2.approxPolyDP(contour, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                x, y, w, h = cv2.boundingRect(approx)
                if area / float(w * h) > 0.65:
                    candidates.append((area, approx))
                    break
    if not candidates:
        return None
    candidates.sort(key=lambda c: c[0], reverse=True)
    return candidates[0][1]


def order_points(pts):
    pts     = pts.reshape(4, 2)
    ordered = np.zeros((4, 2), dtype="float32")
    s           = pts.sum(axis=1)
    ordered[0]  = pts[np.argmin(s)]
    ordered[2]  = pts[np.argmax(s)]
    diff        = np.diff(pts, axis=1)
    ordered[1]  = pts[np.argmin(diff)]
    ordered[3]  = pts[np.argmax(diff)]
    return ordered


def warp_paper(frame, paper_pts, out_w=WARP_W, out_h=WARP_H):
    rect = order_points(paper_pts)
    dst  = np.array([[0,0],[out_w-1,0],[out_w-1,out_h-1],[0,out_h-1]],
                    dtype="float32")
    M    = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(frame, M, (out_w, out_h))


def _find_paper_in_mask(mask, frame_area, min_area_ratio=0.05):
    """Try to find a paper quad from a binary mask using both EXTERNAL and
    TREE retrieval modes.  Returns the quad or None."""
    for mode in (cv2.RETR_EXTERNAL, cv2.RETR_TREE):
        contours, _ = cv2.findContours(mask, mode, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]
        result = find_paper(contours, frame_area, min_area_ratio)
        if result is not None:
            return result
    return None


def detect_paper_quad(frame):
    """Multi-strategy paper detection.

    Tries three approaches in order of reliability:
      1. Canny edge detection  (best for clear paper edges)
      2. Adaptive thresholding  (handles uneven lighting)
      3. Otsu thresholding      (original fallback)
    Returns the first successful quad, or None.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frame_area = frame.shape[0] * frame.shape[1]

    # --- Strategy 1: Canny edges (primary) ---
    blur1 = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur1, 50, 150)
    kernel_sm = np.ones((5, 5), np.uint8)
    edges = cv2.dilate(edges, kernel_sm, iterations=2)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_sm, iterations=1)
    result = _find_paper_in_mask(edges, frame_area)
    if result is not None:
        return result

    # --- Strategy 2: Adaptive threshold (uneven lighting) ---
    blur2 = cv2.bilateralFilter(gray, 9, 75, 75)
    adapt = cv2.adaptiveThreshold(
        blur2, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 15, 4)
    kernel_md = np.ones((7, 7), np.uint8)
    adapt = cv2.morphologyEx(adapt, cv2.MORPH_CLOSE, kernel_md, iterations=2)
    adapt = cv2.morphologyEx(adapt, cv2.MORPH_OPEN,  kernel_md, iterations=1)
    result = _find_paper_in_mask(adapt, frame_area)
    if result is not None:
        return result

    # --- Strategy 3: Otsu threshold (fallback) ---
    blur3 = cv2.GaussianBlur(gray, (7, 7), 0)
    _, otsu = cv2.threshold(blur3, 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel_lg = np.ones((7, 7), np.uint8)
    otsu = cv2.morphologyEx(otsu, cv2.MORPH_OPEN,  kernel_lg, iterations=1)
    otsu = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel_lg, iterations=2)
    return _find_paper_in_mask(otsu, frame_area)


# ============================================================
# Bubble reading (inline -- no circular import with process.py)
# ============================================================
def sample_group_darkness(gray, group_coords, radius=9):
    darkness = {}
    for label, (x, y) in group_coords.items():
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.circle(mask, (int(x), int(y)), max(radius - 2, 3), 255, -1)
        darkness[label] = cv2.mean(gray, mask=mask)[0]
    return darkness


def pick_filled(darkness_dict, fill_thresh, amb_margin):
    ranked = sorted(darkness_dict.items(), key=lambda kv: kv[1])
    best_label, best_val = ranked[0]
    second_val = ranked[1][1] if len(ranked) > 1 else 255
    if best_val > fill_thresh:
        return None, darkness_dict
    if (second_val - best_val) < amb_margin:
        return "AMBIGUOUS", darkness_dict
    return best_label, darkness_dict


def read_id(gray, coords, fill_thresh, amb_margin, n_digits=8):
    digits, problems = [], []
    for i in range(n_digits):
        group  = coords["id_bubbles"][str(i)]
        dark   = sample_group_darkness(gray, group)
        result, _ = pick_filled(dark, fill_thresh, amb_margin)
        if result is None:
            problems.append(f"Digit {i+1}: no mark"); digits.append("?")
        elif result == "AMBIGUOUS":
            problems.append(f"Digit {i+1}: ambiguous"); digits.append("?")
        else:
            digits.append(result)
    return "".join(digits), problems


def read_answers(gray, coords, fill_thresh, amb_margin, n_questions=40):
    answers, problems = {}, []
    for q in range(1, n_questions + 1):
        group  = coords["question_bubbles"][str(q)]
        dark   = sample_group_darkness(gray, group)
        result, _ = pick_filled(dark, fill_thresh, amb_margin)
        if result is None:
            answers[q] = None; problems.append(f"Q{q}: blank")
        elif result == "AMBIGUOUS":
            answers[q] = None; problems.append(f"Q{q}: ambiguous")
        else:
            answers[q] = result
    return answers, problems


def grade(answers, answer_key):
    total, correct, breakdown = len(answer_key), 0, {}
    for q_str, correct_choice in answer_key.items():
        q        = int(q_str)
        given    = answers.get(q)
        ok       = (given == correct_choice)
        correct += int(ok)
        breakdown[q] = {"given": given, "correct": correct_choice, "ok": ok}
    return correct, total, breakdown


def cv2_to_pil(cv_img, max_w=160, max_h=200):
    rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    pil.thumbnail((max_w, max_h), Image.LANCZOS)
    return pil


# ============================================================
# Main Application
# ============================================================
class ExamScannerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Face-Verified Exam Scanner")
        self.root.configure(bg=BG)
        self.root.resizable(True, True)
        self.root.minsize(1100, 700)

        # runtime state
        self.cap: Optional[cv2.VideoCapture] = None
        self.stage            = STAGE_FACE
        self.stable_count     = 0
        self.last_metric      = None
        self.face_img         = None
        self.paper_raw_img    = None
        self.paper_warped_img = None
        self.saved_face_path  = None
        self.saved_warp_path  = None

        # config vars
        self.coords_path = tk.StringVar(value=DEFAULT_COORDS_PATH)
        self.db_path     = tk.StringVar(value=DEFAULT_DB_PATH)
        self.key_path    = tk.StringVar(value=DEFAULT_KEY_PATH)
        self.fill_thresh = tk.IntVar(value=FILL_THRESHOLD)
        self.amb_margin  = tk.IntVar(value=AMBIGUITY_MARGIN)
        self.face_thresh = tk.DoubleVar(value=FACE_MATCH_THRESHOLD)
        self.stable_req  = tk.IntVar(value=STABLE_FRAMES)

        self._build_header()
        self._build_notebook()
        self._build_scan_tab()
        self._build_register_tab()
        self._build_settings_tab()
        self._open_camera()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._update_frame()

    # ----------------------------------------------------------
    def _open_camera(self):
        self.cap = cv2.VideoCapture(CAM_INDEX)
        if not self.cap.isOpened():
            self._set_status("Camera not available - check connection.", YELLOW)

    def _on_close(self):
        if self.cap and self.cap.isOpened():
            self.cap.release()
        self.root.destroy()

    # ----------------------------------------------------------
    def _build_header(self):
        hdr = tk.Frame(self.root, bg=CARD, height=52)
        hdr.pack(fill="x", side="top")
        hdr.pack_propagate(False)
        tk.Label(hdr, text="  Face-Verified Exam Scanner",
                 font=FONT_HDR, bg=CARD, fg=TEXT).pack(side="left", padx=18, pady=12)
        badge_text  = ("face_recognition OK" if FACE_RECOGNITION_AVAILABLE
                       else "face_recognition NOT installed  (face verify disabled)")
        badge_color = GREEN if FACE_RECOGNITION_AVAILABLE else YELLOW
        tk.Label(hdr, text=badge_text, font=FONT_SM,
                 bg=CARD, fg=badge_color).pack(side="right", padx=18)

    # ----------------------------------------------------------
    def _build_notebook(self):
        style = ttk.Style()
        style.theme_use("default")
        style.configure("Dark.TNotebook",
                        background=BG, borderwidth=0, tabmargins=[0, 0, 0, 0])
        style.configure("Dark.TNotebook.Tab",
                        background=BG2, foreground=MUTED,
                        font=FONT_LBL, padding=[14, 7], borderwidth=0)
        style.map("Dark.TNotebook.Tab",
                  background=[("selected", CARD)],
                  foreground=[("selected", TEXT)])
        self.nb = ttk.Notebook(self.root, style="Dark.TNotebook")
        self.nb.pack(fill="both", expand=True)
        self.scan_tab     = tk.Frame(self.nb, bg=BG)
        self.register_tab = tk.Frame(self.nb, bg=BG)
        self.settings_tab = tk.Frame(self.nb, bg=BG)
        self.nb.add(self.scan_tab,     text="  Scan Exam  ")
        self.nb.add(self.register_tab, text="  Register Student  ")
        self.nb.add(self.settings_tab, text="  Settings  ")

    # ============================================================
    # SCAN TAB
    # ============================================================
    def _build_scan_tab(self):
        tab = self.scan_tab
        self._build_stage_strip(tab)
        body = tk.Frame(tab, bg=BG)
        body.pack(fill="both", expand=True, padx=12, pady=8)
        cam_frame = tk.Frame(body, bg=CARD)
        cam_frame.pack(side="left", fill="both", expand=True, padx=(0, 6))
        self.video_label = tk.Label(cam_frame, bg="#0d0f17")
        self.video_label.pack(fill="both", expand=True, padx=2, pady=2)
        rhs = tk.Frame(body, bg=BG, width=330)
        rhs.pack(side="right", fill="y", padx=(6, 0))
        rhs.pack_propagate(False)
        self._build_workflow_panel(rhs)
        self._build_control_bar(tab)

    def _build_stage_strip(self, parent):
        strip = tk.Frame(parent, bg=BG2, height=42)
        strip.pack(fill="x")
        strip.pack_propagate(False)
        stages = [("1","Face"),("2","Paper"),("3","Review"),
                  ("4","Process"),("5","Result")]
        self._stage_labels: dict[str, tk.Label] = {}
        inner = tk.Frame(strip, bg=BG2)
        inner.place(relx=0.5, rely=0.5, anchor="center")
        for idx, (num, name) in enumerate(stages):
            lbl = tk.Label(inner, text=f"  {num}. {name}  ",
                           font=FONT_SM, bg=BG2, fg=MUTED, padx=4)
            lbl.pack(side="left")
            self._stage_labels[name.lower()] = lbl
            if idx < len(stages) - 1:
                tk.Label(inner, text=">", font=FONT_SM,
                         bg=BG2, fg=MUTED).pack(side="left")
        self._refresh_stage_strip()

    def _refresh_stage_strip(self):
        mapping = {STAGE_FACE:"face", STAGE_PAPER:"paper",
                   STAGE_REVIEW:"review", STAGE_PROCESSING:"process",
                   STAGE_RESULT:"result"}
        active = mapping.get(self.stage, "face")
        for key, lbl in self._stage_labels.items():
            if key == active:
                lbl.configure(fg=ACCENT, font=("Segoe UI", 9, "bold"))
            else:
                lbl.configure(fg=MUTED, font=FONT_SM)

    def _build_workflow_panel(self, parent):
        self.status_var = tk.StringVar(value="Position face in frame...")
        sf = tk.Frame(parent, bg=CARD, pady=10)
        sf.pack(fill="x", pady=(0, 8))
        self.status_lbl = tk.Label(sf, textvariable=self.status_var,
                                   font=FONT_MED, bg=CARD, fg=TEXT,
                                   wraplength=300, justify="center")
        self.status_lbl.pack(padx=12)

        thumb_frame = tk.Frame(parent, bg=BG)
        thumb_frame.pack(fill="x", pady=(0, 8))
        for title, slot in [("Face","face"),("Paper (raw)","raw"),("Warped","warp")]:
            col = tk.Frame(thumb_frame, bg=CARD, padx=4, pady=6)
            col.pack(side="left", expand=True, fill="both", padx=3)
            tk.Label(col, text=title, font=FONT_SM, bg=CARD, fg=MUTED).pack()
            lbl = tk.Label(col, bg="#181b28", width=12, height=6,
                           text="--", fg=MUTED, font=FONT_SM)
            lbl.pack(padx=2, pady=4)
            setattr(self, f"{slot}_thumb_label", lbl)

        self.results_frame = tk.Frame(parent, bg=BG)
        self.results_frame.pack(fill="both", expand=True)

    def _build_control_bar(self, parent):
        bar = tk.Frame(parent, bg=BG2, height=56)
        bar.pack(fill="x", side="bottom")
        bar.pack_propagate(False)
        inner = tk.Frame(bar, bg=BG2)
        inner.place(relx=0.5, rely=0.5, anchor="center")
        cfg = dict(font=FONT_LBL, padx=16, pady=7, bd=0,
                   cursor="hand2", activeforeground="white", relief="flat")
        self.btn_capture = tk.Button(inner, text="Capture Face",
            bg=ACCENT, fg="white", activebackground="#4a7ce0",
            command=self._on_capture, **cfg)
        self.btn_capture.pack(side="left", padx=6)
        self.btn_retake = tk.Button(inner, text="Retake",
            bg=CARD, fg=TEXT, activebackground="#3a4060",
            command=self._on_retake, state=tk.DISABLED, **cfg)
        self.btn_retake.pack(side="left", padx=6)
        self.btn_process = tk.Button(inner, text="Process & Grade",
            bg=GREEN, fg="#0d1a0d", activebackground="#2eb87a",
            command=self._on_process, state=tk.DISABLED, **cfg)
        self.btn_process.pack(side="left", padx=6)
        self.btn_new = tk.Button(inner, text="New Student",
            bg=CARD, fg=TEXT, activebackground="#3a4060",
            command=self._on_new_student, state=tk.DISABLED, **cfg)
        self.btn_new.pack(side="left", padx=6)

    # ----------------------------------------------------------
    def _update_frame(self):
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                frame   = cv2.resize(frame, (FRAME_W, FRAME_H))
                display = frame.copy()
                if self.stage == STAGE_FACE:
                    self._process_face_stage(frame, display)
                elif self.stage == STAGE_PAPER:
                    self._process_paper_stage(frame, display)
                elif self.stage == STAGE_REVIEW:
                    cv2.putText(display, "Review captures on the right >",
                                (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, (255, 255, 200), 2)
                elif self.stage == STAGE_PROCESSING:
                    cv2.putText(display, "Processing...",
                                (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                                0.9, (100, 220, 255), 2)
                else:
                    cv2.putText(display, "Done -- click New Student to continue",
                                (14, 40), cv2.FONT_HERSHEY_SIMPLEX,
                                0.65, (80, 255, 140), 2)
                rgb   = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
                imgtk = ImageTk.PhotoImage(image=Image.fromarray(rgb))
                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk)
        self.root.after(15, self._update_frame)

    # ----------------------------------------------------------
    def _process_face_stage(self, frame, display):
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))
        if len(faces) == 1:
            x, y, w, h = faces[0]
            cv2.rectangle(display, (x, y), (x+w, y+h), (90, 180, 255), 2)
            metric = (x, y, w, h)
            if self.last_metric is not None:
                shift = sum(abs(a-b) for a, b in zip(metric, self.last_metric))
                self.stable_count = self.stable_count + 1 if shift < 15 else 0
            self.last_metric = metric
            n = self.stable_req.get()
            if self.stable_count >= n:
                self._set_status("Face steady - ready to capture!", GREEN)
                cv2.rectangle(display, (x, y), (x+w, y+h), (80, 255, 140), 3)
            else:
                self._set_status(f"Hold still...  {self.stable_count}/{n}", YELLOW)
        elif len(faces) == 0:
            self.stable_count = 0; self.last_metric = None
            self._set_status("No face detected - face the camera", MUTED)
        else:
            self.stable_count = 0; self.last_metric = None
            self._set_status("Multiple faces - only one person please", RED)

    def _process_paper_stage(self, frame, display):
        quad = detect_paper_quad(frame)
        if quad is not None:
            cv2.drawContours(display, [quad], -1, (80, 255, 140), 3)
            area = cv2.contourArea(quad)
            if self.last_metric is not None:
                similar = (abs(area - self.last_metric)
                           / max(self.last_metric, 1)) < 0.05
                self.stable_count = self.stable_count + 1 if similar else 0
            self.last_metric = area
            n = self.stable_req.get()
            if self.stable_count >= n:
                self._set_status("Paper steady - ready to capture!", GREEN)
            else:
                self._set_status(
                    f"Hold paper steady...  {self.stable_count}/{n}", YELLOW)
        else:
            self.stable_count = 0; self.last_metric = None
            self._set_status("No paper detected - show full sheet flat", MUTED)

    # ----------------------------------------------------------
    def _on_capture(self):
        if not (self.cap and self.cap.isOpened()):
            messagebox.showerror("Camera error", "Camera not available.")
            return
        ret, frame = self.cap.read()
        if not ret:
            return
        frame = cv2.resize(frame, (FRAME_W, FRAME_H))

        if self.stage == STAGE_FACE:
            gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray, 1.1, 5, minSize=(100, 100))
            if len(faces) != 1:
                messagebox.showwarning(
                    "Capture failed", "Need exactly one clear face visible.")
                return
            self.face_img = frame.copy()
            self._set_thumb("face", frame)
            self.stage = STAGE_PAPER
            self.stable_count = 0; self.last_metric = None
            self.btn_capture.configure(text="Capture Paper")
            self.btn_retake.configure(state=tk.NORMAL)
            self._set_status("Face captured!  Now show the bubble sheet.", TEXT)
            self._refresh_stage_strip()

        elif self.stage == STAGE_PAPER:
            quad = detect_paper_quad(frame)
            if quad is None:
                messagebox.showwarning(
                    "Capture failed",
                    "No paper detected.  Hold it flat and steady.")
                return
            self.paper_raw_img    = frame.copy()
            self.paper_warped_img = warp_paper(frame, quad)
            self._set_thumb("raw",  frame)
            self._set_thumb("warp", self.paper_warped_img)
            self.stage = STAGE_REVIEW
            self.btn_capture.configure(state=tk.DISABLED)
            self.btn_process.configure(state=tk.NORMAL)
            self._set_status("Review captures, then click Process & Grade", TEXT)
            self._refresh_stage_strip()

    def _on_retake(self):
        if self.stage == STAGE_PAPER and self.paper_warped_img is None:
            self.face_img = None; self.stage = STAGE_FACE
            self.stable_count = 0; self.last_metric = None
            self.btn_capture.configure(text="Capture Face", state=tk.NORMAL)
            self.btn_retake.configure(state=tk.DISABLED)
            self.btn_process.configure(state=tk.DISABLED)
            self._clear_thumb("face")
            self._set_status("Retaking face photo...", TEXT)
        elif self.stage in (STAGE_REVIEW, STAGE_RESULT):
            self.paper_raw_img = None; self.paper_warped_img = None
            self.stage = STAGE_PAPER
            self.stable_count = 0; self.last_metric = None
            self.btn_capture.configure(text="Capture Paper", state=tk.NORMAL)
            self.btn_process.configure(state=tk.DISABLED)
            self.btn_new.configure(state=tk.DISABLED)
            self._clear_thumb("raw"); self._clear_thumb("warp")
            self._clear_results()
            self._set_status("Retaking paper photo...", TEXT)
        self._refresh_stage_strip()

    def _on_process(self):
        missing = []
        for label, path in [("bubble_coords", self.coords_path.get()),
                             ("database",      self.db_path.get()),
                             ("answer_key",    self.key_path.get())]:
            if not os.path.exists(path):
                missing.append(f"{label}: {path}")
        if missing:
            messagebox.showerror(
                "Missing files",
                "Cannot process - file(s) not found:\n"
                + "\n".join(missing)
                + "\n\nCheck the Settings tab.")
            return
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.saved_face_path = os.path.join(CAPTURE_DIR, f"face_{stamp}.jpg")
        saved_raw            = os.path.join(CAPTURE_DIR,
                                            f"paper_raw_{stamp}.jpg")
        self.saved_warp_path = os.path.join(CAPTURE_DIR,
                                            f"paper_warped_{stamp}.jpg")
        cv2.imwrite(self.saved_face_path, self.face_img)
        cv2.imwrite(saved_raw,            self.paper_raw_img)
        cv2.imwrite(self.saved_warp_path, self.paper_warped_img)
        self.stage = STAGE_PROCESSING
        self.btn_process.configure(state=tk.DISABLED)
        self.btn_retake.configure(state=tk.DISABLED)
        self._set_status("Processing...", ACCENT)
        self._refresh_stage_strip()
        self._clear_results()
        threading.Thread(target=self._run_pipeline_thread, daemon=True).start()

    def _on_new_student(self):
        self.face_img = None; self.paper_raw_img = None
        self.paper_warped_img = None
        self.saved_face_path  = None; self.saved_warp_path = None
        self.stage = STAGE_FACE; self.stable_count = 0; self.last_metric = None
        self.btn_capture.configure(text="Capture Face", state=tk.NORMAL)
        self.btn_retake.configure(state=tk.DISABLED)
        self.btn_process.configure(state=tk.DISABLED)
        self.btn_new.configure(state=tk.DISABLED)
        for slot in ("face", "raw", "warp"):
            self._clear_thumb(slot)
        self._clear_results()
        self._set_status("Position face in frame...", TEXT)
        self._refresh_stage_strip()

    # ----------------------------------------------------------
    def _run_pipeline_thread(self):
        result = {}
        try:
            coords     = self._load_json(self.coords_path.get())
            database   = self._load_json(self.db_path.get())
            answer_key = self._load_json(self.key_path.get())
            warped = cv2.imread(self.saved_warp_path)
            if warped is None:
                raise RuntimeError("Could not read warped paper image.")
            gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
            ft = self.fill_thresh.get()
            am = self.amb_margin.get()

            # ---- Identify student by FACE (primary) ----
            if FACE_RECOGNITION_AVAILABLE:
                import face_recognition
                cap_img  = face_recognition.load_image_file(self.saved_face_path)
                cap_encs = face_recognition.face_encodings(cap_img)
                if not cap_encs:
                    result["status"] = "REJECTED"
                    result["reason"] = "No face detected in captured photo."
                    self.root.after(0, self._show_result, result)
                    return

                captured_enc = cap_encs[0]
                best_id       = None
                best_name     = None
                best_distance = float("inf")

                for sid, sdata in database.items():
                    stored_enc = np.array(sdata["encoding"])
                    dist = face_recognition.face_distance(
                        [stored_enc], captured_enc)[0]
                    if dist < best_distance:
                        best_distance = dist
                        best_id   = sid
                        best_name = sdata.get("name", "?")

                threshold = self.face_thresh.get()
                result["face_distance"] = float(best_distance)

                if best_distance <= threshold:
                    result["face_status"]  = "MATCH"
                    result["student_name"] = best_name
                    result["student_id"]   = best_id
                else:
                    result["status"] = "REJECTED"
                    result["face_status"] = "NO_MATCH"
                    result["reason"] = (
                        f"Face not recognised — closest match is "
                        f"{best_name} (distance {best_distance:.3f}, "
                        f"threshold {threshold:.2f})")
                    self.root.after(0, self._show_result, result)
                    return
            else:
                # Fallback: no face_recognition → read ID from sheet
                result["face_status"]   = "SKIPPED"
                result["face_distance"] = None
                claimed_id, id_problems = read_id(gray, coords, ft, am)
                result["id_raw"]      = claimed_id
                result["id_problems"] = id_problems
                if "?" in claimed_id:
                    result["status"]  = "REJECTED"
                    result["reason"]  = "ID unreadable — please re-scan."
                    result["details"] = id_problems
                    self.root.after(0, self._show_result, result)
                    return
                student = database.get(claimed_id)
                if student is None:
                    result["status"] = "REJECTED"
                    result["reason"] = f"ID {claimed_id} not in database."
                    self.root.after(0, self._show_result, result)
                    return
                result["student_name"] = student["name"]
                result["student_id"]   = claimed_id

            # ---- Also read bubble-sheet ID for cross-reference ----
            try:
                sheet_id, id_problems = read_id(gray, coords, ft, am)
                result["id_raw"]      = sheet_id
                result["id_problems"] = id_problems
            except Exception:
                result["id_raw"] = "(unreadable)"

            # ---- Read & grade the answers ----
            answers, ans_problems = read_answers(gray, coords, ft, am)
            correct, total, breakdown = grade(answers, answer_key)
            result["status"]       = "VERIFIED"
            result["correct"]      = correct
            result["total"]        = total
            result["breakdown"]    = breakdown
            result["ans_problems"] = ans_problems
        except Exception as exc:
            result["status"] = "ERROR"
            result["reason"] = str(exc)
        self.root.after(0, self._show_result, result)

    @staticmethod
    def _load_json(path):
        with open(path, "r") as f:
            return json.load(f)

    # ----------------------------------------------------------
    def _clear_results(self):
        for w in self.results_frame.winfo_children():
            w.destroy()

    def _show_result(self, result: dict):
        self.stage = STAGE_RESULT
        self._refresh_stage_strip()
        self.btn_new.configure(state=tk.NORMAL)
        self.btn_retake.configure(state=tk.NORMAL)
        self._clear_results()
        rf     = self.results_frame
        status = result.get("status", "ERROR")
        if status == "VERIFIED":
            banner_bg = GREEN;  banner_fg = "#051a10"; icon = "VERIFIED"
        elif status == "REJECTED":
            banner_bg = RED;    banner_fg = "white";   icon = "REJECTED"
        else:
            banner_bg = YELLOW; banner_fg = "#1a1000"; icon = "ERROR"
        tk.Label(rf, text=icon, font=FONT_BIG, bg=banner_bg, fg=banner_fg,
                 pady=8, padx=12).pack(fill="x", pady=(0, 6))

        if status == "VERIFIED":
            name    = result.get("student_name", "?")
            sid     = result.get("student_id", "?")
            correct = result.get("correct", 0)
            total   = result.get("total", 40)
            pct     = correct / total * 100 if total else 0
            tk.Label(rf, text=f"{name}  ({sid})",
                     font=("Segoe UI", 11, "bold"),
                     bg=BG, fg=TEXT).pack(pady=(0, 2))
            fd = result.get("face_distance")
            if fd is not None:
                face_col = GREEN if fd <= self.face_thresh.get() else RED
                tk.Label(rf, text=f"Face distance: {fd:.3f}",
                         font=FONT_SM, bg=BG, fg=face_col).pack()
            else:
                tk.Label(rf,
                         text="Face verification skipped (dlib not installed)",
                         font=FONT_SM, bg=BG, fg=YELLOW).pack()
            sf2 = tk.Frame(rf, bg=CARD, pady=8)
            sf2.pack(fill="x", pady=6)
            tk.Label(sf2, text=f"Score: {correct} / {total}",
                     font=("Segoe UI", 14, "bold"), bg=CARD, fg=TEXT).pack()
            tk.Label(sf2, text=f"{pct:.1f}%", font=("Segoe UI", 11),
                     bg=CARD, fg=(GREEN if pct >= 60 else RED)).pack()
            bar_c = tk.Canvas(sf2, height=12, bg="#181b28",
                              highlightthickness=0, bd=0)
            bar_c.pack(fill="x", padx=16, pady=(4, 0))
            bar_c.update_idletasks()
            bw = bar_c.winfo_width() or 240
            fill_w = int(bw * pct / 100)
            bar_c.create_rectangle(0, 0, fill_w, 12,
                fill=(GREEN if pct >= 60 else RED), outline="")
            ans_problems = result.get("ans_problems", [])
            if ans_problems:
                tk.Label(rf, text=f"{len(ans_problems)} reading issue(s)",
                         font=FONT_SM, bg=BG, fg=YELLOW).pack(pady=(4, 0))
            self._build_breakdown_table(rf, result.get("breakdown", {}))
        else:
            reason  = result.get("reason", "Unknown error")
            details = result.get("details", [])
            tk.Label(rf, text=reason, font=FONT_LBL, bg=BG, fg=TEXT,
                     wraplength=290, justify="center").pack(pady=8, padx=10)
            if details:
                tk.Label(rf, text="\n".join(details), font=FONT_SM, bg=BG,
                         fg=MUTED, wraplength=285,
                         justify="left").pack(pady=4, padx=10)
        id_raw = result.get("id_raw")
        if id_raw:
            tk.Label(rf, text=f"ID read from sheet: {id_raw}",
                     font=FONT_SM, bg=BG, fg=MUTED).pack(pady=(8, 0))
        self._set_status("Done! Click New Student to scan next.", TEXT)

    def _build_breakdown_table(self, parent, breakdown: dict):
        if not breakdown:
            return
        container = tk.Frame(parent, bg=BG)
        container.pack(fill="both", expand=True, pady=(6, 0))
        canvas = tk.Canvas(container, bg=BG, highlightthickness=0, bd=0)
        sb     = tk.Scrollbar(container, orient="vertical",
                              command=canvas.yview)
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(canvas, bg=BG)
        canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>",
                   lambda e: canvas.configure(
                       scrollregion=canvas.bbox("all")))
        for col, hdr in enumerate(["Q", "Given", "Correct", ""]):
            tk.Label(inner, text=hdr, font=("Segoe UI", 8, "bold"),
                     bg=BG, fg=MUTED, padx=6, pady=2
                     ).grid(row=0, column=col, sticky="w")
        for row_i, (q, info) in enumerate(
                sorted(breakdown.items()), start=1):
            given   = info.get("given") or "--"
            correct = info.get("correct", "?")
            ok      = info.get("ok", False)
            row_bg  = "#1e2235" if row_i % 2 == 0 else BG
            tick    = "OK" if ok else "X"
            tick_c  = GREEN if ok else RED
            tk.Label(inner, text=str(q),  font=FONT_SM, bg=row_bg,
                     fg=TEXT,   padx=6,
                     pady=2).grid(row=row_i, column=0, sticky="w")
            tk.Label(inner, text=given,   font=FONT_SM, bg=row_bg,
                     fg=TEXT,   padx=6
                     ).grid(row=row_i, column=1, sticky="w")
            tk.Label(inner, text=correct, font=FONT_SM, bg=row_bg,
                     fg=MUTED,  padx=6
                     ).grid(row=row_i, column=2, sticky="w")
            tk.Label(inner, text=tick,    font=FONT_SM, bg=row_bg,
                     fg=tick_c, padx=6
                     ).grid(row=row_i, column=3, sticky="w")

    # ----------------------------------------------------------
    def _set_thumb(self, slot, cv_img):
        pil   = cv2_to_pil(cv_img)
        imgtk = ImageTk.PhotoImage(pil)
        lbl   = getattr(self, f"{slot}_thumb_label", None)
        if lbl:
            lbl.configure(image=imgtk, text="")
            lbl.imgtk = imgtk

    def _clear_thumb(self, slot):
        lbl = getattr(self, f"{slot}_thumb_label", None)
        if lbl:
            lbl.configure(image="", text="--")
            lbl.imgtk = None

    def _set_status(self, text, color=TEXT):
        self.status_var.set(text)
        self.status_lbl.configure(fg=color)

    # ============================================================
    # REGISTER TAB
    # ============================================================
    def _build_register_tab(self):
        tab = self.register_tab
        tk.Label(tab, text="Register a New Student",
                 font=FONT_BIG, bg=BG, fg=TEXT).pack(pady=(24, 4))
        tk.Label(tab,
                 text=("Enroll a student by linking their 8-digit ID to"
                       " a face photo.\n"
                       "Use a clear, front-facing, well-lit photo."),
                 font=FONT_LBL, bg=BG, fg=MUTED).pack()
        card = tk.Frame(tab, bg=CARD, padx=24, pady=20)
        card.pack(pady=20, ipadx=10)
        self.reg_photo_var = tk.StringVar()
        self.reg_id_var    = tk.StringVar()
        self.reg_name_var  = tk.StringVar()

        def make_row(lbl_text, inner_fn):
            f = tk.Frame(card, bg=CARD)
            f.pack(fill="x", padx=20, pady=8)
            tk.Label(f, text=lbl_text, font=FONT_LBL, bg=CARD, fg=MUTED,
                     width=14, anchor="w").pack(side="left")
            inner_fn(f)

        def photo_inner(parent):
            tk.Entry(parent, textvariable=self.reg_photo_var,
                     font=FONT_LBL, bg=BG2, fg=TEXT,
                     insertbackground=TEXT, width=32,
                     relief="flat", bd=4).pack(side="left", padx=(0, 6))
            tk.Button(parent, text="Browse...", font=FONT_SM,
                      bg=ACCENT, fg="white", bd=0, padx=8, pady=4,
                      cursor="hand2", relief="flat",
                      command=self._browse_reg_photo).pack(side="left")

        def entry_inner(parent, var):
            tk.Entry(parent, textvariable=var, font=FONT_LBL,
                     bg=BG2, fg=TEXT, insertbackground=TEXT,
                     width=38, relief="flat", bd=4).pack(side="left")

        make_row("Face photo:",  photo_inner)
        make_row("8-digit ID:",  lambda p: entry_inner(p, self.reg_id_var))
        make_row("Full name:",   lambda p: entry_inner(p, self.reg_name_var))

        self.reg_status = tk.Label(card, text="", font=FONT_LBL,
                                   bg=CARD, fg=MUTED)
        self.reg_status.pack(pady=(8, 0))
        tk.Button(card, text="  Register Student  ",
                  font=FONT_MED, bg=GREEN, fg="#051a10",
                  activebackground="#2eb87a", bd=0, padx=20, pady=10,
                  cursor="hand2", relief="flat",
                  command=self._do_register).pack(pady=(12, 0))

    def _browse_reg_photo(self):
        path = filedialog.askopenfilename(
            title="Select face photo",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"),
                       ("All", "*.*")])
        if path:
            self.reg_photo_var.set(path)

    def _do_register(self):
        photo = self.reg_photo_var.get().strip()
        code  = self.reg_id_var.get().strip()
        name  = self.reg_name_var.get().strip()
        if not photo or not code or not name:
            self.reg_status.configure(text="Fill all fields.", fg=YELLOW)
            return
        if not (code.isdigit() and len(code) == 8):
            self.reg_status.configure(
                text="ID must be exactly 8 digits.", fg=RED)
            return
        if not os.path.exists(photo):
            self.reg_status.configure(text="Photo file not found.", fg=RED)
            return
        if not FACE_RECOGNITION_AVAILABLE:
            self.reg_status.configure(
                text="face_recognition not installed.", fg=RED)
            return
        self.reg_status.configure(
            text="Computing face encoding...", fg=ACCENT)
        self.root.update_idletasks()

        def do():
            try:
                import face_recognition
                image     = face_recognition.load_image_file(photo)
                encodings = face_recognition.face_encodings(image)
                if not encodings:
                    self.root.after(0, lambda: self.reg_status.configure(
                        text="No face detected in photo.", fg=RED))
                    return
                encoding = encodings[0].tolist()
                db_path = self.db_path.get()
                db = {}
                if os.path.exists(db_path):
                    with open(db_path) as f:
                        db = json.load(f)
                existing = code in db
                db[code] = {"name": name, "encoding": encoding}
                with open(db_path, "w") as f:
                    json.dump(db, f, indent=2)
                msg = (f"Updated {code}." if existing
                       else f"Registered {name} ({code}).")
                msg += f"  DB: {len(db)} student(s)."
                self.root.after(
                    0, lambda m=msg: self.reg_status.configure(
                        text=m, fg=GREEN))
            except Exception as exc:
                err = str(exc)
                self.root.after(
                    0, lambda e=err: self.reg_status.configure(
                        text=e, fg=RED))

        threading.Thread(target=do, daemon=True).start()

    # ============================================================
    # SETTINGS TAB
    # ============================================================
    def _build_settings_tab(self):
        tab = self.settings_tab
        tk.Label(tab, text="Settings", font=FONT_BIG,
                 bg=BG, fg=TEXT).pack(pady=(24, 4))
        tk.Label(tab, text="Changes take effect immediately.",
                 font=FONT_LBL, bg=BG, fg=MUTED).pack()
        sf = tk.Frame(tab, bg=BG)
        sf.pack(fill="both", expand=True, pady=10)

        def section(title):
            tk.Label(sf, text=title, font=FONT_MED, bg=BG, fg=ACCENT,
                     anchor="w").pack(fill="x", padx=20, pady=(14, 2))
            tk.Frame(sf, bg=ACCENT, height=1).pack(fill="x", padx=20)

        def file_row(label, var):
            f = tk.Frame(sf, bg=CARD, padx=12, pady=6)
            f.pack(fill="x", padx=20, pady=3)
            tk.Label(f, text=label, font=FONT_LBL, bg=CARD, fg=MUTED,
                     width=22, anchor="w").pack(side="left")
            tk.Entry(f, textvariable=var, font=FONT_SM, bg=BG2, fg=TEXT,
                     insertbackground=TEXT, width=36,
                     relief="flat", bd=4).pack(side="left", padx=(0, 6))
            tk.Button(f, text="Browse...", font=FONT_SM,
                      bg=ACCENT, fg="white", bd=0, padx=6, pady=3,
                      cursor="hand2", relief="flat",
                      command=lambda v=var: v.set(
                          filedialog.askopenfilename(
                              filetypes=[("JSON", "*.json"),
                                         ("All", "*.*")]
                          ) or v.get()
                      )).pack(side="left")

        def slider_row(label, var, from_, to,
                       resolution=1, is_float=False):
            f = tk.Frame(sf, bg=CARD, padx=12, pady=8)
            f.pack(fill="x", padx=20, pady=3)
            tk.Label(f, text=label, font=FONT_LBL, bg=CARD, fg=MUTED,
                     width=26, anchor="w").pack(side="left")
            val_lbl = tk.Label(
                f,
                text=(f"{var.get():.2f}" if is_float
                      else str(var.get())),
                font=("Courier New", 10), bg=CARD, fg=TEXT, width=6)
            val_lbl.pack(side="right")

            def on_slide(v, lbl=val_lbl, fl=is_float):
                lbl.configure(
                    text=f"{float(v):.2f}" if fl
                    else str(int(float(v))))

            tk.Scale(f, variable=var, from_=from_, to=to,
                     orient="horizontal", resolution=resolution,
                     bg=CARD, fg=TEXT, troughcolor=BG2,
                     highlightthickness=0, bd=0,
                     activebackground=ACCENT, sliderrelief="flat",
                     command=on_slide, showvalue=False
                     ).pack(side="left", fill="x", expand=True, padx=8)

        section("File Paths")
        file_row("Bubble coords JSON:", self.coords_path)
        file_row("Student database JSON:", self.db_path)
        file_row("Answer key JSON:", self.key_path)

        section("Camera")
        slider_row("Stability frames required:", self.stable_req, 2, 30)

        section("Bubble Reading  (tune to your pen/lighting)")
        tk.Label(sf,
                 text=("Fill threshold: lower = must be darker to count"
                       " as filled  (default 150)"),
                 font=FONT_SM, bg=BG, fg=MUTED,
                 anchor="w").pack(fill="x", padx=20, pady=(4, 0))
        slider_row("Fill threshold (0-255):", self.fill_thresh, 50, 230)
        tk.Label(sf,
                 text=("Ambiguity margin: min gap between top two"
                       " candidates  (default 12)"),
                 font=FONT_SM, bg=BG, fg=MUTED,
                 anchor="w").pack(fill="x", padx=20, pady=(4, 0))
        slider_row("Ambiguity margin:", self.amb_margin, 1, 60)

        section("Face Verification")
        tk.Label(sf,
                 text=("Distance threshold: lower = stricter"
                       " matching  (default 0.6)"),
                 font=FONT_SM, bg=BG, fg=MUTED,
                 anchor="w").pack(fill="x", padx=20, pady=(4, 0))
        slider_row("Face match threshold:", self.face_thresh,
                   0.3, 0.9, resolution=0.01, is_float=True)

        if not FACE_RECOGNITION_AVAILABLE:
            tk.Label(sf,
                     text=("face_recognition / dlib not installed.\n"
                           "Install:  conda install -c conda-forge dlib"
                           "\n          pip install face_recognition"),
                     font=FONT_SM, bg=BG, fg=YELLOW,
                     justify="left").pack(fill="x", padx=20, pady=12)


# ============================================================
# Entry point
# ============================================================
if __name__ == "__main__":
    root = tk.Tk()
    app  = ExamScannerApp(root)
    root.mainloop()
