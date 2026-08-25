"""
Exam Scanner - Capture App
===========================
Two-step capture flow:
  1. Capture a face photo (with live Haar cascade preview)
  2. Capture a paper photo (with live paper-contour detection preview)

Saves three files to ./captures/:
  - face.jpg          raw face capture
  - paper_raw.jpg      raw paper capture (as seen by camera)
  - paper_warped.jpg   perspective-corrected, flattened paper image

Run with:
    python app.py

Requires:
    pip install opencv-python pillow numpy
"""

import os
import time
import tkinter as tk
from tkinter import messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

# ==========================================================
# Config
# ==========================================================
CAPTURE_DIR = "captures"
CAM_INDEX = 0
FRAME_W, FRAME_H = 800, 600
WARP_W, WARP_H = 800, 1000          # output size of flattened paper - match your
                                     # actual bubble-sheet aspect ratio
STABLE_FRAMES_REQUIRED = 8          # how many consecutive similar frames before
                                     # we consider a detection "ready to capture"

os.makedirs(CAPTURE_DIR, exist_ok=True)

# ==========================================================
# Detection helpers (from the live-detection version)
# ==========================================================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def find_paper(contours, frame_area):
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 0.08 * frame_area:
            continue
        peri = cv2.arcLength(contour, True)
        for eps_mult in (0.02, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(contour, eps_mult * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                x, y, w, h = cv2.boundingRect(approx)
                extent = area / float(w * h)
                if extent > 0.75:
                    candidates.append((area, approx))
                    break
    if not candidates:
        return None
    candidates.sort(key=lambda c: c[0], reverse=True)
    return candidates[0][1]


def order_points(pts):
    """Order 4 unordered points as TL, TR, BR, BL for a consistent warp."""
    pts = pts.reshape(4, 2)
    ordered = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    ordered[0] = pts[np.argmin(s)]
    ordered[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    ordered[1] = pts[np.argmin(diff)]
    ordered[3] = pts[np.argmax(diff)]
    return ordered


def warp_paper(frame, paper_pts, out_w=WARP_W, out_h=WARP_H):
    rect = order_points(paper_pts)
    dst = np.array([
        [0, 0],
        [out_w - 1, 0],
        [out_w - 1, out_h - 1],
        [0, out_h - 1]
    ], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(frame, M, (out_w, out_h))


def detect_paper_quad(frame):
    """Runs the brightness-segmentation paper detector on one frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((9, 9), np.uint8)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    return find_paper(contours, frame.shape[0] * frame.shape[1])


# ==========================================================
# Main App
# ==========================================================
class ScannerApp:
    STAGE_FACE = "face"
    STAGE_PAPER = "paper"
    STAGE_DONE = "done"

    def __init__(self, root):
        self.root = root
        self.root.title("Exam Scanner - Capture")

        self.cap = cv2.VideoCapture(CAM_INDEX)
        if not self.cap.isOpened():
            messagebox.showerror("Camera error", "Couldn't open camera.")
            root.destroy()
            return

        self.stage = self.STAGE_FACE
        self.stable_count = 0
        self.last_metric = None
        self.face_img = None
        self.paper_raw_img = None
        self.paper_warped_img = None

        # ---- UI layout ----
        self.video_label = tk.Label(root)
        self.video_label.pack(padx=10, pady=10)

        self.status_label = tk.Label(
            root, text="", font=("Helvetica", 13), fg="#1a1a1a"
        )
        self.status_label.pack(pady=(0, 5))

        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=(0, 10))

        self.capture_btn = tk.Button(
            btn_frame, text="Capture Face", font=("Helvetica", 12),
            width=16, command=self.on_capture_clicked
        )
        self.capture_btn.grid(row=0, column=0, padx=5)

        self.retake_btn = tk.Button(
            btn_frame, text="Retake", font=("Helvetica", 12),
            width=10, command=self.on_retake_clicked, state=tk.DISABLED
        )
        self.retake_btn.grid(row=0, column=1, padx=5)

        self.finish_btn = tk.Button(
            btn_frame, text="Finish & Save", font=("Helvetica", 12),
            width=14, command=self.on_finish_clicked, state=tk.DISABLED
        )
        self.finish_btn.grid(row=0, column=2, padx=5)

        self.update_frame()

    # ------------------------------------------------------
    def set_status(self, text, color="#1a1a1a"):
        self.status_label.config(text=text, fg=color)

    # ------------------------------------------------------
    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.resize(frame, (FRAME_W, FRAME_H))
            display = frame.copy()

            if self.stage == self.STAGE_FACE:
                self.process_face_stage(frame, display)
            elif self.stage == self.STAGE_PAPER:
                self.process_paper_stage(frame, display)
            else:
                cv2.putText(display, "Capture complete", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)

            # Convert BGR (OpenCV) -> RGB (PIL/Tkinter)
            rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            imgtk = ImageTk.PhotoImage(image=Image.fromarray(rgb))
            self.video_label.imgtk = imgtk  # keep a reference, or it gets GC'd
            self.video_label.configure(image=imgtk)

        self.root.after(15, self.update_frame)

    # ------------------------------------------------------
    def process_face_stage(self, frame, display):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(120, 120))

        if len(faces) == 1:
            x, y, w, h = faces[0]
            cv2.rectangle(display, (x, y), (x + w, y + h), (255, 0, 0), 2)

            # Track stability by how much the box position/size changes
            metric = (x, y, w, h)
            if self.last_metric is not None:
                prev = self.last_metric
                shift = sum(abs(a - b) for a, b in zip(metric, prev))
                self.stable_count = self.stable_count + 1 if shift < 15 else 0
            self.last_metric = metric

            if self.stable_count >= STABLE_FRAMES_REQUIRED:
                self.set_status("Face steady - ready to capture!", "#0a7a0a")
            else:
                self.set_status(
                    f"Hold still... {self.stable_count}/{STABLE_FRAMES_REQUIRED}",
                    "#c07000"
                )
        elif len(faces) == 0:
            self.stable_count = 0
            self.last_metric = None
            self.set_status("No face detected - face the camera", "#a00000")
        else:
            self.stable_count = 0
            self.last_metric = None
            self.set_status("Multiple faces detected - only one person, please", "#a00000")

    # ------------------------------------------------------
    def process_paper_stage(self, frame, display):
        quad = detect_paper_quad(frame)

        if quad is not None:
            cv2.drawContours(display, [quad], -1, (0, 255, 0), 3)
            area = cv2.contourArea(quad)

            if self.last_metric is not None:
                prev_area = self.last_metric
                similar = abs(area - prev_area) / max(prev_area, 1) < 0.05
                self.stable_count = self.stable_count + 1 if similar else 0
            self.last_metric = area

            if self.stable_count >= STABLE_FRAMES_REQUIRED:
                self.set_status("Paper steady - ready to capture!", "#0a7a0a")
            else:
                self.set_status(
                    f"Hold paper steady... {self.stable_count}/{STABLE_FRAMES_REQUIRED}",
                    "#c07000"
                )
        else:
            self.stable_count = 0
            self.last_metric = None
            self.set_status("No paper detected - show the full sheet, flat", "#a00000")

    # ------------------------------------------------------
    def on_capture_clicked(self):
        ret, frame = self.cap.read()
        if not ret:
            return
        frame = cv2.resize(frame, (FRAME_W, FRAME_H))

        if self.stage == self.STAGE_FACE:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(120, 120))
            if len(faces) != 1:
                messagebox.showwarning(
                    "Capture failed",
                    "Need exactly one face clearly visible to capture."
                )
                return
            self.face_img = frame.copy()
            self.set_status("Face captured! Now show the paper.", "#0a7a0a")
            self.stage = self.STAGE_PAPER
            self.stable_count = 0
            self.last_metric = None
            self.capture_btn.config(text="Capture Paper")
            self.retake_btn.config(state=tk.NORMAL)

        elif self.stage == self.STAGE_PAPER:
            quad = detect_paper_quad(frame)
            if quad is None:
                messagebox.showwarning(
                    "Capture failed",
                    "No paper detected clearly. Hold it flat and steady, then try again."
                )
                return
            self.paper_raw_img = frame.copy()
            self.paper_warped_img = warp_paper(frame, quad)
            self.set_status("Paper captured! Review and press Finish & Save.", "#0a7a0a")
            self.capture_btn.config(state=tk.DISABLED)
            self.finish_btn.config(state=tk.NORMAL)

    # ------------------------------------------------------
    def on_retake_clicked(self):
        if self.stage == self.STAGE_PAPER and self.paper_warped_img is None:
            # go back to redo face capture
            self.face_img = None
            self.stage = self.STAGE_FACE
            self.stable_count = 0
            self.last_metric = None
            self.capture_btn.config(text="Capture Face", state=tk.NORMAL)
            self.retake_btn.config(state=tk.DISABLED)
            self.finish_btn.config(state=tk.DISABLED)
            self.set_status("Retaking face photo.")
        else:
            # redo paper capture only
            self.paper_raw_img = None
            self.paper_warped_img = None
            self.capture_btn.config(state=tk.NORMAL)
            self.finish_btn.config(state=tk.DISABLED)
            self.set_status("Retaking paper photo.")

    # ------------------------------------------------------
    def on_finish_clicked(self):
        if self.face_img is None or self.paper_warped_img is None:
            messagebox.showwarning("Missing captures", "Capture both photos first.")
            return

        stamp = time.strftime("%Y%m%d_%H%M%S")
        face_path = os.path.join(CAPTURE_DIR, f"face_{stamp}.jpg")
        paper_raw_path = os.path.join(CAPTURE_DIR, f"paper_raw_{stamp}.jpg")
        paper_warp_path = os.path.join(CAPTURE_DIR, f"paper_warped_{stamp}.jpg")

        cv2.imwrite(face_path, self.face_img)
        cv2.imwrite(paper_raw_path, self.paper_raw_img)
        cv2.imwrite(paper_warp_path, self.paper_warped_img)

        messagebox.showinfo(
            "Saved",
            f"Saved:\n{face_path}\n{paper_raw_path}\n{paper_warp_path}"
        )
        self.set_status("Saved. You can close this window or capture another person.")

        # Reset for next person
        self.stage = self.STAGE_FACE
        self.stable_count = 0
        self.last_metric = None
        self.face_img = None
        self.paper_raw_img = None
        self.paper_warped_img = None
        self.capture_btn.config(text="Capture Face", state=tk.NORMAL)
        self.retake_btn.config(state=tk.DISABLED)
        self.finish_btn.config(state=tk.DISABLED)

    # ------------------------------------------------------
    def on_close(self):
        if self.cap.isOpened():
            self.cap.release()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = ScannerApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
