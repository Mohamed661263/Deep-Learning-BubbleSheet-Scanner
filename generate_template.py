"""
Generates the print-ready bubble sheet template AND the exact pixel
coordinates of every bubble on it (saved to bubble_coords.json).

The canvas size (800x1000) matches WARP_W/WARP_H in app.py's perspective
warp, so once a captured paper photo is warped, its pixel coordinates
line up directly with this template - no separate calibration needed.

Run once to produce:
    template.png          <- print this, photocopy it, hand it out
    bubble_coords.json    <- used by process.py to know where to look

Requires: pip install opencv-python numpy
"""

import json
import cv2
import numpy as np

CANVAS_W, CANVAS_H = 800, 1000
BUBBLE_RADIUS = 9

N_ID_DIGITS = 8
N_QUESTIONS = 40
CHOICES = ["A", "B", "C", "D"]
N_COLUMNS = 4          # question columns (10 questions per column)
Q_PER_COLUMN = N_QUESTIONS // N_COLUMNS


def build_template():
    img = np.full((CANVAS_H, CANVAS_W, 3), 255, dtype=np.uint8)
    coords = {"id_bubbles": {}, "question_bubbles": {}}

    # ---------------- Header ----------------
    cv2.putText(img, "EXAM ANSWER SHEET", (230, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.putText(img, "Student ID", (60, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)

    # ---------------- ID bubble grid ----------------
    # 8 columns (one per digit position), 10 rows (digit value 0-9)
    id_x_positions = np.linspace(160, 640, N_ID_DIGITS)
    id_y_positions = np.linspace(100, 250, 10)

    for digit_idx, cx in enumerate(id_x_positions):
        cx = int(cx)
        cv2.putText(img, str(digit_idx + 1), (cx - 5, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        coords["id_bubbles"][str(digit_idx)] = {}
        for digit_val, cy in enumerate(id_y_positions):
            cy = int(cy)
            cv2.circle(img, (cx, cy), BUBBLE_RADIUS, (0, 0, 0), 1)
            cv2.putText(img, str(digit_val), (cx - 4, cy + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1)
            coords["id_bubbles"][str(digit_idx)][str(digit_val)] = [cx, cy]

    # ---------------- Question grid ----------------
    cv2.line(img, (30, 275), (770, 275), (0, 0, 0), 1)
    cv2.putText(img, "Answers", (60, 300),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)

    col_x_starts = [60, 260, 460, 660]
    row_y_positions = np.linspace(340, 960, Q_PER_COLUMN)
    choice_x_offsets = [40, 70, 100, 130]  # relative to col_x_start, per choice

    q_num = 1
    for col in range(N_COLUMNS):
        col_x = col_x_starts[col]
        for row_y in row_y_positions:
            row_y = int(row_y)
            cv2.putText(img, f"{q_num:>2}", (col_x - 25, row_y + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

            coords["question_bubbles"][str(q_num)] = {}
            for choice, x_off in zip(CHOICES, choice_x_offsets):
                cx = col_x + x_off
                cv2.circle(img, (cx, row_y), BUBBLE_RADIUS, (0, 0, 0), 1)
                cv2.putText(img, choice, (cx - 4, row_y - 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1)
                coords["question_bubbles"][str(q_num)][choice] = [cx, row_y]

            q_num += 1

    # ---------------- Corner registration marks ----------------
    # Small filled squares in the corners - not strictly required since
    # app.py's paper-quad detector already finds the sheet's outer edge,
    # but they help you visually confirm the print/warp alignment.
    for (x, y) in [(15, 15), (CANVAS_W - 15, 15), (15, CANVAS_H - 15), (CANVAS_W - 15, CANVAS_H - 15)]:
        cv2.rectangle(img, (x - 8, y - 8), (x + 8, y + 8), (0, 0, 0), -1)

    return img, coords


if __name__ == "__main__":
    template_img, bubble_coords = build_template()
    cv2.imwrite("template.png", template_img)
    with open("bubble_coords.json", "w") as f:
        json.dump(bubble_coords, f, indent=2)
    print("Saved template.png and bubble_coords.json")
