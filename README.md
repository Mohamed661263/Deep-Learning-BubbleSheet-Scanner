# Project: Face-Verified Bubble-Sheet Exam Scanner

## Goal
A Windows desktop app that:
1. Captures a photo of a student's face and a photo of their bubble-sheet exam paper.
2. Reads an 8-digit ID code off the paper's bubble grid.
3. Looks up that ID in a student database and verifies the captured face matches the
   face on record for that ID.
4. If verified, reads the 40 answer bubbles (4 choices each: A/B/C/D) and grades
   against an answer key.
5. Rejects/flags the attempt if the ID isn't found, the face doesn't match, or bubbles
   are unreadable/ambiguous.

## Tech stack
- Python 3
- OpenCV (`opencv-python`) - camera capture, contour detection, perspective warp, bubble
  darkness sampling
- Tkinter - desktop GUI for the capture app
- Pillow (`PIL`) - converts OpenCV frames to Tkinter-displayable images
- NumPy
- `face_recognition` (built on `dlib`) - pretrained ResNet-34-style CNN, 128-d face
  embeddings, ~99.38% LFW accuracy, no training required
- **Windows install note:** `dlib` needs a C++ compiler to build from source. Preferred
  path: `conda install -c conda-forge dlib` (prebuilt binary, no compiler needed), then
  `pip install face_recognition`. Fallback: install CMake + Visual Studio Build Tools
  ("Desktop development with C++" workload), then `pip install dlib face_recognition`.

## Files already built (working code, described below - continue from these)

### `app.py` - capture desktop app
- Opens a live camera preview in a Tkinter window.
- **Stage 1 (face):** Haar cascade (`haarcascade_frontalface_default.xml`) detects a
  face; tracks bounding-box stability across frames (position/size must stay within a
  small delta for 8 consecutive frames) before showing "ready to capture." Rejects
  capture if zero or more than one face is visible.
- **Stage 2 (paper):** paper is detected via Otsu brightness thresholding (not Canny -
  Canny picked up too much background clutter and hand edges) + morphological opening
  (erode removes thin finger-shaped protrusions, dilate restores paper shape) +
  `findContours` + `approxPolyDP` (tries multiple epsilon values: 0.02/0.03/0.04/0.05)
  filtered to convex 4-point quads with `extent > 0.75` (area / bounding-box area, to
  reject hand-distorted blobs). Same frame-to-frame area-stability check as faces.
- On paper capture: runs a 4-point perspective transform (`order_points` sorts corners
  by sum/diff of x+y so warp orientation is consistent frame to frame; `warpPerspective`
  to a fixed 800x1000 canvas) to produce a flattened, top-down image.
- "Finish & Save" writes three timestamped files to `./captures/`: `face_XXXX.jpg`,
  `paper_raw_XXXX.jpg`, `paper_warped_XXXX.jpg`.
- Has Retake button to redo either capture before finalizing.

### `generate_template.py` - bubble sheet template + coordinate generator
- Builds an 800x1000 canvas (matches `app.py`'s warp output size exactly, so
  coordinates line up with no separate calibration step).
- **ID grid:** 8 columns (digit positions) x 10 rows (digit values 0-9), evenly spaced.
- **Answer grid:** 40 questions in 4 columns of 10 rows each, 4 choice bubbles
  (A/B/C/D) per question.
- Corner registration squares (cosmetic/alignment aid).
- Outputs `template.png` (print this and hand out to students) and
  `bubble_coords.json` (exact pixel center of every bubble, keyed by digit
  position/value and question number/choice) - this JSON is the single source of
  truth used by `process.py`, so template and reader can never drift out of sync.

### `process.py` - verification + grading pipeline
- `sample_group_darkness()`: for a group of bubbles (one ID column, or one question's
  4 choices), masks a small circle at each bubble's coordinate and takes mean grayscale
  intensity - lower = darker = more likely filled.
- `pick_filled()`: picks the darkest bubble in a group as "filled" IF it's darker than
  `FILL_THRESHOLD` (currently 150) AND the gap to the second-darkest is at least
  `AMBIGUITY_MARGIN` (currently 12) - otherwise returns `None` (blank) or `"AMBIGUOUS"`
  (double/unclear mark). **Verified against a synthetically filled template - correctly
  decoded an 8-digit ID and specific answer choices, correctly flagged blanks.**
- `read_id()` / `read_answers()`: loop over `bubble_coords.json` groups using the above.
- `get_face_encoding()` / `verify_face()`: wraps `face_recognition.face_encodings()`
  and `face_recognition.face_distance()`, threshold `FACE_MATCH_THRESHOLD = 0.6`
  (library's typical cutoff).
- `run_pipeline()`: orchestrates the full sequence in order - read ID -> reject if
  unreadable -> look up in `database.json` -> reject if not found -> verify face ->
  reject if no match -> read answers -> grade against `answer_key.json` -> print score
  and per-question breakdown.
- CLI usage: `python process.py <face.jpg> <paper_warped.jpg> <bubble_coords.json>
  <database.json> <answer_key.json>`

### `register_student.py` - enrollment helper
- CLI: `python register_student.py <face_photo.jpg> <8-digit-code> "<Full Name>"`
- Computes a face encoding from a clean enrollment photo (doesn't need to be the same
  photo taken on exam day) and stores `{code: {name, encoding}}` in `database.json`.
  Encoding is converted `numpy array -> list` for JSON storage.

### `answer_key.example.json`
- Sample format: `{"1": "A", "2": "C", ...}` for all 40 questions.

## Config values that may need real-world tuning
- `FILL_THRESHOLD = 150` - darkness cutoff for "is this bubble filled." Depends on
  actual pen/pencil darkness and lighting when the paper is captured.
- `AMBIGUITY_MARGIN = 12` - min darkness gap between top two candidates before flagging
  ambiguous.
- `FACE_MATCH_THRESHOLD = 0.6` - face_recognition's standard cutoff, may need
  adjustment based on real photo quality/lighting consistency.
- `STABLE_FRAMES_REQUIRED = 8` in `app.py` - how many steady frames before capture is
  considered "ready."

## What's untested (needs real hardware - continue here)
- `app.py`'s live camera capture flow end-to-end (built/compiled but never run against
  a real webcam - this sandbox had no camera).
- `face_recognition`/`dlib` install and face-matching accuracy on Windows.
- Real-world bubble darkness thresholds (`FILL_THRESHOLD`/`AMBIGUITY_MARGIN`) against
  an actual printed-and-filled-by-hand sheet, since only synthetic (programmatically
  drawn) filled bubbles have been tested so far.
- Whether the paper capture's perspective warp holds up at various real-world angles/
  lighting conditions well enough for the fixed-coordinate bubble reader to line up
  correctly.

## Suggested next steps for the agent
1. Set up the Python environment on Windows (conda-forge dlib route recommended).
2. Run `generate_template.py`, print the template, fill one out by hand.
3. Run `app.py`, capture a real face + the filled paper, inspect `paper_warped_XXXX.jpg`
   for alignment quality.
4. Run `register_student.py` with a clean face photo to seed `database.json`.
5. Run `process.py` against the real captures and tune `FILL_THRESHOLD` /
   `AMBIGUITY_MARGIN` / `FACE_MATCH_THRESHOLD` based on actual results.
6. Consider wiring `app.py` and `process.py` together into one app (currently separate
   CLI steps) once the individual pieces are confirmed working end-to-end.
