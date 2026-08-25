"""
Exam Scanner - Processing Pipeline
===================================
Takes:
  - a warped bubble-sheet photo (from app.py's paper_warped_XXXX.jpg)
  - a face photo (from app.py's face_XXXX.jpg)
  - bubble_coords.json (from generate_template.py)
  - database.json (registered students: code -> name + face encoding)
  - answer_key.json (correct answers: question number -> letter)

Does:
  1. Reads the 8-digit ID off the bubble sheet
  2. Looks up that ID in the database
  3. Compares the captured face against the stored face encoding for that ID
  4. If it's a match, reads the 40 answers and grades against the answer key

Requires: pip install opencv-python numpy face_recognition
"""

import json
import sys
import cv2
import numpy as np

FILL_THRESHOLD = 150   # mean grayscale intensity below this = "probably filled"
                        # (0 = pure black, 255 = pure white) - tune against your
                        # actual pen/pencil darkness and lighting
AMBIGUITY_MARGIN = 12   # min gap between best and 2nd-best candidate darkness;
                         # below this, treat as an unclear/double mark
FACE_MATCH_THRESHOLD = 0.6  # face_recognition's typical distance cutoff


# ==========================================================
# Bubble reading
# ==========================================================
def sample_group_darkness(gray, group_coords, radius=9):
    """
    For a group of bubbles (e.g. one ID digit column, or one question's
    A-D choices), returns {label: mean_intensity} - lower value = darker
    = more likely filled in.
    """
    darkness = {}
    for label, (x, y) in group_coords.items():
        mask = np.zeros(gray.shape, dtype=np.uint8)
        # shrink radius slightly so we sample inside the circle's outline,
        # not the printed ring itself
        cv2.circle(mask, (int(x), int(y)), max(radius - 2, 3), 255, -1)
        mean_val = cv2.mean(gray, mask=mask)[0]
        darkness[label] = mean_val
    return darkness


def pick_filled(darkness_dict):
    """
    Given {label: mean_intensity}, decides which one (if any) is filled.
    Returns (label_or_None_or_"AMBIGUOUS", darkness_dict).
    """
    ranked = sorted(darkness_dict.items(), key=lambda kv: kv[1])
    best_label, best_val = ranked[0]
    second_val = ranked[1][1] if len(ranked) > 1 else 255

    if best_val > FILL_THRESHOLD:
        return None, darkness_dict          # nothing dark enough - left blank
    if (second_val - best_val) < AMBIGUITY_MARGIN:
        return "AMBIGUOUS", darkness_dict    # two marks too close to call
    return best_label, darkness_dict


def read_id(gray, coords, n_digits=8):
    digits = []
    problems = []
    for i in range(n_digits):
        group = coords["id_bubbles"][str(i)]
        darkness = sample_group_darkness(gray, group)
        result, _ = pick_filled(darkness)
        if result is None:
            problems.append(f"digit {i + 1}: no mark detected")
            digits.append("?")
        elif result == "AMBIGUOUS":
            problems.append(f"digit {i + 1}: multiple/unclear marks")
            digits.append("?")
        else:
            digits.append(result)
    return "".join(digits), problems


def read_answers(gray, coords, n_questions=40):
    answers = {}
    problems = []
    for q in range(1, n_questions + 1):
        group = coords["question_bubbles"][str(q)]
        darkness = sample_group_darkness(gray, group)
        result, _ = pick_filled(darkness)
        if result is None:
            answers[q] = None
            problems.append(f"Q{q}: left blank")
        elif result == "AMBIGUOUS":
            answers[q] = None
            problems.append(f"Q{q}: multiple/unclear marks")
        else:
            answers[q] = result
    return answers, problems


# ==========================================================
# Grading
# ==========================================================
def grade(answers, answer_key):
    total = len(answer_key)
    correct = 0
    breakdown = {}
    for q_str, correct_choice in answer_key.items():
        q = int(q_str)
        given = answers.get(q)
        is_correct = (given == correct_choice)
        correct += int(is_correct)
        breakdown[q] = {
            "given": given,
            "correct": correct_choice,
            "is_correct": is_correct,
        }
    return correct, total, breakdown


# ==========================================================
# Face verification
# ==========================================================
def get_face_encoding(image_path):
    """
    Returns a 128-d face encoding for the single largest/first face found
    in the image, or None if no face was detected.
    """
    import face_recognition  # imported lazily so bubble-reading logic
                              # can be tested/used without dlib installed
    image = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(image)
    if not encodings:
        return None
    return encodings[0]


def verify_face(captured_encoding, stored_encoding, threshold=FACE_MATCH_THRESHOLD):
    import face_recognition
    distance = face_recognition.face_distance(
        [np.array(stored_encoding)], np.array(captured_encoding)
    )[0]
    return bool(distance <= threshold), float(distance)


# ==========================================================
# Database
# ==========================================================
def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


# ==========================================================
# Main pipeline
# ==========================================================
def run_pipeline(face_photo_path, paper_warped_path, coords_path,
                  database_path, answer_key_path):
    coords = load_json(coords_path)
    database = load_json(database_path)
    answer_key = load_json(answer_key_path)

    warped = cv2.imread(paper_warped_path)
    if warped is None:
        print(f"Could not read paper image: {paper_warped_path}")
        return
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

    # ---- Step 1: read the claimed ID off the sheet ----
    claimed_id, id_problems = read_id(gray, coords)
    print(f"Claimed ID read from sheet: {claimed_id}")
    if id_problems:
        print("  ID read issues:")
        for p in id_problems:
            print(f"    - {p}")

    if "?" in claimed_id:
        print("Cannot proceed - ID code unreadable. Re-scan the paper.")
        return

    # ---- Step 2: look up that ID in the database ----
    student = database.get(claimed_id)
    if student is None:
        print(f"REJECTED: ID {claimed_id} not found in database.")
        return
    print(f"ID matches registered student: {student['name']}")

    # ---- Step 3: verify the face photo against the stored encoding ----
    captured_encoding = get_face_encoding(face_photo_path)
    if captured_encoding is None:
        print("REJECTED: no face detected in captured face photo.")
        return

    is_match, distance = verify_face(captured_encoding, student["encoding"])
    print(f"Face match distance: {distance:.3f} (threshold {FACE_MATCH_THRESHOLD})")

    if not is_match:
        print(f"REJECTED: face does not match registered student {student['name']}.")
        return

    print(f"VERIFIED: face matches {student['name']} for ID {claimed_id}.")

    # ---- Step 4: read + grade the answers ----
    answers, answer_problems = read_answers(gray, coords)
    if answer_problems:
        print("Answer read issues:")
        for p in answer_problems:
            print(f"  - {p}")

    correct, total, breakdown = grade(answers, answer_key)
    print(f"\nSCORE for {student['name']} ({claimed_id}): {correct}/{total}")

    return {
        "student": student["name"],
        "id": claimed_id,
        "score": correct,
        "total": total,
        "breakdown": breakdown,
    }


if __name__ == "__main__":
    if len(sys.argv) != 6:
        print("Usage: python process.py <face.jpg> <paper_warped.jpg> "
              "<bubble_coords.json> <database.json> <answer_key.json>")
        sys.exit(1)
    run_pipeline(*sys.argv[1:6])
