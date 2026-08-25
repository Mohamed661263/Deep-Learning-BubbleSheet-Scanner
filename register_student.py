"""
Registers a student into database.json: stores their name, their 8-digit
ID code, and their face encoding (computed from a clear photo of them).

Usage:
    python register_student.py <face_photo.jpg> <8-digit-code> "<Full Name>"

Run this once per student ahead of time (e.g. during enrollment), using
a clean, well-lit face photo - it does not need to be the same photo
captured on exam day, just the same person.

Requires: pip install face_recognition
"""

import json
import os
import sys

DATABASE_PATH = "database.json"


def load_database():
    if os.path.exists(DATABASE_PATH):
        with open(DATABASE_PATH, "r") as f:
            return json.load(f)
    return {}


def save_database(db):
    with open(DATABASE_PATH, "w") as f:
        json.dump(db, f, indent=2)


def main():
    if len(sys.argv) != 4:
        print('Usage: python register_student.py <face_photo.jpg> <8-digit-code> "<Full Name>"')
        sys.exit(1)

    face_photo_path, code, name = sys.argv[1], sys.argv[2], sys.argv[3]

    if not (code.isdigit() and len(code) == 8):
        print("Error: code must be exactly 8 digits (matches the ID bubble grid).")
        sys.exit(1)

    import face_recognition
    image = face_recognition.load_image_file(face_photo_path)
    encodings = face_recognition.face_encodings(image)

    if not encodings:
        print("Error: no face detected in that photo. Try a clearer, front-facing photo.")
        sys.exit(1)
    if len(encodings) > 1:
        print("Warning: multiple faces detected - using the first one found. "
              "Use a photo with only one person for reliability.")

    encoding = encodings[0].tolist()  # numpy array -> plain list for JSON

    db = load_database()
    if code in db:
        print(f"Note: overwriting existing entry for ID {code} ({db[code]['name']}).")

    db[code] = {"name": name, "encoding": encoding}
    save_database(db)
    print(f"Registered {name} under ID {code}. Database now has {len(db)} student(s).")


if __name__ == "__main__":
    main()
