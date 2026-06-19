import os
import sys
from pathlib import Path


def _ensure_project_venv():
    project_root = Path(__file__).resolve().parent
    venv_python = project_root / ".venv" / "Scripts" / "python.exe"

    if venv_python.exists() and Path(sys.executable).resolve() != venv_python.resolve():
        os.execv(str(venv_python), [str(venv_python), str(Path(__file__).resolve())])

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

_ensure_project_venv()

import cv2
import csv
from datetime import datetime, timedelta
from deepface import DeepFace
from hand_utils import detect_hand_status

CSV_FILE = "attendance.csv"
FACES_DIR = "faces"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
active_users = {}

# create csv if not exists
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "login_time", "logout_time", "status"])

os.makedirs(FACES_DIR, exist_ok=True)


def clean_name(name):
    safe_chars = []
    for char in name.strip():
        if char.isalnum() or char in (" ", "_", "-"):
            safe_chars.append(char)

    return "".join(safe_chars).strip().replace(" ", "_")


def get_face_images():
    return [
        img
        for img in os.listdir(FACES_DIR)
        if img.lower().endswith(IMAGE_EXTENSIONS)
    ]


def save_new_user_face(name, frame):
    path = os.path.join(FACES_DIR, f"{name}.jpg")
    cv2.imwrite(path, frame)
    print(f"Saved new user face: {path}")
    return path


def load_active_users():
    with open(CSV_FILE, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["status"] == "LOGIN" and not row["logout_time"]:
                active_users[row["name"]] = datetime.fromisoformat(row["login_time"])


def append_login_row(name, login):
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([name, login.isoformat(timespec="seconds"), "", "LOGIN"])


def update_logout_row(name, logout):
    rows = []
    updated = False

    with open(CSV_FILE, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    for row in reversed(rows):
        if row["name"] == name and row["status"] == "LOGIN" and not row["logout_time"]:
            row["logout_time"] = logout.isoformat(timespec="seconds")
            row["status"] = "LOGOUT"
            updated = True
            break

    if updated:
        with open(CSV_FILE, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["name", "login_time", "logout_time", "status"])
            writer.writeheader()
            writer.writerows(rows)


def mark_login(name):
    now = datetime.now()
    active_users[name] = now
    append_login_row(name, now)
    print(f"{name} LOGIN at {now}")


def mark_logout(name):
    now = datetime.now()
    login_time = active_users[name]

    update_logout_row(name, now)
    active_users.pop(name, None)

    print(f"{name} LOGOUT at {now} after login at {login_time}")


def open_camera():
    for camera_index in (0, 1, 2):
        camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if camera.isOpened():
            print(f"Camera opened on index {camera_index}")
            return camera

        camera.release()

    return None


load_active_users()
new_user_name = ""
cap = open_camera()

if cap is None:
    print("Could not open webcam. Close other camera apps, check Windows camera permission, or try another camera.")
    raise SystemExit(1)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera frame not available")
        break

    hand, thumbs_up = detect_hand_status(frame)
    if new_user_name:
        status_text = f"Press s to save face: {new_user_name}"
    else:
        status_text = "Show hand to login | Press n for new user"

    for img in get_face_images():
        path = os.path.join(FACES_DIR, img)
        name = os.path.splitext(img)[0]

        try:
            result = DeepFace.verify(frame, path, enforce_detection=False)

            if result["verified"]:
                status_text = f"{name} recognized"

                # LOGIN condition
                if hand and name not in active_users:
                    mark_login(name)
                    status_text = f"{name} LOGGED IN"

                # LOGOUT after 1 hour + thumbs up
                if name in active_users:
                    login_time = active_users[name]
                    logged_in_for = datetime.now() - login_time

                    if thumbs_up and logged_in_for >= timedelta(hours=1):
                        mark_logout(name)
                        status_text = f"{name} LOGGED OUT"
                    elif thumbs_up:
                        remaining = timedelta(hours=1) - logged_in_for
                        minutes_left = max(1, int(remaining.total_seconds() // 60) + 1)
                        status_text = f"{name} logout after {minutes_left} min"

        except Exception as error:
            status_text = f"Recognition error: {error}"

    if thumbs_up:
        gesture_text = "Thumbs up detected"
    elif hand:
        gesture_text = "Hand detected"
    else:
        gesture_text = "No hand"

    clean_frame = frame.copy()
    display_frame = frame.copy()
    cv2.putText(display_frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.putText(display_frame, gesture_text, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.imshow("Attendance System", display_frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s') and new_user_name:
        save_new_user_face(new_user_name, clean_frame)
        status_text = f"{new_user_name} saved"
        new_user_name = ""

    if key == ord('n') and not new_user_name:
        typed_name = input("Enter new user name: ")
        new_user_name = clean_name(typed_name)
        if not new_user_name:
            print("Invalid name. Use letters, numbers, space, _ or -.")

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()