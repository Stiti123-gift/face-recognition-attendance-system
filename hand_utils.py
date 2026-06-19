import cv2
import mediapipe as mp
from pathlib import Path
from urllib.request import urlretrieve

_HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
_HAND_LANDMARKER_MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")
_hands = None


def _get_hand_landmarker_model_path():
    if _HAND_LANDMARKER_MODEL_PATH.exists():
        return str(_HAND_LANDMARKER_MODEL_PATH)

    try:
        urlretrieve(_HAND_LANDMARKER_URL, _HAND_LANDMARKER_MODEL_PATH)
    except Exception as error:
        raise RuntimeError(
            "Unable to download the MediaPipe hand landmarker model. "
            "Check your internet connection and try again."
        ) from error

    return str(_HAND_LANDMARKER_MODEL_PATH)


def _get_hands():
    global _hands

    if _hands is None:
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=_get_hand_landmarker_model_path()
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.7,
            min_tracking_confidence=0.7,
        )
        _hands = mp.tasks.vision.HandLandmarker.create_from_options(options)

    return _hands


def detect_hand_status(frame):
    """
    Detects whether a hand is visible and whether
    the hand is showing a thumbs-up gesture.

    Returns:
        hand_detected (bool)
        thumbs_up (bool)
    """

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    results = _get_hands().detect(mp_frame)

    hand_detected = False
    thumbs_up = False

    if results.hand_landmarks:
        hand_detected = True

        landmarks = results.hand_landmarks[0]

        # Thumb landmarks
        thumb_tip = landmarks[4]
        thumb_ip = landmarks[3]

        # Other fingertip landmarks
        index_tip = landmarks[8]
        middle_tip = landmarks[12]
        ring_tip = landmarks[16]
        pinky_tip = landmarks[20]

        # Finger joint landmarks
        index_pip = landmarks[6]
        middle_pip = landmarks[10]
        ring_pip = landmarks[14]
        pinky_pip = landmarks[18]

        # Check if thumb is raised
        thumb_up = thumb_tip.y < thumb_ip.y

        # Check if other fingers are folded
        fingers_folded = (
            index_tip.y > index_pip.y and
            middle_tip.y > middle_pip.y and
            ring_tip.y > ring_pip.y and
            pinky_tip.y > pinky_pip.y
        )

        thumbs_up = thumb_up and fingers_folded

    return hand_detected, thumbs_up