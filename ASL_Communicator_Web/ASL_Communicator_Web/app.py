from pathlib import Path
from collections import deque, Counter
import base64
import threading
import time

import cv2
import joblib
import mediapipe as mp
import numpy as np
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
HAND_TASK_PATH = MODEL_DIR / "hand_landmarker.task"
STATIC_MODEL_PATH = MODEL_DIR / "sign_language_model_augmented.pkl"
MOVEMENT_MODEL_PATH = MODEL_DIR / "jz_movement_model.pkl"

SEQUENCE_LENGTH = 30
STATIC_CONFIDENCE_THRESHOLD = 0.75
MOVEMENT_CONFIDENCE_THRESHOLD = 0.85
MOVEMENT_THRESHOLD = 0.009
SMOOTHING_LENGTH = 7
MOVEMENT_VOTES_REQUIRED = 3
MOVEMENT_HOLD_FRAMES = 15

app = Flask(__name__)
lock = threading.Lock()

required_files = [HAND_TASK_PATH, STATIC_MODEL_PATH, MOVEMENT_MODEL_PATH]
missing = [str(path.relative_to(BASE_DIR)) for path in required_files if not path.is_file()]
if missing:
    raise FileNotFoundError(
        "Missing model files: " + ", ".join(missing) +
        ". Copy the three files into the web project's models folder."
    )

static_model = joblib.load(STATIC_MODEL_PATH)
movement_model = joblib.load(MOVEMENT_MODEL_PATH)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

landmarker_options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(HAND_TASK_PATH)),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)
landmarker = HandLandmarker.create_from_options(landmarker_options)

sequence_buffer = deque(maxlen=SEQUENCE_LENGTH)
prediction_history = deque(maxlen=SMOOTHING_LENGTH)
movement_candidate_history = deque(maxlen=5)
movement_hold_prediction = None
movement_hold_frames = 0
last_timestamp = 0

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

def normalize_hand(hand):
    wrist = hand[0]
    relative = []
    for landmark in hand:
        relative.extend([
            landmark.x - wrist.x,
            landmark.y - wrist.y,
            landmark.z - wrist.z
        ])
    scale = max(
        max(abs(value) for value in relative[0::3]),
        max(abs(value) for value in relative[1::3]),
        0.000001
    )
    return [value / scale for value in relative]

def reset_tracking():
    global movement_hold_prediction, movement_hold_frames
    sequence_buffer.clear()
    prediction_history.clear()
    movement_candidate_history.clear()
    movement_hold_prediction = None
    movement_hold_frames = 0

@app.get("/")
def home():
    return render_template("index.html")

@app.get("/api/status")
def status():
    return jsonify({
        "ready": True,
        "static_classes": [str(x) for x in static_model.classes_],
        "movement_classes": [str(x) for x in movement_model.classes_]
    })

@app.post("/api/reset")
def reset():
    with lock:
        reset_tracking()
    return jsonify({"ok": True})

@app.post("/api/predict")
def predict():
    global last_timestamp, movement_hold_prediction, movement_hold_frames

    payload = request.get_json(silent=True) or {}
    image_data = payload.get("image", "")
    if not image_data:
        return jsonify({"error": "No camera frame received"}), 400

    try:
        encoded = image_data.split(",", 1)[-1]
        raw = base64.b64decode(encoded)
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Could not decode camera frame")
    except Exception as exc:
        return jsonify({"error": f"Invalid camera frame: {exc}"}), 400

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    with lock:
        timestamp = max(int(time.monotonic() * 1000), last_timestamp + 1)
        last_timestamp = timestamp
        result = landmarker.detect_for_video(mp_image, timestamp)

        if not result.hand_landmarks:
            reset_tracking()
            return jsonify({
                "prediction": "No Hand",
                "confidence": 0.0,
                "movement": "Show your hand",
                "landmarks": [],
                "connections": CONNECTIONS
            })

        hand = result.hand_landmarks[0]
        height, width = frame.shape[:2]
        # The recognizer uses a horizontally flipped frame, like the desktop app.
        # Convert landmark X coordinates back so the overlay aligns with the mirrored preview.
        points = [[round(width - p.x * width), round(p.y * height)] for p in hand]
        features = np.asarray(normalize_hand(hand), dtype=np.float32).reshape(1, -1)

        static_probs = static_model.predict_proba(features)[0]
        static_idx = int(np.argmax(static_probs))
        current_prediction = str(static_model.classes_[static_idx])
        current_confidence = float(static_probs[static_idx])

        sequence_buffer.append(normalize_hand(hand))
        movement_text = f"Frames: {len(sequence_buffer)}/{SEQUENCE_LENGTH}"
        movement_confidence_for_output = current_confidence

        if len(sequence_buffer) == SEQUENCE_LENGTH:
            seq = np.asarray(sequence_buffer, dtype=np.float32)
            movement_features = seq.flatten().reshape(1, -1)
            movement_probs = movement_model.predict_proba(movement_features)[0]
            movement_idx = int(np.argmax(movement_probs))
            movement_prediction = str(movement_model.classes_[movement_idx])
            movement_confidence = float(movement_probs[movement_idx])
            movement_score = float(np.mean(np.abs(np.diff(seq, axis=0))))

            movement_text = (
                f"Motion: {movement_score:.4f} | "
                f"J/Z: {movement_prediction} ({movement_confidence * 100:.1f}%)"
            )

            if (movement_score >= MOVEMENT_THRESHOLD and
                    movement_confidence >= MOVEMENT_CONFIDENCE_THRESHOLD):
                movement_candidate_history.append(movement_prediction)
            else:
                movement_candidate_history.clear()

            if len(movement_candidate_history) == 5:
                candidate, votes = Counter(movement_candidate_history).most_common(1)[0]
                if votes >= MOVEMENT_VOTES_REQUIRED:
                    movement_hold_prediction = candidate
                    movement_hold_frames = MOVEMENT_HOLD_FRAMES
                    movement_confidence_for_output = movement_confidence
                    movement_candidate_history.clear()

        if movement_hold_frames > 0:
            current_prediction = movement_hold_prediction
            current_confidence = movement_confidence_for_output
            movement_hold_frames -= 1
        else:
            movement_hold_prediction = None

        if current_confidence >= STATIC_CONFIDENCE_THRESHOLD:
            prediction_history.append(current_prediction)
        else:
            prediction_history.clear()

        if prediction_history:
            final_prediction = Counter(prediction_history).most_common(1)[0][0]
        else:
            final_prediction = "Uncertain"

        return jsonify({
            "prediction": final_prediction,
            "confidence": round(current_confidence, 4),
            "movement": movement_text,
            "landmarks": points,
            "connections": CONNECTIONS,
            "frame_size": [width, height]
        })

@app.teardown_appcontext
def cleanup(exception=None):
    # The task is closed by the process exit handler; do not close it per request.
    pass

if __name__ == "__main__":
    print("ASL Communicator Web is starting...")
    print("Open http://127.0.0.1:5000 in your browser.")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
