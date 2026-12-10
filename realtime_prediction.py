
import cv2
import mediapipe as mp
import numpy as np
import joblib
import time
import pyttsx3
import threading
import tkinter as tk

from tkinter import messagebox
from pathlib import Path
from collections import deque, Counter
from PIL import Image, ImageTk


# =====================================================
# 1. PROJECT SETTINGS
# =====================================================

BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"

STATIC_MODEL_PATH = (
    BASE_DIR / "models" / "sign_language_model_augmented.pkl"
)

MOVEMENT_MODEL_PATH = (
    BASE_DIR / "models" / "jz_movement_model.pkl"
)

SEQUENCE_LENGTH = 30

STATIC_CONFIDENCE_THRESHOLD = 0.75
MOVEMENT_CONFIDENCE_THRESHOLD = 0.85
MOVEMENT_THRESHOLD = 0.009

SMOOTHING_LENGTH = 7
MOVEMENT_VOTES_REQUIRED = 3
MOVEMENT_HOLD_FRAMES = 15

STABLE_FRAMES = 5
LETTER_COOLDOWN = 0.9


# =====================================================
# 2. LOAD MODELS
# =====================================================

print("Loading trained models...")

static_model = joblib.load(STATIC_MODEL_PATH)
movement_model = joblib.load(MOVEMENT_MODEL_PATH)

print("Static model loaded!")
print("J/Z movement model loaded!")


# =====================================================
# 3. MEDIAPIPE SETTINGS
# =====================================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)

connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# =====================================================
# 4. NORMALIZE HAND LANDMARKS
# =====================================================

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


# =====================================================
# 5. APPLICATION VARIABLES
# =====================================================

camera = None
landmarker = None

last_timestamp = 0

sequence_buffer = deque(maxlen=SEQUENCE_LENGTH)
prediction_history = deque(maxlen=SMOOTHING_LENGTH)
movement_candidate_history = deque(maxlen=5)
stable_prediction_history = deque(maxlen=STABLE_FRAMES)

prediction = "No Hand"
confidence = 0.0

movement_status = "Show your hand"

movement_hold_prediction = None
movement_hold_frames = 0

sentence_active = False
edit_mode = False

last_added_prediction = None
last_added_time = 0

current_camera_image = None
application_running = True

speech_engine_lock = threading.Lock()


# =====================================================
# 6. MAIN WINDOW
# =====================================================

root = tk.Tk()

root.title("ASL Communicator | Sign Language Recognition")

root.geometry("1200x780")
root.minsize(1000, 700)

BG = "#101827"
PANEL = "#19263A"
PANEL_LIGHT = "#22334B"

CYAN = "#22D3EE"
PURPLE = "#A78BFA"
GREEN = "#4ADE80"
WHITE = "#F8FAFC"
MUTED = "#94A3B8"
RED = "#FB7185"

root.configure(bg=BG)


# =====================================================
# 7. HELPER FUNCTIONS
# =====================================================

def update_status(message, color=CYAN):

    status_label.config(
        text=message,
        fg=color
    )


def get_sentence():

    return sentence_box.get(
        "1.0",
        "end-1c"
    )


def set_sentence(text):

    sentence_box.delete("1.0", "end")
    sentence_box.insert("1.0", text)


def add_letter(letter):

    global last_added_prediction
    global last_added_time

    if not sentence_active:
        return

    now = time.time()

    if now - last_added_time < LETTER_COOLDOWN:
        return

    if letter == last_added_prediction:
        return

    sentence_box.insert("end", letter)

    sentence_box.see("end")

    last_added_prediction = letter
    last_added_time = now

    update_status(
        f"Letter {letter} added automatically",
        GREEN
    )


def add_space():

    if sentence_active:

        text = get_sentence()

        if text and not text.endswith(" "):

            sentence_box.insert("end", " ")

            update_status(
                "Word space added",
                CYAN
            )


def delete_character():

    text = get_sentence()

    if text:

        sentence_box.delete(
            "end-2c",
            "end-1c"
        )


def clear_sentence():

    global last_added_prediction

    if messagebox.askyesno(
        "Clear Sentence",
        "Are you sure you want to clear the sentence?"
    ):

        set_sentence("")

        last_added_prediction = None

        update_status(
            "Sentence cleared",
            RED
        )


# =====================================================
# 8. SENTENCE FORMATION
# =====================================================

def toggle_sentence():

    global sentence_active
    global last_added_prediction
    global last_added_time

    if not sentence_active:

        sentence_active = True

        last_added_prediction = None
        last_added_time = 0

        start_button.config(
            text="FINISH SENTENCE  |  S",
            bg="#B45309"
        )

        update_status(
            "Sentence formation started - show your signs",
            GREEN
        )

    else:

        sentence_active = False

        start_button.config(
            text="START SENTENCE  |  S",
            bg="#047857"
        )

        update_status(
            "Sentence formation finished",
            PURPLE
        )


# =====================================================
# 9. EDIT SENTENCE
# =====================================================

def toggle_edit():

    global edit_mode

    if not edit_mode:

        edit_mode = True

        sentence_box.config(
            state="normal",
            bg="#26374F",
            fg=WHITE,
            insertbackground=WHITE
        )

        edit_button.config(
            text="SAVE EDIT  |  E",
            bg="#7C3AED"
        )

        update_status(
            "Edit mode active - correct any word or letter",
            PURPLE
        )

        sentence_box.focus_set()

    else:

        edit_mode = False

        sentence_box.config(
            bg="#19263A"
        )

        edit_button.config(
            text="EDIT SENTENCE  |  E",
            bg="#6D28D9"
        )

        update_status(
            "Sentence changes saved",
            GREEN
        )

        root.focus_set()


# =====================================================
# 10. TEXT TO SPEECH
# =====================================================

def speak_sentence():

    text = get_sentence().strip()

    if not text:

        messagebox.showwarning(
            "No Sentence",
            "Please form a sentence before speaking."
        )

        return

    if not sentence_active and edit_mode is False:

        update_status(
            "Speaking your sentence...",
            PURPLE
        )

    def speech_worker():

        try:

            with speech_engine_lock:

                engine = pyttsx3.init()

                engine.setProperty("rate", 150)

                engine.say(text)

                engine.runAndWait()

                engine.stop()

        except Exception as error:

            print("Speech error:", error)

            root.after(
                0,
                lambda: update_status(
                    "Speech could not be played",
                    RED
                )
            )

        else:

            root.after(
                0,
                lambda: update_status(
                    "Speech completed",
                    GREEN
                )
            )

    threading.Thread(
        target=speech_worker,
        daemon=True
    ).start()


# =====================================================
# 11. APPLICATION HEADER
# =====================================================

header = tk.Frame(
    root,
    bg=BG
)

header.pack(
    fill="x",
    padx=25,
    pady=(18, 12)
)

title_label = tk.Label(
    header,
    text="ASL COMMUNICATOR",
    font=("Segoe UI", 25, "bold"),
    bg=BG,
    fg=CYAN
)

title_label.pack(side="left")

subtitle = tk.Label(
    header,
    text="REAL-TIME SIGN LANGUAGE RECOGNITION",
    font=("Segoe UI", 9, "bold"),
    bg=BG,
    fg=MUTED
)

subtitle.pack(
    side="left",
    padx=20,
    pady=12
)

status_label = tk.Label(
    header,
    text="● SYSTEM READY",
    font=("Segoe UI", 10, "bold"),
    bg=BG,
    fg=GREEN
)

status_label.pack(side="right")


# =====================================================
# 12. MAIN CONTENT AREA
# =====================================================

main_area = tk.Frame(
    root,
    bg=BG
)

main_area.pack(
    fill="both",
    expand=True,
    padx=25,
    pady=10
)

main_area.grid_columnconfigure(0, weight=3)
main_area.grid_columnconfigure(1, weight=2)
main_area.grid_rowconfigure(0, weight=1)


# =====================================================
# 13. CAMERA PANEL
# =====================================================

camera_panel = tk.Frame(
    main_area,
    bg=PANEL,
    highlightbackground="#334155",
    highlightthickness=1
)

camera_panel.grid(
    row=0,
    column=0,
    sticky="nsew",
    padx=(0, 12)
)

camera_title = tk.Label(
    camera_panel,
    text="LIVE CAMERA",
    font=("Segoe UI", 14, "bold"),
    bg=PANEL,
    fg=CYAN
)

camera_title.pack(
    anchor="w",
    padx=18,
    pady=15
)

camera_display = tk.Label(
    camera_panel,
    bg="#080F1C",
    text="Camera will appear here",
    fg=MUTED,
    font=("Segoe UI", 13)
)

camera_display.pack(
    fill="both",
    expand=True,
    padx=15,
    pady=(0, 15)
)


# =====================================================
# 14. PREDICTION PANEL
# =====================================================

right_panel = tk.Frame(
    main_area,
    bg=BG
)

right_panel.grid(
    row=0,
    column=1,
    sticky="nsew"
)


prediction_panel = tk.Frame(
    right_panel,
    bg=PANEL,
    highlightbackground="#334155",
    highlightthickness=1
)

prediction_panel.pack(
    fill="x",
    pady=(0, 12)
)

tk.Label(
    prediction_panel,
    text="CURRENT PREDICTION",
    font=("Segoe UI", 11, "bold"),
    bg=PANEL,
    fg=MUTED
).pack(
    anchor="w",
    padx=18,
    pady=(15, 5)
)

prediction_label = tk.Label(
    prediction_panel,
    text="--",
    font=("Segoe UI", 64, "bold"),
    bg=PANEL,
    fg=CYAN
)

prediction_label.pack(pady=2)

confidence_label = tk.Label(
    prediction_panel,
    text="Confidence: 0%",
    font=("Segoe UI", 11),
    bg=PANEL,
    fg=GREEN
)

confidence_label.pack(pady=(0, 15))


# =====================================================
# 15. MOVEMENT STATUS
# =====================================================

movement_panel = tk.Frame(
    right_panel,
    bg=PANEL,
    highlightbackground="#334155",
    highlightthickness=1
)

movement_panel.pack(
    fill="x",
    pady=(0, 12)
)

tk.Label(
    movement_panel,
    text="J / Z MOVEMENT DETECTION",
    font=("Segoe UI", 10, "bold"),
    bg=PANEL,
    fg=PURPLE
).pack(
    anchor="w",
    padx=15,
    pady=10
)

movement_label = tk.Label(
    movement_panel,
    text="Waiting for hand...",
    font=("Segoe UI", 10),
    bg=PANEL,
    fg=WHITE,
    wraplength=300
)

movement_label.pack(
    anchor="w",
    padx=15,
    pady=(0, 12)
)


# =====================================================
# 16. SENTENCE PANEL
# =====================================================

sentence_panel = tk.Frame(
    right_panel,
    bg=PANEL,
    highlightbackground="#334155",
    highlightthickness=1
)

sentence_panel.pack(
    fill="both",
    expand=True,
    pady=(0, 12)
)

tk.Label(
    sentence_panel,
    text="YOUR SENTENCE",
    font=("Segoe UI", 12, "bold"),
    bg=PANEL,
    fg=CYAN
).pack(
    anchor="w",
    padx=15,
    pady=(14, 8)
)

sentence_box = tk.Text(
    sentence_panel,
    height=7,
    font=("Segoe UI", 17, "bold"),
    bg=PANEL,
    fg=WHITE,
    insertbackground=WHITE,
    relief="flat",
    wrap="word",
    padx=12,
    pady=12
)

sentence_box.pack(
    fill="both",
    expand=True,
    padx=12,
    pady=(0, 12)
)

sentence_box.config(
    state="disabled"
)


# =====================================================
# 17. BUTTON AREA
# =====================================================

controls = tk.Frame(
    root,
    bg=BG
)

controls.pack(
    fill="x",
    padx=25,
    pady=12
)

controls.grid_columnconfigure(
    (0, 1, 2, 3, 4),
    weight=1
)


def create_button(parent, text, command, color):

    return tk.Button(
        parent,
        text=text,
        command=command,
        font=("Segoe UI", 10, "bold"),
        bg=color,
        fg=WHITE,
        activebackground=color,
        activeforeground=WHITE,
        relief="flat",
        cursor="hand2",
        padx=10,
        pady=14
    )


start_button = create_button(
    controls,
    "START SENTENCE  |  S",
    toggle_sentence,
    "#047857"
)

start_button.grid(
    row=0,
    column=0,
    padx=5,
    sticky="ew"
)


edit_button = create_button(
    controls,
    "EDIT SENTENCE  |  E",
    toggle_edit,
    "#6D28D9"
)

edit_button.grid(
    row=0,
    column=1,
    padx=5,
    sticky="ew"
)


space_button = create_button(
    controls,
    "ADD SPACE",
    add_space,
    "#0369A1"
)

space_button.grid(
    row=0,
    column=2,
    padx=5,
    sticky="ew"
)


clear_button = create_button(
    controls,
    "CLEAR",
    clear_sentence,
    "#BE123C"
)

clear_button.grid(
    row=0,
    column=3,
    padx=5,
    sticky="ew"
)


speak_button = create_button(
    controls,
    "SPEAK  |  P",
    speak_sentence,
    "#7C3AED"
)

speak_button.grid(
    row=0,
    column=4,
    padx=5,
    sticky="ew"
)


# =====================================================
# 18. KEYBOARD SHORTCUTS
# =====================================================

def keyboard_handler(event):

    if event.widget == sentence_box:

        if edit_mode:
            return

    key = event.keysym.lower()

    if key == "s":

        toggle_sentence()

    elif key == "e":

        toggle_edit()

    elif key == "p":

        speak_sentence()

    elif key == "space":

        add_space()

    elif key == "backspace":

        if not edit_mode:
            delete_character()

    elif key == "escape":

        root.destroy()


root.bind_all(
    "<KeyPress>",
    keyboard_handler
)


# =====================================================
# 19. CAMERA INITIALIZATION
# =====================================================

def start_camera():

    global camera
    global landmarker

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():

        messagebox.showerror(
            "Camera Error",
            "Unable to open your webcam."
        )

        root.destroy()
        return False

    landmarker = HandLandmarker.create_from_options(
        options
    )

    return True


# =====================================================
# 20. REAL-TIME PREDICTION
# =====================================================

def process_camera():

    global last_timestamp
    global prediction
    global confidence
    global movement_status

    global movement_hold_prediction
    global movement_hold_frames

    global last_added_prediction

    if not application_running:
        return

    success, frame = camera.read()

    if not success:

        root.after(20, process_camera)
        return

    frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    timestamp = int(time.monotonic() * 1000)

    timestamp = max(
        timestamp,
        last_timestamp + 1
    )

    last_timestamp = timestamp

    result = landmarker.detect_for_video(
        mp_image,
        timestamp
    )

    if result.hand_landmarks:

        hand = result.hand_landmarks[0]

        points = []

        for landmark in hand:

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            points.append((x, y))

            cv2.circle(
                frame,
                (x, y),
                5,
                (0, 255, 0),
                -1
            )

        for start, end in connections:

            cv2.line(
                frame,
                points[start],
                points[end],
                (255, 0, 0),
                2
            )

        normalized = normalize_hand(hand)

        features = np.array(
            normalized,
            dtype=np.float32
        ).reshape(1, -1)

        # Static prediction

        static_probabilities = (
            static_model.predict_proba(features)[0]
        )

        static_index = int(
            np.argmax(static_probabilities)
        )

        static_prediction = (
            static_model.classes_[static_index]
        )

        static_confidence = float(
            static_probabilities[static_index]
        )

        current_prediction = static_prediction
        current_confidence = static_confidence

        # J/Z movement prediction

        sequence_buffer.append(normalized)

        movement_status = (
            f"Frames: {len(sequence_buffer)}/{SEQUENCE_LENGTH}"
        )

        movement_confidence = 0.0

        if len(sequence_buffer) == SEQUENCE_LENGTH:

            sequence_array = np.array(
                sequence_buffer,
                dtype=np.float32
            )

            movement_features = (
                sequence_array.flatten().reshape(1, -1)
            )

            movement_probabilities = (
                movement_model.predict_proba(
                    movement_features
                )[0]
            )

            movement_index = int(
                np.argmax(movement_probabilities)
            )

            movement_prediction = (
                movement_model.classes_[movement_index]
            )

            movement_confidence = float(
                movement_probabilities[movement_index]
            )

            movement_score = float(
                np.mean(
                    np.abs(
                        np.diff(sequence_array, axis=0)
                    )
                )
            )

            movement_status = (
                f"Motion: {movement_score:.4f} | "
                f"J/Z: {movement_prediction} "
                f"({movement_confidence * 100:.1f}%)"
            )

            if (
                movement_score >= MOVEMENT_THRESHOLD
                and movement_confidence >=
                MOVEMENT_CONFIDENCE_THRESHOLD
            ):

                movement_candidate_history.append(
                    movement_prediction
                )

            else:

                movement_candidate_history.clear()

            if len(movement_candidate_history) == 5:

                candidate, votes = Counter(
                    movement_candidate_history
                ).most_common(1)[0]

                if votes >= MOVEMENT_VOTES_REQUIRED:

                    movement_hold_prediction = candidate

                    movement_hold_frames = MOVEMENT_HOLD_FRAMES

                    movement_candidate_history.clear()

        # Final prediction

        if movement_hold_frames > 0:

            current_prediction = movement_hold_prediction
            current_confidence = movement_confidence

            movement_hold_frames -= 1

        else:

            movement_hold_prediction = None

        if current_confidence >= STATIC_CONFIDENCE_THRESHOLD:

            prediction_history.append(current_prediction)

        else:

            prediction_history.clear()

        if prediction_history:

            prediction = Counter(
                prediction_history
            ).most_common(1)[0][0]

            confidence = current_confidence

        else:

            prediction = "Uncertain"
            confidence = current_confidence

        # Automatically form sentence

        if sentence_active:

            if (
                len(stable_prediction_history) ==
                STABLE_FRAMES
            ):

                stable_candidate, votes = Counter(
                    stable_prediction_history
                ).most_common(1)[0]

                if (
                    votes >= STABLE_FRAMES - 1
                    and len(stable_candidate) == 1
                    and stable_candidate.isalpha()
                ):

                    add_letter(stable_candidate)

    else:

        sequence_buffer.clear()
        prediction_history.clear()
        movement_candidate_history.clear()
        stable_prediction_history.clear()

        movement_hold_prediction = None
        movement_hold_frames = 0

        prediction = "No Hand"
        confidence = 0.0

        movement_status = "Show your hand"

        # Allow the same letter to be signed again
        last_added_prediction = None

    # Update stable prediction history

    if (
        prediction not in
        ["No Hand", "Uncertain"]
        and len(prediction) == 1
        and confidence >= STATIC_CONFIDENCE_THRESHOLD
    ):

        stable_prediction_history.append(prediction)

    else:

        stable_prediction_history.clear()

    # Update interface

    prediction_label.config(
        text=prediction
    )

    confidence_label.config(
        text=f"Confidence: {confidence * 100:.1f}%"
    )

    movement_label.config(
        text=movement_status
    )

    if sentence_active:

        update_status(
            "● LIVE SENTENCE FORMATION",
            GREEN
        )

    # Camera display

    display_frame = cv2.resize(
        frame,
        (640, 480)
    )

    display_frame = cv2.cvtColor(
        display_frame,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(display_frame)

    photo = ImageTk.PhotoImage(image=image)

    camera_display.config(image=photo)

    camera_display.image = photo

    root.after(
        15,
        process_camera
    )


# =====================================================
# 21. CLOSE APPLICATION
# =====================================================

def close_application():

    global application_running

    application_running = False

    try:

        if camera is not None:
            camera.release()

        if landmarker is not None:
            landmarker.close()

    except Exception as error:

        print("Closing error:", error)

    root.destroy()


root.protocol(
    "WM_DELETE_WINDOW",
    close_application
)


# =====================================================
# 22. START APPLICATION
# =====================================================

print("Starting ASL Communicator...")

if start_camera():

    root.after(
        100,
        process_camera
    )

    root.mainloop()

print("ASL Communicator closed.")
