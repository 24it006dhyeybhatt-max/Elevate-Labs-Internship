import cv2
import mediapipe as mp
from pathlib import Path

# Image path
image_path = (
    Path.home()
    / "Downloads"
    / "SignAlphaSet"
    / "SignAlphaSet"
    / "A"
    / "A_96.jpg"
)

# MediaPipe model path
model_path = Path("models") / "hand_landmarker.task"

# Check image
if not image_path.exists():
    print("Image not found:", image_path)
    exit()

# Check model
if not model_path.exists():
    print("MediaPipe model not found:", model_path)
    exit()

# Read image
image = cv2.imread(str(image_path))

if image is None:
    print("Could not read image.")
    exit()

# Initialize MediaPipe
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(model_path)
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.5
)

# Detect hand
with HandLandmarker.create_from_options(options) as landmarker:

    rgb_image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )

    result = landmarker.detect(mp_image)

    if result.hand_landmarks:

        print("SUCCESS: Hand detected!")
        print("Number of hands:", len(result.hand_landmarks))

        height, width, _ = image.shape

        for hand in result.hand_landmarks:
            for landmark in hand:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                cv2.circle(
                    image,
                    (x, y),
                    4,
                    (0, 255, 0),
                    -1
                )

        cv2.putText(
            image,
            "A - Hand Detected",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    else:

        print("No hand detected!")

        cv2.putText(
            image,
            "No Hand Detected",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

# Display image
cv2.imshow(
    "A - External Dataset Hand Detection",
    image
)

cv2.waitKey(0)
cv2.destroyAllWindows()