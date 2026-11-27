
#!/usr/bin/env python3
"""
LEGO Assembly Recognition - Live Step

Captures one image, classifies the assembly state,
checks the expected sequence and reports progress.

Run from the repository root:
    python3 src/live_step.py

Reset the sequence:
    python3 src/live_step.py --reset
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
from picamera2 import Picamera2


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_PATH = Path("models/lego_classifier.joblib")
STATE_PATH = Path("models/progress_state.json")
IMAGE_PATH = Path("live_capture.jpg")

STATES = [
    "empty",
    "stage_1",
    "stage_2",
    "stage_3",
    "invalid"
]

SEQUENCE = [
    "empty",
    "stage_1",
    "stage_2",
    "stage_3"
]

NEXT_STATE = {
    "empty": "stage_1",
    "stage_1": "stage_2",
    "stage_2": "stage_3",
    "stage_3": None
}


# --------------------------------------------------
# FEATURE EXTRACTION
# Must be identical to the one used during training.
# --------------------------------------------------

def extract_features(image):
    """
    Extract color, spatial and structural features.

    The training script must use this same function.
    """

    image = cv2.resize(image, (128, 128))

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    features = []

    # 1. Color histogram
    for channel in range(3):
        hist = cv2.calcHist(
            [hsv],
            [channel],
            None,
            [16],
            [0, 256]
        )

        hist = cv2.normalize(hist, hist).flatten()
        features.extend(hist)

    # 2. Spatial information
    grid_size = 4
    cell_h = 128 // grid_size
    cell_w = 128 // grid_size

    for row in range(grid_size):
        for col in range(grid_size):

            cell = gray[
                row * cell_h:(row + 1) * cell_h,
                col * cell_w:(col + 1) * cell_w
            ]

            features.append(float(np.mean(cell)) / 255.0)
            features.append(float(np.std(cell)) / 255.0)

    # 3. Structural information
    edges = cv2.Canny(gray, 80, 160)

    features.append(float(np.mean(edges)) / 255.0)

    return np.array(features, dtype=np.float32).reshape(1, -1)


# --------------------------------------------------
# CAMERA
# --------------------------------------------------

def capture_image(rotate_180=False):

    camera = Picamera2()

    try:
        config = camera.create_still_configuration(
            main={
                "size": (1280, 720),
                "format": "RGB888"
            }
        )

        camera.configure(config)
        camera.start()

        # Allow autofocus and exposure to settle
        time.sleep(2)

        image = camera.capture_array("main")

    finally:
        camera.stop()
        camera.close()

    if image is None or image.size == 0:
        raise RuntimeError("Camera returned an empty image.")

    # Convert RGB to BGR for OpenCV
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    if rotate_180:
        image = cv2.rotate(image, cv2.ROTATE_180)

    if not cv2.imwrite(str(IMAGE_PATH), image):
        raise RuntimeError("Could not save captured image.")

    return image


# --------------------------------------------------
# MODEL
# --------------------------------------------------

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}\n"
            "Run src/train.py first."
        )

    artifact = joblib.load(MODEL_PATH)

    # Accept either a dictionary or a plain sklearn model
    if isinstance(artifact, dict):
        model = artifact.get("model", artifact.get("classifier"))
        if model is None:
            raise ValueError(
                "Model file must contain a 'model' or 'classifier' entry."
            )
    else:
        model = artifact

    return model


def classify_image(model, image):

    features = extract_features(image)

    prediction = model.predict(features)[0]

    if isinstance(prediction, bytes):
        prediction = prediction.decode("utf-8")

    prediction = str(prediction)

    if prediction not in STATES:
        raise ValueError(
            f"Unknown prediction: {prediction}"
        )

    confidence = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        confidence = float(np.max(probabilities))

    return prediction, confidence


# --------------------------------------------------
# SEQUENCE / FINITE STATE MACHINE
# --------------------------------------------------

def load_progress():

    if not STATE_PATH.exists():
        return "empty"

    try:
        with open(STATE_PATH, "r", encoding="utf-8") as file:
            data = json.load(file)

        state = data.get("current_state", "empty")

        if state not in SEQUENCE:
            return "empty"

        return state

    except (OSError, json.JSONDecodeError):
        return "empty"


def save_progress(state):

    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "current_state": state,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    with open(STATE_PATH, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def update_sequence(current_state, prediction):

    if prediction == "invalid":
        return current_state, False, "Invalid LEGO configuration!"

    expected = NEXT_STATE[current_state]

    # Already at the current stage
    if prediction == current_state:
        return current_state, True, "Current stage confirmed."

    # Correct next stage
    if prediction == expected:
        return prediction, True, "Correct next step!"

    # Any other state is out of order
    return current_state, False, (
        f"Wrong sequence! Expected: {expected or 'assembly complete'}, "
        f"detected: {prediction}"
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Recognize one LEGO assembly step."
    )

    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset assembly progress to empty."
    )

    parser.add_argument(
        "--rotate-180",
        action="store_true",
        help="Rotate the camera image by 180 degrees."
    )

    args = parser.parse_args()

    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)

    if args.reset:
        save_progress("empty")
        print("Assembly progress reset to EMPTY.")
        return 0

    start_time = time.perf_counter()

    try:
        print("\n--- LEGO ASSEMBLY RECOGNITION ---")

        # 1. Load trained model
        model = load_model()

        # 2. Load previous assembly state
        current_state = load_progress()

        print(f"Previous state: {current_state}")

        # 3. Capture image
        print("Capturing image...")
        image = capture_image(args.rotate_180)

        # 4. Classify
        print("Classifying LEGO assembly...")
        prediction, confidence = classify_image(model, image)

        # 5. Update sequence
        new_state, valid, message = update_sequence(
            current_state,
            prediction
        )

        if valid:
            save_progress(new_state)

        # 6. Calculate progress
        progress = (
            SEQUENCE.index(new_state) / (len(SEQUENCE) - 1)
        ) * 100

        elapsed = time.perf_counter() - start_time

        # 7. Display results
        print("\n--- RESULTS ---")
        print(f"Detected state: {prediction}")
        print(f"Current state:  {new_state}")
        print(f"Sequence:       {message}")
        print(f"Progress:       {progress:.0f}%")

        if confidence is not None:
            print(f"Confidence:     {confidence * 100:.1f}%")

        print(f"Processing time: {elapsed:.3f} seconds")
        print(f"Image saved:     {IMAGE_PATH}")

        if new_state == "stage_3":
            print("\nASSEMBLY COMPLETED SUCCESSFULLY!")

        return 0

    except Exception as error:
        print(f"\nERROR: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
