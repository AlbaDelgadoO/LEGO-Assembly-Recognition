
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
import features


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

MODEL_PATH = PROJECT_ROOT / "models" / "trained_model.pkl"
STATE_PATH = PROJECT_ROOT / "models" / "progress_state.json"
IMAGE_PATH = PROJECT_ROOT / "data" / "live_capture.jpg"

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
# CAMERA
# --------------------------------------------------

def capture_image():

    camera = Picamera2()
    started = False

    try:
        config = camera.create_still_configuration(
            main={
                "size": (1280, 720),
                "format": "RGB888"
            }
        )

        camera.configure(config)
        camera.start()
        started = True

        time.sleep(2)

        image = camera.capture_array("main")

    finally:
        if started:
            camera.stop()
        camera.close()

    if image is None or image.size == 0:
        raise RuntimeError("Camera returned an empty image.")

    # Match capture_dataset.py exactly:
    # rotate 180 degrees and do not swap color channels.
    image = cv2.rotate(image, cv2.ROTATE_180)

    IMAGE_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(IMAGE_PATH), image):
        raise RuntimeError("Could not save captured image.")

    return IMAGE_PATH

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


def classify_image(model, image_path):
    X = features.extract_features(image_path)
    X = np.asarray(X, dtype=np.float32).reshape(1, -1)

    prediction = model.predict(X)[0]

    print("MODEL PREDICTION:", prediction)

    return prediction

# --------------------------------------------------
# REQUIRED SEQUENCE
# --------------------------------------------------

def check_prediction(prediction, next_index, failed):

    if failed:
        return next_index, True

    if prediction == "invalid":
        print("INVALID CONFIGURATION")
        return next_index, True

    # Ignore repeated detection of the previous correct step
    if next_index > 0 and prediction == SEQUENCE[next_index - 1]:
        return next_index, False

    if next_index < len(SEQUENCE):
        expected = SEQUENCE[next_index]

        if prediction == expected:
            print(f"OK: {prediction}")
            return next_index + 1, False

        print(f"ERROR: expected {expected}, detected {prediction}")
        return next_index, True

    return next_index, False


def show_final_result(next_index, failed):

    print("\n================================")
    print("       FINAL SEQUENCE RESULT")
    print("================================")

    if not failed and next_index == len(SEQUENCE):
        print("SEQUENCE COMPLETED SUCCESSFULLY!")
        print("All LEGO assembly steps were correct.")
    else:
        print("SEQUENCE FAILED!")

        if failed:
            print("An incorrect state was detected.")
        else:
            print("The sequence was not completed.")

        print(f"Steps completed: {next_index}/{len(SEQUENCE)}")

        if next_index < len(SEQUENCE):
            print(f"Missing step: {SEQUENCE[next_index]}")

    print("================================")

# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--rotate-180",
        action="store_true"
    )

    args = parser.parse_args()

    try:
        print("Loading trained model...")
        model = load_model()

        print("\nLEGO ASSEMBLY RECOGNITION")
        print("Required sequence:")
        print("empty -> stage1 -> stage2 -> stage3")
        print("invalid = sequence failure")
        print("\nPress ENTER to capture and predict.")
        print("Type q + ENTER to finish and check the result.")

        # Start a new sequence
        next_index = 0
        failed = False

        while True:

            command = input("\nPress ENTER to capture or q to finish: ").strip().lower()

            if command == "q":
                break

            try:
                image_path = capture_image()

                prediction = classify_image(model, image_path)

                next_index, failed = check_prediction(
                    prediction,
                    next_index,
                    failed
                )

                # Stop immediately if the sequence fails
                if failed:
                    print("\nSEQUENCE FAILED!")
                    break

                # Stop automatically when all steps are completed
                if next_index == len(SEQUENCE):
                    print("\nSEQUENCE COMPLETED SUCCESSFULLY!")
                    break

            except Exception as error:
                print(f"Recognition error: {error}")

        # Final result when user exits
        show_final_result(next_index, failed)

    except Exception as error:
        print(f"ERROR: {error}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
