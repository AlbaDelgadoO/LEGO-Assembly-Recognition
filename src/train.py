import sys
import time
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Allow importing features.py whether run from project root or src/
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import features  # noqa: E402

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
MODEL_FILENAME = "trained_model.pkl"


def load_dataset_split(split_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load labeled images from a split folder (data/train or data/test)."""
    X_rows: list[np.ndarray] = []
    y_labels: list[str] = []

    for label in features.CLASSES:
        label_dir = split_dir / label
        if not label_dir.is_dir():
            continue

        image_files = sorted(
            p for p in label_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for img_path in image_files:
            feat_vec = features.extract_features(img_path)
            X_rows.append(feat_vec)
            y_labels.append(label)

    if not X_rows:
        return np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=str)

    return np.vstack(X_rows), np.asarray(y_labels)


def print_class_counts(name: str, y: np.ndarray) -> None:
    """Print image count per class for quick dataset sanity checking."""
    print(f"\n[{name}] Total images: {len(y)}")
    for label in features.CLASSES:
        print(f"  {label:8s}: {int(np.sum(y == label))}")


def main() -> None:
    """Train on data/train, evaluate on data/test, log timings, and save model."""
    train_dir = PROJECT_ROOT / "data" / "train"
    test_dir = PROJECT_ROOT / "data" / "test"
    model_path = PROJECT_ROOT / "models" / MODEL_FILENAME
    model_path.parent.mkdir(parents=True, exist_ok=True)

    # Load train and test splits separately to avoid any leakage
    t0 = time.monotonic()
    X_train, y_train = load_dataset_split(train_dir)
    X_test, y_test = load_dataset_split(test_dir)
    load_elapsed = time.monotonic() - t0

    if len(X_train) == 0:
        print("Error: no training images found in data/train/.")
        return

    print_class_counts("TRAIN", y_train)
    if len(X_test) > 0:
        print_class_counts("TEST", y_test)

    print(f"\nFeature vector length: {X_train.shape[1]}")
    print(f"Feature extraction & loading time: {load_elapsed:.3f}s")

    # Train classifier strictly on training data
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    t_train = time.monotonic()
    clf.fit(X_train, y_train)
    train_elapsed = time.monotonic() - t_train
    print(f"Training time: {train_elapsed:.3f}s")

    # Evaluate on separate test split
    if len(X_test) > 0:
        t_pred = time.monotonic()
        y_pred = clf.predict(X_test)
        pred_elapsed = time.monotonic() - t_pred
        per_img_ms = (pred_elapsed / len(X_test)) * 1000.0

        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred, labels=features.CLASSES)

        print(f"\nTest accuracy: {acc:.3f} ({acc * 100:.1f}%)")
        print(f"Test prediction time: {pred_elapsed:.3f}s ({per_img_ms:.1f} ms/image)")
        print("\nConfusion matrix (rows = true, cols = predicted):")
        print("Classes:", features.CLASSES)
        print(cm)
        print("\nClassification report:")
        print(classification_report(y_test, y_pred, labels=features.CLASSES, zero_division=0))
    else:
        print("\nWarning: no test images found in data/test/.")

    # Save trained model artifact as .pkl for live single-shot inference
    joblib.dump(clf, model_path)
    print(f"Saved trained model to: {model_path}")


if __name__ == "__main__":
    main()