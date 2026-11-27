from pathlib import Path
import cv2
import numpy as np

# Assembly classes matching dataset folders and FSM states
CLASSES = ["empty", "stage_1", "stage_2", "stage_3", "invalid"]
MODEL_PATH = Path("models/lego_classifier.pkl")

# Fixed small resolution for fast, consistent feature extraction on Raspberry Pi
RESIZE_DIM = (160, 120)

# Spatial grid: 2 rows (lower vs. upper height) x 2 columns (left vs. right step)
GRID_ROWS = 2
GRID_COLS = 2

# Minimum HSV saturation to treat a pixel as active brick rather than neutral background
SAT_THRESHOLD = 45.0


def preprocess_image(image_bgr: np.ndarray) -> np.ndarray:
    """Resize the full frame to a fixed resolution without a fixed ROI crop."""
    return cv2.resize(image_bgr, RESIZE_DIM, interpolation=cv2.INTER_AREA)


def extract_features_from_image(image_bgr: np.ndarray) -> np.ndarray:
    """
    Extract color, spatial position, pink/orange hue shares, staircase silhouette,
    and edge/contour features from the full resized frame (no ROI crop).
    """
    frame = preprocess_image(image_bgr)
    h, w = frame.shape[:2]

    # Convert BGR frame to HSV (Hue: 0..179, Saturation: 0..255, Value: 0..255) and grayscale
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]

    features: list[float] = []

    # 1. Global color statistics across the full frame (mean and spread per HSV channel)
    for c in range(3):
        channel = hsv[:, :, c]
        features.append(float(np.mean(channel)))
        features.append(float(np.std(channel)))

    # 2. Spatial grid (2x2): mean HSV per cell to capture vertical level and horizontal offset
    cell_h = h // GRID_ROWS
    cell_w = w // GRID_COLS
    for r in range(GRID_ROWS):
        for col in range(GRID_COLS):
            cell = hsv[r * cell_h : (r + 1) * cell_h, col * cell_w : (col + 1) * cell_w]
            for c in range(3):
                features.append(float(np.mean(cell[:, :, c])))

    # 3. Active brick mask based on saturation (filters out neutral wall/table background)
    active_mask = (sat > SAT_THRESHOLD).astype(np.uint8)
    active_bool = active_mask > 0

    total_active = float(np.mean(active_mask))
    top_active = float(np.mean(active_mask[: h // 2, :]))
    bottom_active = float(np.mean(active_mask[h // 2 :, :]))
    # Upper-to-lower active ratio increases when a second brick is stacked on top
    height_ratio = top_active / (bottom_active + 1e-6)
    features.extend([total_active, top_active, bottom_active, height_ratio])

    # 4. Share of active pixels in orange vs. pink/purple/magenta hue bands (OpenCV Hue 0..179)
    # Note: NoIR sensors can shift hues slightly; adjust ranges if needed after inspecting frames.
    if np.any(active_bool):
        active_hues = hue[active_bool]
        orange_share = float(np.mean((active_hues >= 8.0) & (active_hues <= 28.0)))
        pink_purple_share = float(np.mean((active_hues >= 120.0) & (active_hues <= 175.0)))
    else:
        orange_share = 0.0
        pink_purple_share = 0.0
    features.extend([orange_share, pink_purple_share])

    # 5. Silhouette features: bounding box width/height and centroid (captures staircase growth)
    ys, xs = np.where(active_bool)
    if len(xs) > 0 and len(ys) > 0:
        bbox_w = float(xs.max() - xs.min() + 1) / float(w)
        bbox_h = float(ys.max() - ys.min() + 1) / float(h)
        mean_x = float(np.mean(xs)) / float(w)
        mean_y = float(np.mean(ys)) / float(h)
    else:
        bbox_w = 0.0
        bbox_h = 0.0
        mean_x = 0.5
        mean_y = 0.5
    features.extend([bbox_w, bbox_h, mean_x, mean_y])

    # 6. Edges and contours for brick boundaries and layout structure
    edges = cv2.Canny(gray, 50, 150)
    features.append(float(np.mean(edges > 0)))

    contours, _ = cv2.findContours(active_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    num_contours = float(len(contours))
    max_area = float(max((cv2.contourArea(c) for c in contours), default=0.0)) / float(h * w)
    features.extend([num_contours, max_area])

    return np.asarray(features, dtype=np.float32)


def extract_features(image_path: str | Path) -> np.ndarray:
    """Read an image file from disk and extract its feature vector."""
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return extract_features_from_image(image_bgr)