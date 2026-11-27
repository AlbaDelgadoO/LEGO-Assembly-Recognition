# LEGO Assembly Step Recognition (Raspberry Pi + NoIR Camera Module 3)

**Course:** Pervasive Computing: Design and Development and Systems and Environments (2026W)  
**Institution:** Institute of Pervasive Computing, Johannes Kepler University (JKU) Linz  
**Assignment:** Assignment 3 – LEGO Assembly Recognition  

---

## 1. Project Overview

This project implements a discrete LEGO assembly state recognition and progress-tracking pipeline on a **Raspberry Pi** equipped with a **Camera Module 3 (NoIR)**. The system captures still side-view images of the build setup against a plain background, extracts visual features (HSV color distribution, spatial grid, saturation mask, hue shares, staircase height/position silhouette, and edge/contour cues), classifies the current state with a trained `RandomForestClassifier`, and updates build progress through a finite state machine (FSM) run over SSH.

All data collection, feature extraction, training, and classification run locally on the Raspberry Pi without external datasets, pre-trained deep learning models, or network dependencies.

---

## 2. Assembly States & Target Sequence

### Assembly States
We define **3 valid build stages** plus **`empty`** and **`invalid`** states:

1. **`empty`**: Clean workspace / surface with no bricks placed.
2. **`stage_1`**: Base pink/purple brick placed on the lower level[cite: 2].
3. **`stage_2`**: Blue brick stacked above and slightly offset to the right of the pink/purple brick, forming a step[cite: 1].
4. **`stage_3`**: Final valid assembly stage.
5. **`invalid`**: Any non-target or erroneous configuration (e.g., wrong color, wrong position/level, missing/extra brick, or out-of-order placement).

### Target Build Sequence
To complete the assembly cleanly, states must advance in exact order from `empty`:

`empty` → `stage_1` → `stage_2` → `stage_3`

### Setup & Safety Protocol
- **Camera & Framing:** Fixed side-view mount at roughly 20–30 cm distance against a plain background (light surface below and dark grey wall/backdrop above), with consistent framing, focus, and exposure[cite: 1, 2].
- **Session Separation:** Training and test images are captured in separate sessions, rebuilding and disassembling the LEGO structure between shots/sessions to avoid leakage and overfitting to identical frames.
- **Safety:** Performed while seated on a stable surface with cables clear and sufficient slack.

---

## 3. Hardware & Software Requirements

### Hardware
- Raspberry Pi running Raspberry Pi OS
- Raspberry Pi Camera Module 3 (NoIR) with a stable mount and plain background[cite: 1, 2]

### Software Dependencies
Ensure the Python environment has the required libraries installed:
- `picamera2`
- `numpy`
- `opencv-python-headless`
- `scikit-learn`
- `joblib`

---

## 4. Repository Structure

```text
.
├── data/
│   ├── train/                  # Labeled training images per state (10 per state, separate session)
│   └── test/                   # Labeled test images per state (5 per state, separate session)
├── models/
│   └── trained_model.pkl       # Trained RandomForestClassifier artifact
├── src/
│   ├── inspect_camera.py       # Script to check framing, focus, exposure, and capture latency
│   ├── capture_dataset.py      # CLI tool to capture labeled images into train/test folders
│   ├── features.py             # Image resizing and HSV/spatial/silhouette/edge feature extraction (31 features)
│   ├── train.py                # Model training, test evaluation, and timing report
│   └── live_step.py            # Single-shot capture, classification, FSM update, and timing printout
└── README.md