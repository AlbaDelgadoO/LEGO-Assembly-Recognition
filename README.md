# LEGO Assembly Step Recognition (Raspberry Pi + Camera Module 3)

**Course:** Pervasive Computing: Design and Development and Systems and Environments (2026W)  
**Institution:** Institute of Pervasive Computing, Johannes Kepler University (JKU) Linz  
**Assignment:** Assignment 3 – LEGO Assembly Recognition  

---

## 1. Project Overview

This project implements a discrete LEGO assembly state recognition and progress-tracking pipeline on a **Raspberry Pi 4** equipped with a **Camera Module 3**. The system captures still side-view images of a build plate against a plain background, extracts visual features (color distribution, spatial layout across levels/positions, and structural cues), classifies the current assembly state using a custom-trained machine learning model, and tracks build progress through a finite state machine (FSM) invoked over SSH.

All data collection, feature extraction, training, and classification run locally on the Raspberry Pi without external datasets, pre-trained deep learning models, or network dependencies.

---

## 2. Assembly States & Target Sequence

### Assembly States
We define **3 valid build stages** plus **`empty`** and **`invalid`** states (using at least 4 bricks, 2 colors, 2 levels/positions, and spatial/structural properties beyond simple color counts):

1. **`empty`**: Clean build plate / workspace with no bricks placed.
2. **`stage_1`**: Base layer placed on the build plate (e.g., two red bricks aligned at the bottom level).
3. **`stage_2`**: Second level added above the base layer (e.g., a blue brick stacked on top of the base).
4. **`stage_3`**: Final assembly state completed (e.g., a yellow brick placed on the upper/right position).
5. **`invalid`**: Any non-target or erroneous configuration (e.g., wrong color, wrong position/level, missing/extra brick, or out-of-order placement).

### Target Build Sequence
To complete the assembly cleanly, states must advance in exact order from `empty`:

$$\text{empty} \longrightarrow \text{stage\_1} \longrightarrow \text{stage\_2} \longrightarrow \text{stage\_3}$$

### Setup & Safety Protocol
- **Camera & Framing:** Fixed mount at roughly 20–30 cm distance providing a clear side view of the build plate against a plain white or grey background, with consistent framing, focus, and exposure.
- **Session Separation:** Training and test images are captured in separate sessions, rebuilding and disassembling the LEGO structure between sessions to prevent leakage and overfitting to identical snapshots.
- **Safety:** Performed while seated on a stable surface with cables clear and sufficient slack.

---

## 3. Hardware & Software Requirements

### Hardware
- Raspberry Pi 4 (4 GB RAM) running Raspberry Pi OS
- Raspberry Pi Camera Module 3 with a stable mount and plain background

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
│   ├── train/              # Labeled training images per state (min. ~10 per state, separate session)
│   └── test/               # Labeled test images per state (min. ~5 per state, separate session)
├── models/
│   └── lego_classifier.joblib  # Trained classifier and preprocessing/scaler artifact
├── src/
│   ├── inspect_camera.py   # Script to check framing, focus, exposure, and capture latency
│   ├── capture_dataset.py  # CLI tool to capture labeled images into train/test folders
│   ├── features.py         # ROI cropping and color, spatial, and structural feature extraction
│   ├── train.py            # Model training and session-separated test evaluation
│   └── live_step.py        # Single-shot capture, classification, FSM update, and timing printout
└── README.md
