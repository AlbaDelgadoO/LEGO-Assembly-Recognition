# Assignment 3: LEGO Assembly Step Recognition on Raspberry Pi

## Overview
This project recognizes discrete assembly states of a LEGO build from a fixed side-view Raspberry Pi Camera Module 3 and tracks build progress through a finite-state machine (FSM) over SSH.

## Assembly States & Rules
- `empty`: Empty build plate / workspace.
- `stage_1`: Base layer placed (e.g., 2 red 2x4 bricks side-by-side at level 1).
- `stage_2`: Second level added (e.g., 1 blue 2x4 brick centered on top at level 2).
- `stage_3`: Final cap added (e.g., 1 yellow 2x2 brick on the left side at level 3).
- `invalid`: Wrong piece count, wrong color, wrong alignment/offset, or out-of-order placement.

## Project Structure
- `src/inspect_camera.py`: Verifies camera framing, focus, exposure, and capture time.
- `src/capture_dataset.py`: Captures labeled images into `data/train` and `data/test`.
- `src/features.py`: Crops the region of interest (ROI) and extracts color, vertical/horizontal spatial distribution, and shape/edge features.
- `src/train.py`: Trains the classifier on `data/train`, evaluates on `data/test`, and saves `models/lego_classifier.joblib`.
- `src/live_step.py`: Captures a single still frame, classifies the state, updates the assembly FSM, and prints state, step, and timing.

## Setup & Usage
1. Inspect camera framing and latency:
   `python3 src/inspect_camera.py`
2. Capture dataset (separate train and test sessions):
   `python3 src/capture_dataset.py --split train --state stage_1 --count 10`
3. Train and evaluate classifier:
   `python3 src/train.py`
4. Run live step recognition (captures one image per trigger):
   `python3 src/live_step.py`
