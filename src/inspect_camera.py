#!/usr/bin/env python3
"""Inspect Raspberry Pi camera framing, focus, exposure and latency."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from picamera2 import Picamera2


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect camera image quality.")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--warmup", type=float, default=2.0)
    parser.add_argument("--output", type=Path, default=Path("camera_inspection.jpg"))
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()

    if args.width <= 0 or args.height <= 0 or args.warmup < 0:
        raise SystemExit("Width/height must be positive and warmup cannot be negative.")

    camera = Picamera2()
    started = False
    try:
        camera.configure(camera.create_still_configuration(
            main={"size": (args.width, args.height), "format": "RGB888"}
        ))
        camera.start()
        started = True
        print("Camera started. Waiting for focus/exposure...")
        time.sleep(args.warmup)
        start = time.perf_counter()
        rgb = camera.capture_array("main")
        capture_ms = (time.perf_counter() - start) * 1000.0
        metadata = camera.capture_metadata()
    finally:
        if started:
            camera.stop()
        camera.close()

    if rgb is None or rgb.size == 0:
        raise SystemExit("Camera returned an empty image.")

    # Camera is mounted upside down: rotate 180 degrees before processing/saving.
    rgb = cv2.rotate(rgb, cv2.ROTATE_180)

    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(args.output), bgr):
        raise SystemExit(f"Could not save image to {args.output}")

    print("\\n--- Camera inspection ---")
    print(f"Image size:       {rgb.shape[1]} x {rgb.shape[0]}")
    print(f"Capture latency:  {capture_ms:.1f} ms")
    print(f"Mean brightness:  {brightness:.1f}/255")
    print(f"Contrast (std):   {contrast:.1f}")
    print(f"Sharpness score:  {sharpness:.1f}")
    for key in ("AfState", "LensPosition", "ExposureTime", "AnalogueGain", "ColourGains"):
        if key in metadata:
            print(f"{key}: {metadata[key]}")
    print(f"Saved rotated image: {args.output}")

    if not args.no_display:
        try:
            cv2.imshow("Camera inspection - press any key to close", bgr)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error:
            print("No graphical display available; inspect the saved image.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
