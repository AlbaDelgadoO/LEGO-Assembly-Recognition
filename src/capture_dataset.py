#!/usr/bin/env python3
"""Capture labeled LEGO images into data/{train,test}/{label}/."""
from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
from picamera2 import Picamera2

LABELS = ("empty", "stage_1", "stage_2", "stage_3", "invalid")
SPLITS = ("train", "test")


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture labeled LEGO dataset images.")
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--label", required=True, choices=LABELS)
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--prefix", default="lego")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()

    count = args.count if args.count is not None else (10 if args.split == "train" else 5)
    if count < 1 or args.interval < 0 or args.width <= 0 or args.height <= 0:
        raise SystemExit("Count/dimensions must be positive and interval cannot be negative.")

    destination = args.output / args.split / args.label
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Split: {args.split} | Label: {args.label} | Images: {count}")
    print(f"Destination: {destination.resolve()}")
    print("Prepare the correct LEGO state, camera position and lighting.")
    if not args.yes and input("Press Enter to start, or type q to cancel: ").strip().lower() == "q":
        print("Cancelled.")
        return 0

    camera = Picamera2()
    started = False
    saved = 0
    try:
        camera.configure(camera.create_still_configuration(
            main={"size": (args.width, args.height), "format": "RGB888"}
        ))
        camera.start()
        started = True
        time.sleep(2.0)

        for index in range(count):
            print(f"Capture {index + 1}/{count} in 2 seconds...")
            time.sleep(2.0)
            rgb = camera.capture_array("main")
            if rgb is None or rgb.size == 0:
                print("Warning: empty frame; skipping.")
                continue

            # Camera is mounted upside down: rotate 180 degrees before saving.
            rgb = cv2.rotate(rgb, cv2.ROTATE_180)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"{args.prefix}_{args.label}_{timestamp}_{index + 1:03d}.jpg"
            path = destination / filename
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                saved += 1
                print(f"Saved ({saved}/{count}): {path}")
            else:
                print(f"Warning: could not write {path}")

            if not args.no_display:
                try:
                    cv2.imshow("Dataset capture - press q to stop", bgr)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("Capture stopped by user.")
                        break
                except cv2.error:
                    print("Preview unavailable; continuing without it.")
                    args.no_display = True

            if index < count - 1 and args.interval:
                time.sleep(args.interval)
    finally:
        if started:
            camera.stop()
        camera.close()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

    print(f"\\nFinished: {saved} image(s) saved in {destination}")
    return 0 if saved else 1


if __name__ == "__main__":
    raise SystemExit(main())
