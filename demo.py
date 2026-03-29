"""
demo.py — Run the Advanced Lane Detector on test images / videos.

Usage
─────
  python demo.py --mode image  --input  test_images/road.jpg
  python demo.py --mode video  --input  test_videos/highway.mp4
  python demo.py --mode synth           # runs on synthetic test frames
"""

import argparse
import os
import cv2
import numpy as np
from src.lane_detector import AdvancedLaneDetector


# ─────────────────── synthetic test scene generator ────────────────────────────

def make_synthetic_frame(h=540, w=960, weather="normal") -> np.ndarray:
    """
    Draws a perspective-correct road with dashed lane markings.
    Used when no real video is available.
    """
    frame = np.zeros((h, w, 3), dtype=np.uint8)

    # sky gradient
    for y in range(h // 2):
        v = int(120 - y * 0.3)
        frame[y, :] = (v + 20, v + 10, v)

    # road surface
    frame[h // 2:, :] = (60, 58, 55)

    # apply weather tinting
    if weather == "foggy":
        fog = np.ones_like(frame) * 200
        cv2.addWeighted(frame, 0.5, fog, 0.5, 0, frame)
    elif weather == "night":
        frame = (frame * 0.25).astype(np.uint8)
    elif weather == "rainy":
        frame = (frame * 0.7).astype(np.uint8)

    # left lane (dashed white)
    vp_x, vp_y = w // 2, int(h * 0.42)
    for dash in range(8):
        t0 = 0.55 + dash * 0.055
        t1 = t0 + 0.04
        x0 = int(vp_x + (w * 0.12 - vp_x) * t0)
        y0 = int(vp_y  + (h - vp_y) * t0)
        x1 = int(vp_x + (w * 0.12 - vp_x) * t1)
        y1 = int(vp_y  + (h - vp_y) * t1)
        cv2.line(frame, (x0, y0), (x1, y1), (220, 220, 220), 4)

    # right lane (solid yellow)
    prev = None
    for t in np.linspace(0.45, 1.0, 40):
        x = int(vp_x + (w * 0.88 - vp_x) * t)
        y = int(vp_y  + (h - vp_y) * t)
        if prev:
            cv2.line(frame, prev, (x, y), (0, 200, 220), 4)
        prev = (x, y)

    return frame


# ─────────────────────────────── main ──────────────────────────────────────────

def run_on_image(path: str, detector: AdvancedLaneDetector):
    frame = cv2.imread(path)
    if frame is None:
        print(f"[ERROR] Cannot read {path}")
        return
    result = detector.process_frame(frame)
    out_path = path.replace(".", "_detected.")
    cv2.imwrite(out_path, result.annotated)
    print(f"[✓] Saved → {out_path}")
    print(f"    Weather : {result.weather_mode}  |  Road: {result.road_wetness}")
    print(f"    Offset  : {result.lane_centre_offset_m:+.3f} m")
    print(f"    Warning : {result.departure_warning}")


def run_on_video(path: str, detector: AdvancedLaneDetector):
    out_path = path.replace(".", "_detected.")
    detector.process_video(path, out_path, show_live=False)
    print(f"[✓] Saved → {out_path}")


def run_synthetic(detector: AdvancedLaneDetector):
    os.makedirs("output", exist_ok=True)
    for weather in ["normal", "foggy", "night", "rainy"]:
        frame = make_synthetic_frame(weather=weather)
        result = detector.process_frame(frame)
        out = f"output/synth_{weather}.jpg"
        cv2.imwrite(out, result.annotated)
        print(f"[✓] {weather:8s}  offset={result.lane_centre_offset_m:+.3f} m  "
              f"warn={result.departure_warning}  road={result.road_wetness}  → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Advanced Lane Detector Demo")
    parser.add_argument("--mode",  choices=["image", "video", "synth"], default="synth")
    parser.add_argument("--input", default="", help="Path to image or video")
    args = parser.parse_args()

    detector = AdvancedLaneDetector()

    if args.mode == "synth":
        run_synthetic(detector)
    elif args.mode == "image":
        run_on_image(args.input, detector)
    elif args.mode == "video":
        run_on_video(args.input, detector)
