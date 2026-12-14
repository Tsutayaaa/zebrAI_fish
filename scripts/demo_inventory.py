"""Non-destructive inventory of the original demo collection. Optional local YOLO smoke test."""

from pathlib import Path
import csv
import argparse
import sys
import cv2
import numpy as np
from zebrai.config import defaults, local_file
from zebrai.detection import Detector


def role(path):
    if path.suffix.lower() in (".avi", ".mp4"):
        if path.stem.endswith(("03", "Heatmap")) and path.stem.startswith(
            "AP Interaction Test NTT"
        ):
            return "historical_overlay"
        return "video_candidate"
    if path.stem in ("heatmap_last_frame", "track_last_frame"):
        return "historical_result"
    if path.name.startswith(("20250110_", "ae6e446ba")):
        return "negative_candidate"
    if path.stem.startswith("屏幕截图"):
        return "screenshot"
    return "tank_image"


def scan(path, model):
    row = [str(path), role(path)]
    try:
        actual = local_file(path)
    except ValueError:
        return row + ["lfs_pointer", "", "", "", "", ""]
    status = "decoded" if actual == path.resolve() else "restored"
    path = actual
    if path.suffix.lower() in (".avi", ".mp4"):
        cap = cv2.VideoCapture(str(path))
        try:
            n = 0
            while cap.grab():
                n += 1
            return row + [
                status if n else "unreadable",
                int(cap.get(3)),
                int(cap.get(4)),
                n,
                "",
                "",
            ]
        finally:
            cap.release()
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return row + ["unreadable", "", "", "", "", ""]
    data = row + ["decoded", img.shape[1], img.shape[0], 1]
    if model is not None and row[1] != "historical_result":
        detections = model(img)
        return data + [len(detections), max((b.confidence for b in detections), default="")]
    return data + ["", ""]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--detect-images", action="store_true")
    args = parser.parse_args()
    model = Detector(defaults()["paths"]["model_path"]) if args.detect_images else None
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["path", "role", "status", "width", "height", "frames", "boxes", "max_confidence"]
    )
    for p in sorted(Path("_DemoTest").rglob("*")):
        if p.suffix.lower() in {".avi", ".mp4", ".png", ".jpg", ".jpeg"}:
            writer.writerow(scan(p, model))


if __name__ == "__main__":
    main()
