"""Audit 2.0 CSV/JSON measurements independently of YOLO and video decoding."""

from collections import Counter
import csv
import json
from math import fsum, isclose, hypot
from pathlib import Path
import sys


def check(folder):
    folder = Path(folder)
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    settings = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    cfg = settings["config"]
    with (folder / "tracks.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    def require(valid, field):
        if not valid:
            raise ValueError(f"{folder} · {field}")

    def same(a, b, field):
        require(isclose(float(a), float(b), abs_tol=1e-8), field)

    require(settings["status"] in ("complete", "stopped"), "run status")
    require(len(rows) == summary["samples"], "sample count")
    require(Counter(r["status"] for r in rows) == summary["status_counts"], "counts")
    previous = None
    distance = observed = top = freeze = 0.0
    speeds = []
    ppm = cfg["tank"]["scale_factor"] * cfg["image_processing"]["resize_factor"]
    same(ppm, settings["effective_px_per_mm"], "scale")
    for i, r in enumerate(rows):
        frame = int(r["frame_id"])
        require(frame == i * cfg["recording"]["skip_frames"], "frame order")
        if previous:
            require(float(r["timestamp_s"]) > float(previous["timestamp_s"]), "timestamp order")
        if r["status"] == "detected":
            for k in ("x", "y"):
                same(float(r[k + "_px"]) / ppm, r[k + "_mm"], f"{frame} {k}")
        pair = previous is not None and r["status"] == previous["status"] == "detected"
        require(bool(r["interval_s"]) == pair, f"{frame} interval")
        if pair:
            dt = float(r["timestamp_s"]) - float(previous["timestamp_s"])
            d = hypot(*(float(r[k]) - float(previous[k]) for k in ("x_mm", "y_mm")))
            same(dt, r["interval_s"], "dt")
            same(d, r["distance_mm"], "distance")
            same(d / dt, r["raw_speed_mm_s"], "raw speed")
            speeds.append(float(r["speed_mm_s"]))
            distance += d
            observed += dt
            if r["is_top"] == "True":
                top += dt
            if r["is_freezing"] == "True":
                freeze += dt
        previous = r
    for field, v in (
        ("observed_s", observed),
        ("total_displacement_mm", distance),
        ("freeze_time", freeze),
        ("top_time", top),
        ("avg_speed_mm_s", fsum(speeds) / max(1, len(speeds))),
    ):
        if field in summary:
            same(v, summary[field], field)
    for k in ("freeze", "top"):
        if k + "_times" not in summary:
            continue
        times = summary[k + "_times"]
        require(len(times) == summary[k + "_frequency"], k + " frequency")
        threshold = cfg["freeze_detection"][k + "_duration_threshold"]
        require(all(end - start + 1e-9 >= threshold for start, end in times), k + " duration")
        if k == "freeze":
            same(fsum(b - a for a, b in times), freeze, "freeze intervals")
    print(folder, len(rows), summary["status_counts"], "OK")


if __name__ == "__main__":
    if not sys.argv[1:]:
        sys.exit("python -m scripts.check_results results/<run> ...")
    for path in sys.argv[1:]:
        check(path)
