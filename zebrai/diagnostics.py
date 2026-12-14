"""Offline smoke test run by the packaged executable, outside the source tree."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback

from . import __version__
from .config import MODEL_SHA256, defaults


def self_test(report: Path):
    result = {"version": __version__, "ok": False}
    try:
        import tkinter as tk
        import cv2
        import numpy as np
        from .desktop import Desktop
        from .calibrate import photo
        from .geometry import Calibration
        from .session import run

        root = tk.Tk()
        try:
            root.withdraw()
            ui = Desktop(root)
            preview = photo(np.zeros((32, 32, 3), np.uint8))
            root.update()
            result["tk"] = root.tk.call("info", "patchlevel")
            if preview.width() != 32 or __version__ not in ui.root.title():
                raise RuntimeError("Failed to render Tk desktop")
        finally:
            root.destroy()

        with TemporaryDirectory(prefix="zebrAI test ") as temp:
            path = Path(temp) / "sample.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
            try:
                if not writer.isOpened():
                    raise RuntimeError("Cannot create AVI")
                for i in range(3):
                    writer.write(np.full((120, 160, 3), 100 + i, np.uint8))
            finally:
                writer.release()
            cfg = defaults()
            cfg["paths"].update(video_path=str(path), output_base_path=temp)
            cfg["features"]["save_preview_video"] = True
            cal = Calibration([(0, 0), (159, 0), (159, 119), (0, 119)])
            test = run(cfg, cal)
            folder = test.folder
            meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
            result.update(model_sha256=meta["model_sha256"], samples=test.summary["samples"])
            if result["model_sha256"] != MODEL_SHA256 or result["samples"] != 3:
                raise RuntimeError("Unexpected model or frame count")
            for name in (
                "tracks.csv",
                "timeline_chart.png",
                "heatmap_last_frame.png",
                "summary.json",
            ):
                if not (folder / name).stat().st_size:
                    raise RuntimeError(f"Empty export: {name}")
            cap = cv2.VideoCapture(str(folder / f"{folder.name}.mp4"))
            try:
                if not cap.read()[0]:
                    raise RuntimeError("Cannot decode exported MP4")
            finally:
                cap.release()
            result["ok"] = True
    except Exception:
        result["error"] = traceback.format_exc()
    report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not result["ok"]:
        raise SystemExit(1)
