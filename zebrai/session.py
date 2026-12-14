"""Shared engine for desktop, command line and deterministic integration tests."""

from contextlib import closing
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import file_digest
from pathlib import Path
from threading import Event
from time import monotonic
import numpy as np

from . import __version__
from .behavior import Behavior
from .config import local_file, validate
from .detection import Detector, select
from .geometry import Tank
from .messages import Message
from .output import reserve, export, preview, write_json
from .video import camera_frames, file_frames, source, Movie


@dataclass
class Result:
    folder: Path
    number: int
    status: str
    summary: dict


def run(config, calibration, *, number=1, stop=None, display=None, notify=print, detector=None):
    """Calibration is either a Calibration or a callable taking the original first frame."""
    cfg = deepcopy(config)
    if not cfg["paths"]["use_camera"]:
        cfg["paths"]["video_path"] = str(local_file(cfg["paths"]["video_path"]))
    validate(cfg)
    stop = stop or Event()
    paths, rec = cfg["paths"], cfg["recording"]
    camera = paths["use_camera"]
    digest = None
    if detector is None:
        notify(Message("Loading YOLO", "加载模型"))
        detector = Detector(paths["model_path"])
        with detector.path.open("rb") as weights:
            digest = file_digest(weights, "sha256").hexdigest()
        paths["model_path"] = str(detector.path)
    if stop.is_set():
        return None
    with source(cfg) as (cap, first, fps):
        cal = calibration(first) if callable(calibration) else calibration
        if cal is None or stop.is_set():
            return None
        tank = Tank(cfg, cal, first.shape)
        if tank.trap:
            cfg["tank"]["trapezoid_side"] = cal.side
        state = Behavior(cfg, tank)
        heat = np.zeros(tank.mask.shape, np.float32)
        folder, number = reserve(paths, number)
        notify(str(folder))
        snapshot = deepcopy(cfg)
        if np.isinf(rec["max_record_time"]):
            snapshot["recording"]["max_record_time"] = None
        meta = dict(
            version=__version__,
            config=snapshot,
            calibration=asdict(cal),
            matrix=tank.matrix.tolist(),
            effective_px_per_mm=tank.ppm,
            division_y=tank.line,
            source_fps=fps,
            source_size=list(first.shape[1::-1]),
            model_sha256=digest,
            status="running",
        )
        manifest = folder / "run.json"
        write_json(manifest, meta)
        movie = Movie(folder / f"{folder.name}.mp4", fps / rec["skip_frames"])
        frames = (
            camera_frames(cap, fps, rec, stop, folder)
            if camera
            else file_frames(cap, first, fps, rec, stop)
        )
        last = None
        next_preview = 0.0
        next_report = 0.0
        error = None
        try:
            with closing(frames):
                for index, t, raw in frames:
                    if monotonic() >= next_report:
                        notify(
                            Message(
                                f"{folder.name} · {t:.1f} s · frame {index}",
                                f"{folder.name} · {t:.1f} 秒 · 第 {index} 帧",
                            )
                        )
                        next_report = monotonic() + 10
                    if raw is None:
                        row = state.add(index, t, None, 0, "dropped")
                        if cfg["features"]["save_preview_video"]:
                            blank = np.zeros((*tank.mask.shape, 3), np.uint8)
                            movie.write(preview(blank, cfg, state, row, heat))
                        continue
                    last = tank.warp(raw)
                    boxes = detector(last)
                    selected = select(boxes, tank, state.previous)
                    row = state.add(
                        index, t, selected, len(boxes), "outside" if boxes else "missing"
                    )
                    if state.previous:
                        heat[int(selected.y), int(selected.x)] += 1
                    show = display is not None and monotonic() >= next_preview
                    save = cfg["features"]["save_preview_video"]
                    if save or show:
                        annotated = preview(last, cfg, state, row, heat)
                        if save:
                            movie.write(annotated)
                        if show:
                            display(annotated)
                            next_preview = monotonic() + 1 / cfg["preview_settings"]["preview_fps"]
        except KeyboardInterrupt:
            stop.set()
        except Exception as exc:
            error = exc
        finally:
            movie.close()
    try:
        notify(Message("Saving results", "正在保存结果"))
        summary = export(folder, cfg, state, last, heat)
        if error:
            raise error
        meta["status"] = "stopped" if stop.is_set() else "complete"
        return Result(folder, number, meta["status"], summary)
    except Exception as exc:
        meta.update(status="failed", error=str(exc))
        raise
    finally:
        write_json(manifest, meta)
