"""Experiment defaults and validation for source and bundled runs."""

from copy import deepcopy
from math import isfinite
from hashlib import file_digest
from pathlib import Path
import re
import sys
from .messages import Message

MODEL_NAME = "zebrafish_AI_v1.3.pt"
MODEL_SHA256 = "9e8fc40be97addb969910264e4ef4859c745033396afd499d696822955b4eeaa"


def model_file():
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    return root / MODEL_NAME


def default_output():
    if getattr(sys, "frozen", False):
        return Path.home() / "zebrAI_fish" / "results"
    return Path("results")


CONFIG = {
    "paths": {
        "video_path": "",
        "model_path": MODEL_NAME,
        "output_base_path": "",
        "video_output_name": "Untitled",
        "use_camera": False,
        "camera_index": 0,
    },
    "features": {
        "save_preview_video": False,
        "calculate_top_time": True,
        "calculate_speed": True,
        "calculate_total_displacement": True,
        "calculate_freeze_time": True,
        "generate_heatmap": True,
        "generate_trajectory": True,
        "generate_timeline": True,
        "generate_speed_plot": True,
    },
    "preview_settings": {
        "preview_heatmap": False,
        "preview_trajectory": True,
        "trajectory_length": 10,
        "preview_scale": 0.8,
        "preview_fps": 10,
    },
    "tank": {
        "tank_shape": "rectangle",
        "scale_factor": 5,
        "trapezoid": {"real_width_top_mm": 270, "real_width_bottom_mm": 220, "real_height_mm": 145},
        "rectangle": {"real_width_mm": 200, "real_height_mm": 200},
    },
    "image_processing": {
        "heatmap_kernel_size": (61, 61),
        "heatmap_alpha": 0.4,
        "frame_alpha": 0.6,
        "background_color": (0, 0, 0),
        "add_filename_to_image": True,
        "font_scale": 0.7,
        "font_color": (255, 255, 255),
        "font_thickness": 2,
        "resize_factor": 0.6,
    },
    "freeze_detection": {
        "freeze_speed_threshold": 10.0,
        "freeze_displacement_threshold": 2.0,
        "freeze_wh_change_threshold": 5.0,
        "freeze_confidence_threshold": 0.8,
        "freeze_duration_threshold": 1.5,
        "top_duration_threshold": 1.5,
        "window_size": 5,
    },
    "recording": {
        "max_record_time": 300,
        "skip_frames": 1,
        "save_raw_video": True,
    },
}


def defaults():
    cfg = deepcopy(CONFIG)
    cfg["paths"].update(model_path=str(model_file()), output_base_path=str(default_output()))
    return cfg


def local_file(name, model=False):
    path = Path(name).expanduser()
    if model and path == Path(MODEL_NAME):
        path = model_file()
    if not path.is_file():
        raise FileNotFoundError(Message(f"File not found → {path}", f"文件不存在 → {path}"))
    with path.open("rb") as f:
        if f.read(42).startswith(b"version https://git-lfs.github.com/spec"):
            # A user may select a pointer from _DemoTest. Only use a local
            # restored copy when its content matches the original object ID.
            restored = Path(__file__).resolve().parents[1] / "results" / "restored" / path.name
            if not model and restored.is_file():
                f.seek(0)
                pointer = f.read(1024)
                with restored.open("rb") as media:
                    oid = file_digest(media, "sha256").hexdigest()
                if f"oid sha256:{oid}".encode() in pointer.splitlines():
                    return restored
            raise ValueError(
                Message(
                    f"Download the original file for Git LFS pointer {path.name}.",
                    f"{path.name} 是 Git LFS 指针，请获取原文件。",
                )
            )
    return path.resolve()


def validate(cfg):
    """Reject invalid inputs before acquiring a camera or creating any files."""
    p, t, im, fr, rec, prev = (
        cfg[k]
        for k in (
            "paths",
            "tank",
            "image_processing",
            "freeze_detection",
            "recording",
            "preview_settings",
        )
    )
    name = p["video_output_name"]
    if (
        not name.strip()
        or name in (".", "..")
        or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
        or name.endswith((".", " "))
    ):
        raise ValueError(
            Message(
                "Enter a group name without paths or special characters.",
                "请输入组名，不能包含路径或特殊字符。",
            )
        )
    if t["tank_shape"] not in ("rectangle", "trapezoid"):
        raise ValueError("tank_shape")
    if not p["use_camera"]:
        local_file(p["video_path"])
    for k, v in {
        **t[t["tank_shape"]],
        "scale_factor": t["scale_factor"],
        "font_scale": im["font_scale"],
        **fr,
        "preview_fps": prev["preview_fps"],
        "preview_scale": prev["preview_scale"],
    }.items():
        if k in (
            "freeze_confidence_threshold",
            "freeze_duration_threshold",
            "top_duration_threshold",
        ):
            if not isfinite(v) or v < 0:
                raise ValueError(k)
        elif not isfinite(v) or v <= 0:
            raise ValueError(k)
    for k, v in (
        ("skip_frames", rec["skip_frames"]),
        ("window_size", fr["window_size"]),
        ("trajectory_length", prev["trajectory_length"]),
        ("font_thickness", im["font_thickness"]),
        ("camera_index", p["camera_index"]),
    ):
        if type(v) is not int or v < (0 if k == "camera_index" else 1):
            raise ValueError(k)
    if not 0 < im["resize_factor"] <= 1:
        raise ValueError(
            Message("Resize factor must be in (0, 1].", "分辨率缩放因子须在 (0, 1] 范围内。")
        )
    if not rec["max_record_time"] > 0:
        raise ValueError(Message("Recording time must be positive.", "录制时长须大于零。"))
    for k in ("heatmap_alpha", "frame_alpha", "freeze_confidence_threshold"):
        if not 0 <= (fr if k in fr else im)[k] <= 1:
            raise ValueError(k)
    kernel = im["heatmap_kernel_size"]
    if len(kernel) != 2 or any(type(n) is not int or n <= 0 or n % 2 == 0 for n in kernel):
        raise ValueError(
            Message(
                "Enter two positive odd numbers for the heatmap kernel, e.g. 61,61.",
                "热图核需两个正奇数，例如 61,61。",
            )
        )
    trap = t["trapezoid"]
    if t["tank_shape"] == "trapezoid" and trap["real_width_bottom_mm"] > trap["real_width_top_mm"]:
        raise ValueError(
            Message("Top width must be at least the bottom width.", "上底须不小于下底。")
        )
    for n in t[t["tank_shape"]].values():
        if not 2 <= n * t["scale_factor"] * im["resize_factor"] <= 8192:
            raise ValueError(
                Message(
                    "Check the tank dimensions and scale factors.", "请检查鱼缸尺寸与缩放倍率。"
                )
            )
