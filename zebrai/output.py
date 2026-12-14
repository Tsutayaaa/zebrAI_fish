"""Legacy artifacts plus per-frame observations and machine-readable run metadata."""

import csv
from collections import Counter
from dataclasses import fields, astuple
import json
from pathlib import Path
import cv2
import numpy as np
from .behavior import Sample
from .config import default_output
from .messages import Message


def reserve(paths, start):
    if start < 1:
        raise ValueError(Message("Sequence number must be at least 1.", "编号应 ≥ 1。"))
    base = Path(paths["output_base_path"] or default_output()).expanduser()
    base.mkdir(parents=True, exist_ok=True)
    number = start
    while True:
        folder = base / f'{paths["video_output_name"]}_{number:03d}'
        try:
            folder.mkdir()
            return folder, number
        except FileExistsError:
            number += 1


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    temp.replace(path)


def trajectory(frame, points):
    for i, (a, b) in enumerate(zip(points, points[1:]), 1):
        alpha = int(255 * i / len(points))
        cv2.line(frame, a, b, (alpha, 0, 255 - alpha), 1, cv2.LINE_AA)


def overlay(frame, heat, im):
    smoothed = cv2.GaussianBlur(heat, tuple(im["heatmap_kernel_size"]), 0)
    normalized = cv2.normalize(smoothed, None, 0, 255, cv2.NORM_MINMAX)
    color = cv2.applyColorMap(normalized.astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(frame, im["frame_alpha"], color, im["heatmap_alpha"], 0)


def preview(frame, cfg, state, row, heat):
    im, prev, feat = cfg["image_processing"], cfg["preview_settings"], cfg["features"]
    view = overlay(frame, heat, im) if prev["preview_heatmap"] else frame.copy()
    box = state.previous
    if box:
        if prev["preview_trajectory"] and feat["generate_trajectory"]:
            trajectory(view, state.segments[-1][-prev["trajectory_length"] :])
        x, y, w, h = box.x, box.y, box.w / 2, box.h / 2
        cv2.rectangle(view, (int(x - w), int(y - h)), (int(x + w), int(y + h)), (40, 235, 100), 2)
    if state.tank.line is not None:
        y = state.tank.line
        cv2.line(view, (0, y), (view.shape[1], y), (10, 40, 255), 2)
    view[state.tank.mask == 0] = im["background_color"]
    lines = [f"Elapsed: {row.timestamp_s:.1f} s"]
    if not box:
        lines.append(row.status.upper())
    if feat["calculate_speed"] and row.speed_mm_s is not None:
        lines.append(f"Speed: {row.speed_mm_s:.1f} mm/s")
    if feat["calculate_freeze_time"]:
        lines.append(f"Freeze: {state.freeze.total:.2f} s")
    if feat["calculate_top_time"]:
        lines.append(f"Top: {state.top_time:.2f} s")
    if feat["calculate_total_displacement"]:
        lines.append(f"Distance: {state.distance:.1f} mm")
    for i, text in enumerate(lines, 1):
        for color, extra in [((0, 0, 0), 2), (im["font_color"], 0)]:
            cv2.putText(
                view,
                text,
                (10, int(38 * im["font_scale"] * i)),
                cv2.FONT_HERSHEY_SIMPLEX,
                im["font_scale"],
                color,
                im["font_thickness"] + extra,
                cv2.LINE_AA,
            )
    return view


def plots(folder, name, state, data):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    def chart(title, height):
        fig = Figure(figsize=(14, height), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        ax.set(
            xlabel="Time (s)",
            title=f"{title} · {name}",
            xlim=(0, max(0.01, state.samples[-1].timestamp_s)),
        )
        ax.grid(axis="x", alpha=0.22)
        return fig, ax

    feat = state.features
    if feat["generate_timeline"] and (feat["calculate_top_time"] or feat["calculate_freeze_time"]):
        fig, ax = chart("Behavior events", 3)
        labels = []
        for key, color in (("freeze", "#2361ae"), ("top", "#de653e")):
            if key + "_time" not in data:
                continue
            times = data[key + "_times"]
            ax.broken_barh(
                [(a, b - a) for a, b in times], (len(labels) - 0.24, 0.48), facecolors=color
            )
            labels.append(f'{key.title()}  {data[key+"_time"]:.2f} s · {len(times)} events')
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(-0.5, len(labels) - 0.5)
        fig.savefig(folder / "timeline_chart.png")
    if feat["generate_speed_plot"] and data.get("speeds_mm_s"):
        fig, ax = chart(f'Speed (mean {data["avg_speed_mm_s"]:.1f} mm/s)', 4)
        ax.plot(
            [s.timestamp_s for s in state.samples],
            [s.speed_mm_s for s in state.samples],
            color="#146d86",
            linewidth=1,
        )
        ax.set_ylabel("Speed (mm/s)")
        ax.set_ylim(bottom=0)
        fig.savefig(folder / "speed_plot.png")


def export(folder, cfg, state, frame, heat):
    im, feat, p = cfg["image_processing"], cfg["features"], cfg["paths"]
    name = "camera" if p["use_camera"] else Path(p["video_path"]).stem
    with (folder / "tracks.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow([f.name for f in fields(Sample)])
        writer.writerows(map(astuple, state.samples))
    meta = dict(
        tank_shape=cfg["tank"]["tank_shape"],
        trapezoid_side=cfg["tank"].get("trapezoid_side"),
        scale_factor=cfg["tank"]["scale_factor"],
        effective_px_per_mm=state.tank.ppm,
    )
    data = state.results()
    np.save(folder / f"{folder.name}_behavior_data.npy", {**meta, **data})
    counts = Counter(s.status for s in state.samples)
    summary = {k: v for k, v in data.items() if k != "speeds_mm_s"}
    summary.update(
        status_counts=dict(counts),
        samples=len(state.samples),
        observed_s=sum(s.interval_s or 0 for s in state.samples),
        last_sample_s=state.samples[-1].timestamp_s if state.samples else None,
    )
    write_json(folder / "summary.json", summary)

    def image(filename, img):
        img[state.tank.mask == 0] = im["background_color"]
        if im["add_filename_to_image"]:
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale, thick = im["font_scale"], im["font_thickness"]
            width = cv2.getTextSize(name, font, scale, thick)[0][0]
            cv2.putText(
                img,
                name,
                (max(0, img.shape[1] - width - 10), img.shape[0] - 10),
                font,
                scale,
                im["font_color"],
                thick,
            )
        ok, buf = cv2.imencode(".png", img)
        if not ok:
            raise OSError(filename)
        buf.tofile(str(folder / filename))

    if feat["generate_heatmap"]:
        np.save(folder / f"{folder.name}_heatmap_data.npy", {**meta, "heatmap_data": heat})
        if frame is not None:
            image("heatmap_last_frame.png", overlay(frame, heat, im))
    if feat["generate_trajectory"] and frame is not None:
        img = frame.copy()
        for segment in state.segments:
            trajectory(img, segment)
        image("track_last_frame.png", img)
    if state.samples:
        plots(folder, name, state, data)
    return summary
