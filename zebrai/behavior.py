"""Each measured interval (previous time, current time] belongs to its end sample.
Missing observations break both event and smoothing state. No interpolation.
"""

from collections import deque
from dataclasses import dataclass
from math import hypot, fsum
from statistics import fmean
from typing import Optional


@dataclass
class Sample:
    frame_id: int
    timestamp_s: float
    status: str
    candidates: int
    x_px: Optional[float] = None
    y_px: Optional[float] = None
    x_mm: Optional[float] = None
    y_mm: Optional[float] = None
    width_mm: Optional[float] = None
    height_mm: Optional[float] = None
    confidence: Optional[float] = None
    interval_s: Optional[float] = None
    distance_mm: Optional[float] = None
    raw_speed_mm_s: Optional[float] = None
    speed_mm_s: Optional[float] = None
    freeze_score: Optional[float] = None
    is_freezing: Optional[bool] = None
    is_top: Optional[bool] = None


class Events:
    """Store only confirmed intervals. The live interval is updated in place."""

    def __init__(self, minimum):
        self.minimum = minimum
        self.times = []
        self.start = None
        self.confirmed = False
        self.total = 0.0

    def update(self, active, t0, t1):
        if not active:
            self.start = None
            self.confirmed = False
            return
        if self.start is None:
            self.start = t0
        if self.confirmed:
            self.total += t1 - self.times[-1][1]
            self.times[-1] = (self.start, t1)
        elif t1 - self.start + 1e-9 >= self.minimum:
            self.confirmed = True
            self.times.append((self.start, t1))
            self.total += t1 - self.start


class Behavior:
    def __init__(self, cfg, tank):
        self.rules = cfg["freeze_detection"]
        self.features = cfg["features"]
        self.tank = tank
        self.window = deque(maxlen=self.rules["window_size"])
        self.samples = []
        self.top = Events(self.rules["top_duration_threshold"])
        self.freeze = Events(self.rules["freeze_duration_threshold"])
        self.top_time = 0.0
        self.distance = 0.0
        self.previous = None
        self.segments = []
        self._pending = []

    def _break(self):
        self.window.clear()
        self.previous = None
        self.top.update(False, 0, 0)
        self.freeze.update(False, 0, 0)
        self._pending.clear()

    def add(self, index, time, box, count, missing="missing"):
        if self.samples and time <= self.samples[-1].timestamp_s:
            raise ValueError("Non-monotonic timestamps")
        row = Sample(index, time, "detected" if box else missing, count)
        self.samples.append(row)
        if box is None:
            self._break()
            return row
        ppm = self.tank.ppm
        row.x_px, row.y_px = box.x, box.y
        row.x_mm, row.y_mm = box.x / ppm, box.y / ppm
        row.width_mm, row.height_mm = box.w / ppm, box.h / ppm
        row.confidence = box.confidence
        if self.tank.line is not None:
            row.is_top = box.y < self.tank.line
        if self.previous is not None:
            last = self.samples[-2]
            dt = time - last.timestamp_s
            d = hypot(box.x - self.previous.x, box.y - self.previous.y) / ppm
            row.raw_speed_mm_s = d / dt
            # Reuse the legacy speed cap as a QC flag, never silently clip the raw series.
            if row.raw_speed_mm_s > 1000:
                row.status = "jump"
                self._break()
                return row
            row.interval_s = dt
            row.distance_mm = d
            self.distance += d
            self.window.append(
                (d / dt, d, abs(row.width_mm - last.width_mm), abs(row.height_mm - last.height_mm))
            )
            speed, step, dw, dh = map(fmean, zip(*self.window))
            row.speed_mm_s = speed
            if row.is_top:
                self.top_time += dt
            self.top.update(row.is_top, last.timestamp_s, time)
            if self.features["calculate_freeze_time"]:
                self._classify(row, last.timestamp_s, speed, step, dw, dh)
        else:
            self.segments.append([])
        self.segments[-1].append((int(box.x), int(box.y)))
        self.previous = box
        return row

    def _classify(self, row, t0, speed, step, dw, dh):
        r = self.rules
        row.freeze_score = (
            0.4 * max(0, 1 - speed / r["freeze_speed_threshold"])
            + 0.4 * max(0, 1 - step / r["freeze_displacement_threshold"])
            + 0.2 * max(0, 1 - max(dw, dh) / r["freeze_wh_change_threshold"])
        )
        active = row.freeze_score > r["freeze_confidence_threshold"]
        self.freeze.update(active, t0, row.timestamp_s)
        row.is_freezing = False
        if not active:
            self._pending.clear()
            return
        self._pending.append(row)
        if self.freeze.confirmed:
            for sample in self._pending:
                sample.is_freezing = True
                sample.speed_mm_s = 0.0
            self._pending.clear()

    def results(self):
        data = {}
        if self.features["calculate_total_displacement"]:
            data["total_displacement_mm"] = self.distance
        if self.features["calculate_speed"]:
            speeds = [s.speed_mm_s for s in self.samples if s.speed_mm_s is not None]
            data.update(speeds_mm_s=speeds, avg_speed_mm_s=fmean(speeds) if speeds else 0.0)
        if self.features["calculate_top_time"]:
            # 1.1 includes short visits in occupancy, but filters the event count.
            data.update(
                top_time=self.top_time, top_times=self.top.times, top_frequency=len(self.top.times)
            )
        if self.features["calculate_freeze_time"]:
            times = self.freeze.times
            data.update(
                freeze_time=fsum(b - a for a, b in times),
                freeze_times=times,
                freeze_frequency=len(times),
            )
        return data
