from dataclasses import dataclass
from math import hypot, isfinite
from .config import local_file


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float
    confidence: float


class Detector:
    def __init__(self, name):
        self.path = local_file(name, model=True)
        from ultralytics import YOLO

        self.model = YOLO(str(self.path), task="detect")

    def __call__(self, frame):
        boxes = self.model(frame, verbose=False)[0].boxes.cpu()
        return [Box(*map(float, xywh), float(score)) for xywh, score in zip(boxes.xywh, boxes.conf)]


def select(boxes, tank, previous):
    """Single fish. Prefer nearby candidates on ambiguous frames, reset on loss."""
    valid = [
        b for b in boxes if b.w > 0 and b.h > 0 and isfinite(b.confidence) and tank.contains(b)
    ]
    if not valid:
        return None
    if previous is None:
        return max(valid, key=lambda b: b.confidence)

    def score(b):
        distance = hypot(b.x - previous.x, b.y - previous.y)
        return b.confidence / (1 + distance / max(previous.w, previous.h, 1))

    return max(valid, key=score)
