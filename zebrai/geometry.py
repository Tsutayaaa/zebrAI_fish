"""Calibration points are always in original source pixels."""

from dataclasses import dataclass
import cv2
import numpy as np
from .messages import Message


@dataclass(frozen=True)
class Calibration:
    corners: list
    side: str = "left"
    division: float = 0.5  # fraction of rectified tank height


def ordered(points):
    pts = np.asarray(points, np.float32)
    if pts.shape != (4, 2) or not np.isfinite(pts).all():
        raise ValueError(Message("Select four corners.", "请选择四个角点。"))
    top, bottom = np.split(pts[np.argsort(pts[:, 1])], 2)
    result = np.vstack((top[np.argsort(top[:, 0])], bottom[np.argsort(-bottom[:, 0])]))
    if not cv2.isContourConvex(result) or cv2.contourArea(result) < 4:
        raise ValueError(Message("Check the tank corners.", "请检查四角位置。"))
    return result


class Tank:
    def __init__(self, cfg, cal, shape):
        src = ordered(cal.corners)
        if np.any(src < 0) or np.any(src >= [shape[1], shape[0]]):
            raise ValueError(Message("A corner is outside the image.", "角点超出图像。"))
        if not 0 <= cal.division <= 1 or cal.side not in ("left", "right"):
            raise ValueError(
                Message("Check the division line and slanted side.", "请检查分界线和斜边方向。")
            )
        t = cfg["tank"]
        self.ppm = t["scale_factor"] * cfg["image_processing"]["resize_factor"]
        self.trap = t["tank_shape"] == "trapezoid"
        dims = t[t["tank_shape"]]
        w = dims["real_width_top_mm" if self.trap else "real_width_mm"] * self.ppm
        h = dims["real_height_mm"] * self.ppm
        margin = w - dims["real_width_bottom_mm"] * self.ppm if self.trap else 0
        left = margin if cal.side == "left" else 0
        self.size = (round(w), round(h))
        self.line = round(h * cal.division) if cfg["features"]["calculate_top_time"] else None
        self.boundary = np.float32([[0, 0], [w, 0], [w - margin + left, h], [left, h]])
        self.matrix = cv2.getPerspectiveTransform(src, self.boundary)
        self.mask = np.zeros(self.size[::-1], np.uint8)
        cv2.fillConvexPoly(self.mask, self.boundary.round().astype(np.int32), 255)

    def warp(self, frame):
        result = cv2.warpPerspective(frame, self.matrix, self.size)
        if self.trap:
            result = cv2.bitwise_and(result, result, mask=self.mask)
        return result

    def contains(self, box):
        return (
            0 <= box.x < self.size[0]
            and 0 <= box.y < self.size[1]
            and cv2.pointPolygonTest(self.boundary, (float(box.x), float(box.y)), False) >= 0
        )
