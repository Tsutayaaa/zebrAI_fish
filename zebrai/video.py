"""Source clocks and streaming MP4 writers. Camera acquisition owns the capture."""

from contextlib import contextmanager
import csv
from math import isfinite
from queue import SimpleQueue, Empty
from threading import Event, Thread, BoundedSemaphore
from time import perf_counter
import cv2
from .config import local_file
from .messages import Message


@contextmanager
def source(cfg):
    p = cfg["paths"]
    name = p["camera_index"] if p["use_camera"] else str(local_file(p["video_path"]))
    cap = cv2.VideoCapture(name)
    try:
        if not cap.isOpened():
            raise OSError(Message(f"Cannot open {name}", f"无法打开 {name}"))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            if not p["use_camera"]:
                raise ValueError(Message("Invalid video frame rate.", "视频帧率无效。"))
            fps = 30.0
        ok, first = cap.read()
        if not ok:
            raise OSError(Message("Cannot read the first frame.", "无法读取首帧。"))
        yield cap, first, fps
    finally:
        cap.release()


def file_frames(cap, first, fps, rec, stop):
    """Use presentation timestamps, falling back to frame increments if absent."""
    frame = first
    base = cap.get(cv2.CAP_PROP_POS_MSEC)
    if not isfinite(base):
        base = 0.0
    index = 0
    prev = -1 / fps
    while not stop.is_set():
        pts = (cap.get(cv2.CAP_PROP_POS_MSEC) - base) / 1000
        t = pts if isfinite(pts) and pts > prev else prev + 1 / fps
        if t >= rec["max_record_time"]:
            break
        if index % rec["skip_frames"] == 0:
            yield index, t, frame
        prev = t
        ok, frame = cap.read()
        if not ok:
            expected = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if isfinite(expected) and expected > index + 1:
                raise OSError(
                    Message(
                        f"Video ended early ({index+1}/{int(expected)})",
                        f"视频提前中断 ({index+1}/{int(expected)})",
                    )
                )
            break
        index += 1


class Movie:
    def __init__(self, path, fps):
        self.path = path
        self.fps = fps
        self.writer = None

    def write(self, frame):
        h, w = frame.shape[:2]
        if h % 2 or w % 2:
            frame = cv2.copyMakeBorder(frame, 0, h % 2, 0, w % 2, cv2.BORDER_CONSTANT)
        if self.writer is None:
            self.writer = cv2.VideoWriter(
                str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, frame.shape[1::-1]
            )
            if not self.writer.isOpened():
                raise OSError(
                    Message(f"Cannot write video {self.path}", f"无法写入视频 {self.path}")
                )
        self.writer.write(frame)

    def close(self):
        if self.writer is not None:
            self.writer.release()


def camera_frames(cap, fps, rec, stop, folder):
    """Keep raw recording independent of inference. Drop analysis work on overload."""
    pending = SimpleQueue()
    slots = BoundedSemaphore(3)
    done = Event()
    cancel = Event()
    errors = []

    def capture():
        movie = Movie(folder / f"{folder.name}_raw.mp4", fps)
        try:
            with (folder / "capture.csv").open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(("frame_id", "timestamp_s", "analysis"))
                warmup = perf_counter()
                start = None
                i = 0
                while not stop.is_set() and not cancel.is_set():
                    ok, frame = cap.read()
                    now = perf_counter()
                    if not ok:
                        raise OSError(Message("Camera disconnected.", "摄像头断开。"))
                    if now - warmup < 1:
                        continue
                    if start is None:
                        start = now
                    t = now - start
                    if t >= rec["max_record_time"]:
                        break
                    if rec["save_raw_video"]:
                        movie.write(frame)
                    status = "stride"
                    if i % rec["skip_frames"] == 0:
                        if slots.acquire(blocking=False):
                            pending.put((i, t, frame))
                            status = "queued"
                        else:
                            # Preserve the actual timestamp and gap, without keeping the image.
                            pending.put((i, t, None))
                            status = "dropped"
                    writer.writerow((i, t, status))
                    i += 1
        except Exception as exc:
            errors.append(exc)
        finally:
            movie.close()
            done.set()

    thread = Thread(target=capture, name="camera")
    thread.start()
    try:
        while not done.is_set() or not pending.empty():
            try:
                item = pending.get(timeout=0.1)
            except Empty:
                continue
            if item[2] is not None:
                slots.release()
            yield item
        if errors:
            raise errors[0]
    finally:
        cancel.set()
        thread.join()
