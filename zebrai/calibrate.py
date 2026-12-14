"""Non-blocking Tk calibration, all coordinates mapped back to source pixels."""

import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import cv2
from . import __version__
from .geometry import Calibration, Tank, ordered
from .messages import display_text


def photo(frame, scale=1):
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if scale != 1:
        image = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
            Image.Resampling.BILINEAR,
        )
    return ImageTk.PhotoImage(image)


class Calibrate:
    def __init__(self, parent, frame, cfg, callback, zh):
        self.frame, self.cfg, self.callback = frame, cfg, callback
        self.points = []
        self.active = None
        self.division = 0.5
        self.side = None
        self.trap = cfg["tank"]["tank_shape"] == "trapezoid"
        self.zh = zh
        self.win = w = tk.Toplevel(parent)
        w.title(f"zebrAI_fish · {__version__}")
        w.transient(parent)
        w.protocol("WM_DELETE_WINDOW", self.cancel)
        self.hint = ttk.Label(w, padding=10)
        self.hint.pack()
        self.canvas = tk.Canvas(w, highlightthickness=0, cursor="crosshair")
        self.canvas.pack()
        bar = ttk.Frame(w, padding=8)
        bar.pack(fill="x")
        ttk.Button(bar, text="取消" if zh else "Cancel", command=self.cancel).pack(side="left")
        ttk.Button(bar, text="重置" if zh else "Reset", command=self.reset).pack(side="left")
        self.next = ttk.Button(bar, text="确认 ↵" if zh else "Confirm ↵", command=self.confirm)
        self.next.pack(side="right")
        self.sides = ttk.Frame(bar)
        for key, label in (
            ("left", "左斜边 L" if zh else "Left slope L"),
            ("right", "右斜边 R" if zh else "Right slope R"),
        ):
            ttk.Button(self.sides, text=label, command=lambda k=key: self.choose(k)).pack(
                side="left"
            )
            w.bind(key[0], lambda e, k=key: self.choose(k))
            w.bind(key[0].upper(), lambda e, k=key: self.choose(k))
        self.canvas.bind("<Button-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", lambda e: setattr(self, "active", None))
        w.bind("<Return>", self.confirm)
        w.bind("<Escape>", self.cancel)
        w.bind("q", self.cancel)
        self.reset()
        w.grab_set()
        w.focus_set()

    def cancel(self, event=None):
        self.finish(None)

    def finish(self, cal):
        self.win.destroy()
        self.callback(cal)

    def show(self, frame):
        h, w = frame.shape[:2]
        self.scale = min(
            1.0, (self.win.winfo_screenwidth() - 100) / w, (self.win.winfo_screenheight() - 230) / h
        )
        self.img = photo(frame, self.scale)
        self.canvas.config(width=self.img.width(), height=self.img.height())
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.img)
        self.draw()

    def reset(self):
        self.stage = "corners"
        self.points.clear()
        self.active = None
        self.side = None
        self.sides.pack_forget()
        self.next.config(state="normal")
        self.hint.config(
            text=(
                "点选四角，可拖动微调，按回车确认"
                if self.zh
                else "Select four corners in any order. Drag to adjust, then press Enter."
            )
        )
        self.show(self.frame)

    def press(self, e):
        if self.stage == "corners":
            for i, (x, y) in enumerate(self.points):
                if (x * self.scale - e.x) ** 2 + (y * self.scale - e.y) ** 2 < 100:
                    self.active = i
                    return
            if len(self.points) < 4:
                self.active = len(self.points)
                self.points.append((0, 0))
        self.drag(e)

    def drag(self, e):
        if self.stage == "division":
            self.division = min(1.0, max(0.0, e.y / self.img.height()))
        elif self.active is not None and self.stage == "corners":
            h, w = self.frame.shape[:2]
            self.points[self.active] = (
                max(0, min(w - 1, e.x / self.scale)),
                max(0, min(h - 1, e.y / self.scale)),
            )
        self.draw()

    def draw(self):
        c = self.canvas
        c.delete("mark")
        if self.stage == "division":
            y = self.img.height() * self.division
            c.create_line(0, y, self.img.width(), y, fill="#ff4040", width=2, tags="mark")
            return
        if len(self.points) == 4:
            try:
                pts = ordered(self.points)
            except ValueError:
                pass
            else:
                c.create_polygon(
                    *[float(v) * self.scale for v in pts.flat],
                    outline="#42f5b0",
                    fill="",
                    width=2,
                    tags="mark",
                )
        for x, y in self.points:
            x, y = x * self.scale, y * self.scale
            c.create_oval(x - 5, y - 5, x + 5, y + 5, fill="#42f5b0", tags="mark")

    def choose(self, side):
        if self.stage == "side":
            self.side = side
            self.sides.pack_forget()
            self.next.config(state="normal")
            self.confirm()

    def confirm(self, event=None):
        if self.stage == "side" and not self.side:
            return
        cal = Calibration(self.points.copy(), self.side or "left", self.division)
        try:
            tank = Tank(self.cfg, cal, self.frame.shape)
        except ValueError as exc:
            messagebox.showwarning("zebrAI_fish", display_text(exc, self.zh), parent=self.win)
            return
        if self.trap and self.stage == "corners":
            self.stage = "side"
            self.next.config(state="disabled")
            self.sides.pack(side="right")
            self.hint.config(
                text="选择鱼缸斜边方向" if self.zh else "Select the slanted side of the tank"
            )
        elif tank.line is not None and self.stage != "division":
            self.stage = "division"
            self.hint.config(
                text=(
                    "拖动上下分界线，按回车开始"
                    if self.zh
                    else "Drag the horizontal division line. Press Enter to start."
                )
            )
            self.show(tank.warp(self.frame))
        else:
            self.finish(cal)
