"""Tk owns every widget. The tracking worker only talks to it through queues."""

from pathlib import Path
from queue import Queue, Empty, Full
from threading import Thread, Event
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from . import __version__
from .config import default_output, defaults, validate
from .labels import LANGUAGES, PARAM_INFO
from .calibrate import Calibrate, photo
from .session import run
from .messages import display_text


class Desktop:
    def __init__(self, root):
        self.root = root
        self.lang = tk.StringVar(value="English")
        self.vars = {}
        self.params = {}
        self.events = Queue()
        self.images = Queue(maxsize=1)
        self.stop = Event()
        self.running = self.closing = False
        self.dialog = self.preview = None
        self.logs = []
        self.status = tk.StringVar()
        self.output = tk.StringVar()
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.page = None
        self.build()
        for key in ("output_base_path", "video_output_name", "number"):
            self.vars[key].trace_add("write", self.destination)
        self.destination()
        root.after(40, self.poll)

    def var(self, k, value):
        if k not in self.vars:
            self.vars[k] = (tk.BooleanVar if type(value) is bool else tk.StringVar)(value=value)
        return self.vars[k]

    def value(self, k):
        return self.vars[k].get()

    def build(self, *_):
        if self.page:
            self.page.destroy()
        self.zh = self.lang.get() == "Chinese"
        self.text = txt = LANGUAGES[self.lang.get()]
        self.root.title(txt["title"])
        self.page = page = ttk.Frame(self.root, padding=14)
        page.pack(fill="both", expand=True)
        head = ttk.Frame(page)
        head.pack(fill="x", pady=(0, 12))
        ttk.Label(head, text=f"zebrAI_fish   {__version__}", font=("Helvetica", 19, "bold")).pack(
            side="left"
        )
        self.language = ttk.Combobox(
            head, state="readonly", textvariable=self.lang, values=list(LANGUAGES), width=10
        )
        self.language.pack(side="right")
        self.language.bind("<<ComboboxSelected>>", self.build)
        self.book = book = ttk.Notebook(page)
        book.pack(fill="both", expand=True)

        def tab(key):
            frame = ttk.Frame(book, padding=12)
            book.add(frame, text=txt[key])
            return frame

        main = tab("main_interface")
        main.columnconfigure(1, weight=1)
        source = ttk.Frame(main)
        source.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 6))
        for mode, key in ((False, "video_file"), (True, "camera")):
            ttk.Radiobutton(
                source,
                text=txt[key],
                variable=self.var("use_camera", False),
                value=mode,
                command=self.toggle,
            ).pack(side="left", padx=4)
        self.camera = ttk.Combobox(
            source, width=4, values=list(range(4)), textvariable=self.var("camera_index", "0")
        )
        self.camera.pack(side="left")
        for shape in ("trapezoid", "rectangle"):
            ttk.Radiobutton(
                source, text=txt[shape], variable=self.var("tank_shape", "rectangle"), value=shape
            ).pack(side="right", padx=4)
        cfg = defaults()
        for i, (k, label) in enumerate(
            (
                ("video_path", "video_file"),
                ("model_path", "model_file"),
                ("output_base_path", "output_path"),
            ),
            1,
        ):
            ttk.Label(main, text=txt[label]).grid(row=i, column=0, sticky="w")
            v = self.var(k, cfg["paths"][k])
            entry = ttk.Entry(main, textvariable=v, width=52)
            entry.grid(row=i, column=1, sticky="ew", padx=6, pady=3)
            button = ttk.Button(main, text=txt["browse"], command=lambda key=k: self.browse(key))
            button.grid(row=i, column=2)
            if i == 1:
                self.video = (entry, button)
        group = ttk.Frame(main)
        group.grid(row=4, column=0, columnspan=3, sticky="ew", pady=6)
        for k, label, val, width in (
            ("video_output_name", "group_name", "Control", 18),
            ("number", "sequence_number", 1, 5),
            ("skip_frames", "skip_frames", 1, 4),
        ):
            ttk.Label(group, text=txt[label]).pack(side="left", padx=4)
            if k == "video_output_name":
                field = ttk.Entry(group, textvariable=self.var(k, val), width=width)
            else:
                field = ttk.Spinbox(
                    group,
                    textvariable=self.var(k, val),
                    from_=1,
                    to=999 if k == "number" else 10,
                    width=width,
                )
            field.pack(side="left", padx=(0, 12))
        ttk.Label(main, text=txt["export_preview"]).grid(row=5, column=0, sticky="w")
        ttk.Entry(main, textvariable=self.output, state="readonly").grid(
            row=5, column=1, columnspan=2, sticky="ew", padx=6
        )
        timing = ttk.Frame(main)
        timing.grid(row=6, column=0, columnspan=3, sticky="ew", pady=8)
        ttk.Checkbutton(
            timing,
            text=txt["set_record_time"],
            variable=self.var("limit", True),
            command=self.toggle,
        ).pack(side="left")
        self.time = []
        for k, v, high in (("minutes", 5, 999), ("seconds", 0, 59)):
            spin = ttk.Spinbox(timing, textvariable=self.var(k, v), from_=0, to=high, width=4)
            spin.pack(side="left", padx=5)
            ttk.Label(timing, text=txt[k]).pack(side="left")
            self.time.append(spin)
        options = ttk.LabelFrame(main, text=txt["options_output"], padding=8)
        options.grid(row=7, column=0, columnspan=3, sticky="ew")
        for i, (k, v) in enumerate({"save_raw_video": True, **cfg["features"]}.items()):
            check = ttk.Checkbutton(options, text=txt[k], variable=self.var(k, v))
            check.grid(row=i // 3, column=i % 3, sticky="w", padx=7, pady=3)
            if i == 0:
                self.raw = check
        self.toggle()
        for section, title in (
            ("tank", "tank_settings"),
            ("image_processing", "image_processing"),
            ("freeze_detection", "freeze_detection"),
            ("preview_settings", "preview_settings"),
        ):
            frame = tab(title)
            for k, v in cfg[section].items():
                if k in ("tank_shape", "font_color", "background_color"):
                    continue
                if isinstance(v, dict):
                    for key, val in v.items():
                        label = k + "_" + key.removeprefix("real_").removesuffix("_mm")
                        self.parameter(frame, label, (section, k, key), val)
                else:
                    self.parameter(frame, k, (section, k), v)
        log = tab("log_output")
        self.log = tk.Text(log, width=70, height=15, wrap="word", state="disabled")
        self.log.pack(fill="both", expand=True)
        for line in self.logs:
            self.append_log(line)
        bar = ttk.Frame(page)
        bar.pack(fill="x", pady=(12, 0))
        self.start = ttk.Button(bar, text=txt["start_tracking"], command=self.begin)
        self.start.pack(side="right")
        self.stop_button = ttk.Button(
            bar, text=txt["stop_tracking"], command=self.halt, state="disabled"
        )
        self.stop_button.pack(side="right", padx=6)
        self.status.set(txt["ready"])
        ttk.Label(bar, textvariable=self.status, wraplength=390).pack(
            side="left", fill="x", expand=True
        )

    def parameter(self, frame, k, path, val):
        i = frame.grid_size()[1]
        ttk.Label(frame, text=self.text[k]).grid(row=i, column=0, sticky="w", padx=6, pady=6)
        self.params[k] = (path, type(val))
        var = self.var(k, ",".join(map(str, val)) if isinstance(val, tuple) else val)
        widget = (
            ttk.Checkbutton(frame, variable=var)
            if isinstance(val, bool)
            else ttk.Entry(frame, textvariable=var, width=14)
        )
        widget.grid(row=i, column=1, sticky="w", padx=8)
        if k in PARAM_INFO:
            ttk.Label(
                frame, text=PARAM_INFO[k][self.lang.get()], wraplength=285, foreground="#72818e"
            ).grid(row=i, column=2, sticky="w", pady=4)

    def destination(self, *_):
        try:
            n = int(self.value("number"))
            base = Path(self.value("output_base_path") or default_output()).expanduser()
            while (base / f'{self.value("video_output_name")}_{n:03d}').exists():
                n += 1
            self.output.set(str(base / f'{self.value("video_output_name")}_{n:03d}'))
        except (ValueError, OSError):
            self.output.set("—")

    def browse(self, k):
        if k == "output_base_path":
            path = filedialog.askdirectory()
        else:
            types = (
                [("YOLO", "*.pt")]
                if k == "model_path"
                else [
                    (self.text["video_file"], "*.mp4 *.avi *.mov *.mkv"),
                    (self.text["all_files"], "*"),
                ]
            )
            path = filedialog.askopenfilename(filetypes=types)
        if path:
            self.vars[k].set(path)

    def toggle(self):
        camera = self.value("use_camera")
        for w in self.video:
            w.config(state="disabled" if camera else "normal")
        for w in (self.camera, self.raw):
            w.config(state="normal" if camera else "disabled")
        for w in self.time:
            w.config(state="normal" if self.value("limit") else "disabled")

    def settings(self):
        cfg = defaults()
        for k in cfg["paths"]:
            cfg["paths"][k] = self.value(k)
        cfg["paths"]["camera_index"] = (
            int(self.value("camera_index")) if self.value("use_camera") else 0
        )
        cfg["tank"]["tank_shape"] = self.value("tank_shape")
        for k in cfg["features"]:
            cfg["features"][k] = self.value(k)
        limit = float("inf")
        if self.value("limit"):
            mm, ss = int(self.value("minutes")), int(self.value("seconds"))
            if mm < 0 or not 0 <= ss < 60:
                raise ValueError(self.text["record_time"])
            limit = mm * 60 + ss
        cfg["recording"].update(
            skip_frames=int(self.value("skip_frames")),
            max_record_time=limit,
            save_raw_video=self.value("save_raw_video"),
        )
        for k, (path, dtype) in self.params.items():
            dest = cfg
            for key in path[:-1]:
                dest = dest[key]
            v = self.value(k)
            try:
                dest[path[-1]] = tuple(map(int, v.split(","))) if dtype is tuple else dtype(v)
            except ValueError:
                raise ValueError(self.text["error_invalid"].format(self.text[k])) from None
        if not cfg["paths"]["use_camera"] and not cfg["paths"]["video_path"]:
            raise ValueError(self.text["error_missing"])
        validate(cfg)
        if int(self.value("number")) < 1:
            raise ValueError(self.text["sequence_number"])
        return cfg

    def begin(self):
        if self.running:
            return
        try:
            cfg = self.settings()
        except (ValueError, OSError) as exc:
            messagebox.showerror("zebrAI_fish", display_text(exc, self.zh), parent=self.root)
            return
        self.stop.clear()
        self.running = True
        self.active_cfg = cfg
        self.start.config(state="disabled")
        self.language.config(state="disabled")
        self.stop_button.config(state="normal")
        self.worker = Thread(
            target=self.work, args=(cfg, int(self.value("number"))), name="analysis"
        )
        self.worker.start()

    def work(self, cfg, n):
        def calibrate(frame):
            response = Queue(maxsize=1)
            self.events.put(("calibrate", (frame, response)))
            while not self.stop.is_set():
                try:
                    return response.get(timeout=0.1)
                except Empty:
                    continue
            return None

        def display(img):
            try:
                self.images.put_nowait(img)
            except Full:
                pass

        try:
            result = run(
                cfg,
                calibrate,
                number=n,
                stop=self.stop,
                display=display,
                notify=lambda line: self.events.put(("log", line)),
            )
            self.events.put(("done", result))
        except Exception as exc:
            self.events.put(("error", (display_text(exc, self.zh), traceback.format_exc())))

    def append_log(self, line):
        self.log.config(state="normal")
        self.log.insert("end", line + "\n")
        self.log.see("end")
        self.log.config(state="disabled")

    def report(self, line):
        self.status.set(line)
        self.logs.append(line)
        self.append_log(line)

    def halt(self):
        if self.running:
            self.stop.set()
            self.stop_button.config(state="disabled")
            self.status.set(self.text["stopping"])
            if self.dialog and self.dialog.win.winfo_exists():
                self.dialog.cancel()

    def close(self):
        self.closing = True
        if self.running:
            self.halt()
        else:
            self.root.destroy()

    def show(self, frame):
        if self.preview is None:
            self.preview = tk.Toplevel(self.root)
            self.preview.title("zebrAI_fish · " + self.text["preview_settings"] + "   [Q]")
            self.preview.protocol("WM_DELETE_WINDOW", self.halt)
            self.preview.bind("q", lambda e: self.halt())
            self.preview.bind("<Escape>", lambda e: self.halt())
            self.view = ttk.Label(self.preview)
            self.view.pack()
        scale = min(
            self.active_cfg["preview_settings"]["preview_scale"],
            (self.root.winfo_screenwidth() - 100) / frame.shape[1],
            (self.root.winfo_screenheight() - 180) / frame.shape[0],
        )
        self.img = photo(frame, scale)
        self.view.config(image=self.img)

    def finish(self, kind, value):
        self.running = False
        self.dialog = None
        if self.preview:
            self.preview.destroy()
        self.preview = None
        while not self.images.empty():
            self.images.get_nowait()
        self.start.config(state="normal")
        self.language.config(state="readonly")
        self.stop_button.config(state="disabled")
        if kind == "error":
            self.append_log(value[1])
            self.logs.append(value[1])
            self.destination()
            self.status.set(value[0][:100])
            if not self.closing:
                messagebox.showerror("zebrAI_fish", value[0], parent=self.root)
        elif value:
            self.vars["number"].set(value.number + 1)
            count = value.summary["status_counts"].get("detected", 0)
            label = self.text["done"] if count else self.text["no_fish"]
            if value.status == "stopped":
                label = self.text["stopped"]
            self.report(f'{label} · {count}/{value.summary["samples"]} · {value.folder}')
        else:
            self.report(self.text["cancelled"])

    def poll(self):
        while not self.events.empty():
            kind, value = self.events.get_nowait()
            if kind == "log":
                self.report(display_text(value, self.zh))
            elif kind == "calibrate":
                frame, response = value
                if not self.stop.is_set():
                    self.dialog = Calibrate(
                        self.root, frame, self.active_cfg, response.put, self.zh
                    )
            else:
                self.finish(kind, value)
        if self.closing and not self.running:
            self.root.destroy()
            return
        if self.running and not self.stop.is_set() and not self.images.empty():
            self.show(self.images.get_nowait())
        self.root.after(40, self.poll)


def launch():
    root = tk.Tk()
    Desktop(root)
    root.mainloop()
