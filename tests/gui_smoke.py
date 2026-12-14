"""Interactive desktop smoke test. Run with python -m tests.gui_smoke on a display."""

from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk
from types import SimpleNamespace
import time
from unittest.mock import patch
from zebrai.desktop import Desktop


def smoke():
    root = tk.Tk()
    errors = []
    root.report_callback_exception = lambda exc, msg, tb: errors.append(str(msg))
    ui = Desktop(root)

    def until(check):
        deadline = time.monotonic() + 60
        while not check() and not errors and time.monotonic() < deadline:
            root.update()
            time.sleep(0.025)
        assert not errors, errors
        assert check(), ui.logs

    with TemporaryDirectory() as output, patch(
        "tkinter.messagebox.showerror", side_effect=lambda *a, **kw: errors.append(str(a))
    ):
        try:
            root.update()
            print("window", root.winfo_width(), root.winfo_height())
            assert ui.lang.get() == "English"
            ui.lang.set("Chinese")
            ui.build()
            ui.vars["use_camera"].set(True)
            ui.toggle()
            assert ui.settings()["paths"]["use_camera"]
            ui.vars["use_camera"].set(False)
            ui.toggle()
            ui.vars["video_path"].set(str(next(Path("_DemoTest/video").glob("*01.avi"))))
            ui.vars["output_base_path"].set(output)
            ui.vars["tank_shape"].set("trapezoid")
            ui.vars["minutes"].set(0)
            ui.vars["seconds"].set(1)
            ui.begin()
            until(lambda: ui.dialog is not None)
            ui.halt()
            until(lambda: not ui.running)
            assert int(ui.value("number")) == 1
            ui.begin()
            until(lambda: ui.dialog is not None)
            d = ui.dialog
            for x, y in [(139, 117), (842, 117), (827, 420), (237, 414)]:
                d.press(SimpleNamespace(x=x * d.scale, y=y * d.scale))
            d.confirm()
            d.choose("left")
            assert d.stage == "division"
            d.confirm()
            until(lambda: not ui.running)
            assert (Path(output) / "Control_001" / "tracks.csv").is_file(), ui.logs
            assert int(ui.value("number")) == 2
            assert "加载模型" in ui.logs and "正在保存结果" in ui.logs
            ui.lang.set("English")
            ui.build()
            ui.vars["tank_shape"].set("rectangle")
            ui.vars["calculate_top_time"].set(False)
            ui.vars["limit"].set(False)
            ui.vars["video_path"].set("_DemoTest/video/FreezeDemo.mp4")
            ui.begin()
            ui.begin()
            until(lambda: ui.dialog is not None)
            d = ui.dialog
            for x, y in [(418, 132), (1312, 125), (1302, 1001), (449, 1000)]:
                d.press(SimpleNamespace(x=x * d.scale, y=y * d.scale))
            d.confirm()
            until(lambda: ui.preview is not None)
            ui.halt()
            until(lambda: not ui.running)
            assert int(ui.value("number")) == 3
            assert "Loading YOLO" in ui.logs and "Saving results" in ui.logs
            assert (Path(output) / "Control_002" / "tracks.csv").is_file()
            print(ui.logs)
        finally:
            ui.halt()
            root.destroy()


if __name__ == "__main__":
    smoke()
