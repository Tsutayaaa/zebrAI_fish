import csv
import json
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from zebrai.behavior import Behavior
from zebrai.config import defaults, local_file, validate
from zebrai.detection import Box, select
from zebrai.geometry import Calibration, Tank
from zebrai.session import run
from zebrai.video import camera_frames, file_frames

CAL = Calibration([(0, 0), (0, 99), (99, 99), (99, 0)])
SHAPE = (100, 100, 3)


def fish(x=60, y=60):
    return Box(x, y, 30, 15, 0.8)


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.cfg = defaults()
        self.cfg["paths"]["use_camera"] = True
        self.tank = Tank(self.cfg, CAL, SHAPE)
        self.state = Behavior(self.cfg, self.tank)

    def test_scale_invariance(self):
        for factor in (0.4, 0.6, 1.0):
            self.cfg["image_processing"]["resize_factor"] = factor
            tank = Tank(self.cfg, CAL, SHAPE)
            state = Behavior(self.cfg, tank)
            state.add(0, 0, fish(0), 1)
            row = state.add(1, 2, fish(tank.size[0] / 2), 1)
            self.assertAlmostEqual(row.distance_mm, 100)
            self.assertAlmostEqual(row.speed_mm_s, 50)
            self.assertAlmostEqual(row.width_mm, 30 / (5 * factor))

    def test_freeze_confirmed_at_eof(self):
        for i in range(4):
            self.state.add(i, i * 0.5, fish(), 1)
        self.assertEqual(self.state.results()["freeze_times"], [(0.0, 1.5)])
        self.assertEqual(self.state.freeze.total, 1.5)
        self.assertTrue(all(s.is_freezing for s in self.state.samples[1:]))
        self.assertEqual(self.state.results()["freeze_time"], 1.5)

    def test_exit_boundaries(self):
        for i in range(5):
            self.state.add(i, i * 0.5, fish(), 1)
        self.state.add(5, 2.5, fish(y=400), 1)
        for event in (self.state.top, self.state.freeze):
            self.assertEqual(event.times, [(0.0, 2.0)])
            self.assertEqual(event.total, 2.0)
        self.assertEqual(self.state.top_time, 2.0)

    def test_short_visits_and_misses(self):
        self.state.add(0, 0, fish(), 1)
        row = self.state.add(1, 1, fish(61), 1)
        self.assertEqual(self.state.freeze.total, 0)
        self.assertGreater(row.speed_mm_s, 0)
        self.state.add(2, 2, None, 0)
        self.state.add(3, 5, fish(500), 1)
        self.assertEqual(self.state.top_time, 1.0)
        self.assertEqual(self.state.results()["top_frequency"], 0)
        self.assertEqual(self.state.results()["freeze_frequency"], 0)
        self.assertAlmostEqual(self.state.distance, 1 / 3)
        self.assertEqual(list(map(len, self.state.segments)), [2, 1])

    def test_jump_excluded(self):
        self.state.add(0, 0, fish(), 1)
        row = self.state.add(1, 0.01, fish(550), 1)
        self.assertEqual(row.status, "jump")
        self.assertGreater(row.raw_speed_mm_s, 1000)
        self.assertEqual(self.state.distance, 0)
        self.assertIsNone(self.state.previous)

    def test_disabling(self):
        for key in self.cfg["features"]:
            self.cfg["features"][key] = False
        state = Behavior(self.cfg, Tank(self.cfg, CAL, SHAPE))
        for i in range(4):
            state.add(i, i, fish(), 1)
        self.assertEqual(state.results(), {})
        self.assertIsNone(state.samples[-1].is_top)

    def test_both_trapezoids(self):
        self.cfg["tank"]["tank_shape"] = "trapezoid"
        for side, x in (("left", 5), ("right", 805)):
            tank = Tank(self.cfg, Calibration(CAL.corners, side), SHAPE)
            self.assertEqual(tank.size, (810, 435))
            self.assertFalse(tank.contains(fish(x, 420)))
            self.assertTrue(tank.contains(fish(410, 420)))
            self.assertIsNone(select([fish(x, 420)], tank, None))
            self.assertEqual(tank.warp(np.full(SHAPE, 255, np.uint8))[420, x, 0], 0)

    def test_bad_calibration(self):
        for pts in ([(1, 1)] * 4, [(0, 0), (0, 50), (20, 110), (50, 10)]):
            with self.assertRaises(ValueError):
                Tank(self.cfg, Calibration(pts), SHAPE)

    def test_association(self):
        distant = Box(500, 500, 40, 40, 0.99)
        candidates = [distant, fish(61)]
        self.assertEqual(select(candidates, self.tank, None), distant)
        self.assertEqual(select(candidates, self.tank, fish()), fish(61))

    def test_bad_config(self):
        validate(self.cfg)
        for section, k, v in [
            ("freeze_detection", "window_size", 0),
            ("recording", "skip_frames", 0),
            ("tank", "scale_factor", float("nan")),
            ("paths", "video_output_name", "../Outside"),
            ("image_processing", "heatmap_kernel_size", (4, 3)),
            ("recording", "max_record_time", 0),
        ]:
            cfg = defaults()
            cfg["paths"]["use_camera"] = True
            cfg[section][k] = v
            with self.subTest(key=k), self.assertRaises(ValueError):
                validate(cfg)
        self.assertEqual(defaults()["tank"]["scale_factor"], 5)


class SourceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.cfg = defaults()
        self.video = self.path / "source.avi"
        self.cfg["paths"].update(video_path=str(self.video), output_base_path=str(self.path))

    def make_video(self):
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (100, 100))
        self.assertTrue(writer.isOpened())
        for i in range(21):
            writer.write(np.full(SHAPE, i, np.uint8))
        writer.release()

    def test_pointer(self):
        self.video.write_text("version https://git-lfs.github.com/spec/v1\n")
        with self.assertRaisesRegex(ValueError, "Git LFS"):
            local_file(self.video)

    def test_legacy_and_new_artifacts(self):
        self.make_video()
        self.cfg["features"]["save_preview_video"] = True
        self.cfg["recording"]["skip_frames"] = 2
        self.cfg["preview_settings"]["preview_heatmap"] = True
        for n in (1, 2):
            result = run(self.cfg, CAL, detector=lambda f: [fish()], notify=lambda _: None)
            self.assertEqual(result.number, n)
            self.assertEqual(result.summary["samples"], 11)
            self.assertAlmostEqual(result.summary["freeze_time"], 2)
        out = result.folder
        self.assertEqual(json.loads((out / "run.json").read_text())["status"], "complete")
        with (out / "tracks.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([int(r["frame_id"]) for r in rows], list(range(0, 21, 2)))
        self.assertEqual(rows[1]["is_freezing"], "True")
        data = np.load(out / "Untitled_002_behavior_data.npy", allow_pickle=True).item()
        self.assertEqual(data["freeze_times"], [(0, 2)])
        self.assertEqual(data["effective_px_per_mm"], 3)
        heat = np.load(out / "Untitled_002_heatmap_data.npy", allow_pickle=True).item()
        self.assertEqual(heat["heatmap_data"].sum(), 11)
        cap = cv2.VideoCapture(str(out / "Untitled_002.mp4"))
        self.assertEqual(cap.get(cv2.CAP_PROP_FPS), 5)
        self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT), 11)
        cap.release()
        self.assertEqual(len(list(out.glob("*.png"))), 4)

    def test_stop_and_cancel(self):
        self.make_video()
        self.assertIsNone(run(self.cfg, lambda f: None, detector=lambda _: []))
        stop = Event()
        result = run(
            self.cfg,
            CAL,
            stop=stop,
            detector=lambda _: [],
            display=lambda _: stop.set(),
            notify=lambda _: None,
        )
        self.assertEqual(result.number, 1)
        self.assertEqual(result.status, "stopped")
        self.assertEqual(result.summary["status_counts"], {"missing": 1})

    def test_inference_error(self):
        self.make_video()
        with self.assertRaises(ZeroDivisionError):
            run(self.cfg, CAL, detector=lambda _: 1 / 0, notify=lambda _: None)
        self.assertEqual(
            json.loads((self.path / "Untitled_001" / "run.json").read_text())["status"], "failed"
        )

    def test_offline_cap(self):
        self.make_video()
        self.cfg["recording"]["max_record_time"] = 0.5
        result = run(self.cfg, CAL, detector=lambda _: [], notify=lambda _: None)
        self.assertEqual(result.summary["samples"], 5)
        self.assertAlmostEqual(result.summary["last_sample_s"], 0.4)

    def test_timestamp_fallback(self):
        class Clip:
            i = 0

            def get(self, key):
                if key == cv2.CAP_PROP_FRAME_COUNT:
                    return 4
                return [100, 230, 230, float("nan")][min(self.i, 3)]

            def read(self):
                self.i += 1
                return self.i < 4, None

        times = [t for _, t, _ in file_frames(Clip(), None, 10, self.cfg["recording"], Event())]
        np.testing.assert_allclose(times, [0, 0.13, 0.23, 0.33])

    def test_camera_raw_not_decimated(self):
        class Camera:
            def read(self):
                return True, np.zeros(SHAPE, np.uint8)

        rec = self.cfg["recording"]
        rec.update(max_record_time=1, skip_frames=2)
        with patch("zebrai.video.perf_counter", side_effect=[0, 0.5, 1, 1.25, 1.5, 1.75, 2]):
            frames = list(camera_frames(Camera(), 4, rec, Event(), self.path))
        self.assertEqual([(i, t) for i, t, _ in frames], [(0, 0), (2, 0.5)])
        cap = cv2.VideoCapture(str(next(self.path.glob("*raw.mp4"))))
        self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT), 4)
        cap.release()
