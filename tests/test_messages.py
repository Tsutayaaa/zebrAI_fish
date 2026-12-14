"""The same engine should support both desktop languages and an English CLI."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from zebrai.config import local_file, defaults, validate
from zebrai.geometry import ordered
from zebrai.labels import LANGUAGES, PARAM_INFO
from zebrai.messages import display_text, Message


class LanguageTests(TestCase):
    def test_labels_and_hints_are_paired(self):
        self.assertEqual(LANGUAGES["English"].keys(), LANGUAGES["Chinese"].keys())
        for hint in PARAM_INFO.values():
            self.assertEqual(set(hint), set(LANGUAGES))

    def test_missing_file_preserves_path_in_both_languages(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "样本 1.avi"
            with self.assertRaises(FileNotFoundError) as caught:
                local_file(path)
            error = caught.exception
            self.assertEqual(str(error), f"File not found → {path}")
            self.assertEqual(display_text(error, False), str(error))
            self.assertEqual(display_text(error, True), f"文件不存在 → {path}")

    def test_validation_and_calibration_errors(self):
        cfg = defaults()
        cfg["paths"]["use_camera"] = True
        cfg["image_processing"]["heatmap_kernel_size"] = (2, 4)
        with self.assertRaises(ValueError) as caught:
            validate(cfg)
        self.assertIn("heatmap kernel", str(caught.exception))
        self.assertIn("热图核", display_text(caught.exception, True))
        with self.assertRaises(ValueError) as caught:
            ordered([])
        self.assertEqual(str(caught.exception), "Select four corners.")
        self.assertEqual(display_text(caught.exception, True), "请选择四个角点。")

    def test_logs_do_not_split_user_paths_or_external_exceptions(self):
        line = Message("Saving results", "正在保存结果")
        self.assertEqual(display_text(line, False), "Saving results")
        self.assertEqual(display_text(line, True), "正在保存结果")
        for value in ("/tmp/示例 / result", OSError(13, "Permission denied", "/tmp/file")):
            self.assertEqual(display_text(value, True), str(value))
