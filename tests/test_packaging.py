from pathlib import Path
import sys
import tempfile
from unittest import TestCase
from unittest.mock import patch

from zebrai.config import MODEL_NAME, default_output, defaults, local_file


class PackagedPaths(TestCase):
    def test_bundled_model_is_independent_of_working_directory(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, "_MEIPASS", tmp, create=True):
            model = Path(tmp) / MODEL_NAME
            model.write_bytes(b"test")
            self.assertEqual(local_file(MODEL_NAME, model=True), model.resolve())
            self.assertEqual(Path(defaults()["paths"]["model_path"]), model)

    def test_frozen_default_is_user_writable(self):
        with patch.object(sys, "frozen", True, create=True):
            self.assertEqual(default_output(), Path.home() / "zebrAI_fish" / "results")
            self.assertEqual(defaults()["paths"]["output_base_path"], str(default_output()))
        self.assertEqual(default_output(), Path("results"))
