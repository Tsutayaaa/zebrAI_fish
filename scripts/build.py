"""Build and smoke-test the native application, then create a portable archive."""

import json
import os
import platform
from hashlib import file_digest
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from zebrai import __version__
from zebrai.config import MODEL_SHA256

ROOT = Path(__file__).resolve().parents[1]
NAME = "zebrAI_fish"


def check_app(exe):
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "TCL_LIBRARY", "TK_LIBRARY", "VIRTUAL_ENV"):
        env.pop(key, None)
    with tempfile.TemporaryDirectory(prefix="zebrAI check ") as tmp:
        report = Path(tmp) / "report.json"
        env["YOLO_CONFIG_DIR"] = tmp
        env["MPLCONFIGDIR"] = tmp
        proc = subprocess.run(
            [exe, "--self-test", report], cwd=tmp, env=env, timeout=180, check=False
        )
        if not report.exists():
            raise SystemExit(f"Application exited without a report (exit {proc.returncode})")
        info = json.loads(report.read_text(encoding="utf-8"))
        print(json.dumps(info, ensure_ascii=False, indent=2))
        if (
            proc.returncode
            or not info["ok"]
            or info["model_sha256"] != MODEL_SHA256
            or info["version"] != __version__
        ):
            raise SystemExit("Packaged application failed its self-test")


def main():
    if sys.platform not in ("darwin", "win32"):
        raise SystemExit("Build on macOS or Windows with Python 3.11")
    os.chdir(ROOT)
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", MPLBACKEND="Agg")
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-v"], check=True)
    subprocess.run(
        [sys.executable, "-m", "PyInstaller", "--noconfirm", "packaging/zebrAI_fish.spec"],
        check=True,
    )
    release = ROOT / "release"
    release.mkdir(exist_ok=True)
    mac = sys.platform == "darwin"
    target = f"macOS-{platform.machine()}" if mac else "Windows-x64"
    archive = release / f"{NAME}-{__version__}-{target}.zip"
    if mac:
        app = ROOT / "dist" / f"{NAME}.app"
        check_app(app / "Contents" / "MacOS" / NAME)
        subprocess.run(["codesign", "--verify", "--deep", "--strict", app], check=True)
        subprocess.run(["ditto", "-c", "-k", "--keepParent", app, archive], check=True)
    else:
        check_app(ROOT / "dist" / NAME / f"{NAME}.exe")
        shutil.make_archive(str(archive.with_suffix("")), "zip", ROOT / "dist", NAME)
    with archive.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    archive.with_suffix(".zip.sha256").write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    print(f"Built {archive} ({digest})")


if __name__ == "__main__":
    main()
