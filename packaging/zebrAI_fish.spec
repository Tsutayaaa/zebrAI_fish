"""Native PyInstaller build. Run from the repository via python -m scripts.build."""

from hashlib import file_digest
from pathlib import Path
import os
import sys
from PyInstaller.utils.hooks import copy_metadata

root = Path(SPECPATH).parent
sys.path.insert(0, str(root))
from zebrai import __version__
from zebrai.config import MODEL_NAME, MODEL_SHA256

name = "zebrAI_fish"
model = root / MODEL_NAME
with model.open("rb") as f:
    if file_digest(f, "sha256").hexdigest() != MODEL_SHA256:
        raise SystemExit("Incorrect model or LFS pointer. Run git lfs pull first.")

data = [(str(model), ".")]
for document in ("LICENSE", "THIRD_PARTY_NOTICES.md", "CITATION.cff", "MODEL_CARD.md"):
    data.append((str(root / document), "notices"))
for license_file in (Path(sys.base_prefix) / "LICENSE.txt", Path(os.__file__).parent / "LICENSE.txt"):
    if license_file.is_file():
        data.append((str(license_file), "notices/python"))
        break
for dist in ("ultralytics", "torch", "torchvision", "numpy", "opencv-python", "matplotlib", "pillow"):
    data.extend(copy_metadata(dist))

a = Analysis(
    [str(root / "zebrai" / "__main__.py")],
    pathex=[str(root)],
    datas=data,
    hiddenimports=["ultralytics.models", "ultralytics.models.yolo.detect", "PIL._tkinter_finder"],
    hooksconfig={"matplotlib": {"backends": ["Agg"]}},
    excludes=["IPython", "pytest", "tensorboard", "PyQt5", "PyQt6", "PySide2", "PySide6"],
)
pyz = PYZ(a.pure)
options = {}
if sys.platform == "win32":
    from PyInstaller.utils.win32.versioninfo import (
        VSVersionInfo,
        FixedFileInfo,
        StringFileInfo,
        StringTable,
        StringStruct,
        VarFileInfo,
        VarStruct,
    )

    version = tuple(map(int, __version__.split("."))) + (0,)
    info = {
        "ProductName": name,
        "FileDescription": "zebrAI_fish desktop tracker",
        "FileVersion": __version__,
        "ProductVersion": __version__,
        "OriginalFilename": name + ".exe",
    }
    options["version"] = VSVersionInfo(
        ffi=FixedFileInfo(filevers=version, prodvers=version, fileType=1, OS=0x40004),
        kids=[
            StringFileInfo(
                [StringTable("040904B0", [StringStruct(k, v) for k, v in info.items()])]
            ),
            VarFileInfo([VarStruct("Translation", [1033, 1200])]),
        ],
    )
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=name,
    console=False,
    upx=False,
    disable_windowed_traceback=False,
    **options
)
bundle = COLLECT(exe, a.binaries, a.datas, name=name, upx=False)
if sys.platform == "darwin":
    app = BUNDLE(
        bundle,
        name=name + ".app",
        bundle_identifier="io.github.tsutayaaa.zebraifish",
        version=__version__,
        info_plist={
            "CFBundleShortVersionString": __version__,
            "NSHighResolutionCapable": True,
            "NSCameraUsageDescription": (
                "Record video to track zebrafish movement. 使用摄像头采集斑马鱼视频并追踪运动。"
            ),
        },
    )
