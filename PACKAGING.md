# Desktop packaging

[中文说明](docs/PACKAGING.zh-CN.md) · [User guide](README.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

[PyInstaller](https://pyinstaller.org/en/stable/) builds the app on its target operating system. From a Mac, use a Windows runner in GitHub Actions to build the Windows package. Both platforms use the same [build script](scripts/build.py) and [specification](packaging/zebrAI_fish.spec).

## Install a release

| Platform | Archive | Launch |
| --- | --- | --- |
| Apple Silicon Mac | `zebrAI_fish-2.1.0-macOS-arm64.zip` | Extract with Archive Utility. Move `zebrAI_fish.app` into Applications. |
| Windows x64 | `zebrAI_fish-2.1.0-Windows-x64.zip` | Choose **Extract All** and open `zebrAI_fish.exe`. Move the entire folder if needed. |

Keep `_internal` next to the executable on Windows. The Windows build uses CPU PyTorch and needs no CUDA installation. Both packages include the model, Tk, inference and plotting dependencies. Experiment files stay out of the packages. Results default to `~/zebrAI_fish/results` on macOS and `%USERPROFILE%\zebrAI_fish\results` on Windows.

The Mac app is signed ad hoc, without a Developer ID signature or Apple notarization. The Windows executable has no Authenticode signature. The OS may show a trust prompt. Check camera permissions before live capture.

## Build with GitHub Actions

1. Open [Desktop packages](https://github.com/Tsutayaaa/zebrAI_fish/actions/workflows/desktop.yml), select **Run workflow**, choose the revision and select the Windows or macOS runner. The [workflow](.github/workflows/desktop.yml) also runs automatically on selected code, test, packaging and model changes on `codex/desktop-packaging-2.1`. Documentation-only pushes do not trigger it.
2. Open the successful run and download its artifact. Extract the outer Actions archive, then the platform ZIP. Artifacts expire after 14 days.
3. Save the ZIP and its checksum for distribution. The workflow does not merge code or publish a release.

The workflow uses read-only repository access. Checkout retrieves the tracked model via Git LFS. The self-test creates synthetic footage. Only the ZIP and SHA-256 files in `release` are uploaded.

## Build locally

Use Python 3.11 with Tk and Git LFS. From the repository root, run `git lfs pull --include="zebrafish_AI_v1.3.pt"`. The build rejects a pointer or a file with the wrong digest.

### macOS arm64

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r packaging/requirements.txt
.venv/bin/python -m scripts.build
```

### Windows x64 PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-deps torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r packaging/requirements.txt
.\.venv\Scripts\python.exe -m scripts.build
```

The build runs the unit tests, creates the app under `dist` and launches its self-test in a separate temporary directory. A successful build writes `release/*.zip` and a matching `.sha256` file. Rebuilding the same platform and version replaces those local files. The directory layout avoids unpacking PyTorch at every launch.

Builds from this revision include the license, third-party notices, citation file and model card under `Contents/Resources/notices` on macOS or `_internal/notices` on Windows. The published v2.1.0 packages predate this change.

## Verify the package

- On macOS, run `shasum -a 256 -c *macOS*.sha256` in `release`. On Windows, run `Get-FileHash .\*Windows*.zip -Algorithm SHA256` and compare the result with the matching checksum file.
- For local diagnostics, run `dist/zebrAI_fish.app/Contents/MacOS/zebrAI_fish --self-test report.json` on macOS. In the extracted Windows folder, run `Start-Process .\zebrAI_fish.exe -ArgumentList '--self-test','report.json' -Wait`.
- A report with `ok` set to `true` confirms that Tk, model inference, AVI input, MP4 encoding and decoding, plotting and data exports ran successfully. The test does not use a physical camera or measure detection accuracy.
