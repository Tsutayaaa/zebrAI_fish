# Changelog

[中文说明](docs/CHANGELOG.zh-CN.md) · [User guide](README.md) · [Releases](https://github.com/Tsutayaaa/zebrAI_fish/releases)

## Unreleased

- Add bilingual GitHub forms for bug reports and lab test results, with privacy and reporting guidance.
- Adopt GNU AGPL v3 and add third-party notices, software citation metadata and a model card.
- Make English the primary documentation language and retain Chinese guides. Display progress and common errors in the selected desktop language. The command line defaults to English.
- Include project notices in future desktop builds and put English first in the macOS camera prompt. The published v2.1.0 archives remain unchanged.

## v2.1.0 · 2026-12-15

- Ship a macOS application for Apple Silicon and a portable Windows x64 build. Packaging verifies the v1.3 weights and bundles them with the app. Desktop results default to the user's home directory.
- Add packaged app self-tests, ZIP checksums and a GitHub Actions workflow. See [Packaging](PACKAGING.md).
- Retire `main_tracker.py`, `zebrAI_fish_1.1.0.py` and `zebrAI_fish_2.0.py`. The desktop, CLI and PyInstaller now share `zebrai/__main__.py`.
- Keep the behavior calculations and default experiment settings from v2.0.0.

## v2.0.0 · 2026-12-15

The first 2.x release reorganized single-fish tracking and data processing while retaining the v1.3 detector and v1.1.0 behavior parameters.

### Changes

- Desktop and CLI runs share the same analysis pipeline. Calibration, capture, detection, behavior analysis and export can be tested separately.
- Corrected the conversion to millimeters, video timestamps, timing with frame strides and Freeze confirmation at the end of a recording. Missing positions, out-of-tank detections and large jumps break the track.
- Separated camera capture from inference. Raw and annotated videos stream to disk. A run uses the next available number if its destination exists.
- Retained NumPy, figure and video outputs. Added frame-level tracks, run settings, calibration records and a JSON summary.

### Migrating from v1.1.0

- Use Python 3.11 and launch with `python -m zebrai`. The legacy launchers remained available in v2.0.0 only during the transition to v2.1.0. Migrate calls to legacy internal classes to `zebrai.session.run`.
- Corrections to measurements and event boundaries can affect results. Reanalyze the same recordings with matching calibration before comparing versions.
- See [Validation](VALIDATION.md) for coverage and remaining limitations.
