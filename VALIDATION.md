# Validation records

[中文说明](docs/VALIDATION.zh-CN.md) · [Model card](MODEL_CARD.md) · [Build and verification](PACKAGING.md)

## v2.1.0 desktop packages · 2026-12-15

The builds used commit `963935c`, PyInstaller 6.19.0 and community hooks 2026.11. Each platform passed 19 automated tests. The packaged app then launched from a temporary directory outside the project and processed a three-frame synthetic video using the bundled v1.3 weights. The test exercised Tk widgets, real YOLO inference, MP4 decoding, plots and data export.

| Platform | Environment | Coverage |
| --- | --- | --- |
| macOS arm64 | Python 3.11.11, Tk 8.6.14 | Built and extracted the ZIP locally, verified the signature and analyzed a real recording |
| Windows x64 | Python 3.11.9, Tk 8.6.12 | [GitHub Actions build and packaged app test](https://github.com/Tsutayaaa/zebrAI_fish/actions/runs/49332425432) with CPU PyTorch |

On macOS, the extracted app processed the first ten seconds of NTT 01 from a temporary path containing spaces and Chinese characters, without an active Conda environment. All fields in `tracks.csv` matched the v2.0 baseline across 151 frames. The Windows test used no private footage. Neither platform was tested with a physical camera over a long recording session.

SHA-256 digests for the published archives follow. Rebuilds can produce different ZIP digests.

```text
e5dbd25d9c653f567a8d061c7722e4e9147f03fc2c6a6673b242399eef71f528  zebrAI_fish-2.1.0-macOS-arm64.zip
bd108103cde71b298bed704d9836288ee1ea56cbc8aca5c8aed0d014f64ce3d0  zebrAI_fish-2.1.0-Windows-x64.zip
```

## v2.0 local baseline

Tests ran on 2026-12-14 and 2026-12-15 on macOS with Python 3.11 and Ultralytics 8.3.232. The single-class detector used `zebra_fish` and the v1.3 weights with SHA-256 `9e8fc40be97addb969910264e4ef4859c745033396afd499d696822955b4eeaa`. Source media were preserved.

### Video regression

All recordings ran to completion at stride 1. Corners and division lines were estimated from the footage. The tests used the legacy tank dimensions. The table reports software outputs without frame-by-frame manual behavior labels.

| Local output folder | Valid / sampled frames | Missing | Last sample (s) | Freeze count / seconds | Top count / seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| `results/NTT01_001` | 4489 / 4501 | 12 | 299.90 | 0 / 0 | 13 / 46.63 |
| `results/NTT02_001` | 2029 / 2030 | 1 | 135.27 | 0 / 0 | 3 / 8.67 |
| `results/FreezeDemo_001` | 2990 / 2990 | 0 | 99.63 | 7 / 69.23 | 0 / 0 |
| `results/FreezeTest_001` | 2997 / 2999 | 2 | 299.80 | 8 / 73.60 | 0 / 0 |

- **NTT 01 and 02** used 1024 × 576 video, a left slope, corners (139,117), (842,117), (827,420), (237,414) and division 0.46. After subtracting about 0.066 seconds from the NTT 02 timestamps, the median distance between corresponding centers and the first part of NTT 01 was about 0.92 rectified pixels. The two recordings overlap substantially and should not count as independent replicates.
- **FreezeDemo** used 1920 × 1080 at 30 FPS with corners (418,132), (1312,125), (1302,1001), (449,1000). **FreezeTest** used 1280 × 720 at 10 FPS with corners (278,88), (875,81), (869,668), (299,666). Both used a rectangle and division 0.51. Whether they came from the same experiment is unknown.
- The four CSV files passed checks for increasing timestamps, frame IDs, millimeter conversion, distance, speed and event intervals against JSON. NumPy summaries agreed with JSON. Heatmap totals matched valid positions. All 16 PNGs opened successfully. Decoding the annotated NTT 01 MP4 returned 4,501 frames.
- **Coverage alone cannot establish precision, recall or Freeze accuracy.** Verify tank dimensions, the zone definition, timing and annotation criteria before analyzing experimental data.

### Local media inventory

`results/demo_inventory.csv` indexes the original filenames. Four AVI files in `_DemoTest` were readable. NTT 03 and NTT Heatmap already contained boxes or trajectories and served only as historical outputs. The two PNGs at the top level were also historical outputs.

Fifteen MP4 files were Git LFS pointers. FreezeDemo and FreezeTest were restored from the project repository to `results/restored` and verified against their original hashes. The app can verify and use these copies when the pointer is selected. The remaining 13 files included older experimental groups and were excluded. Local restored files and results are ignored by Git.

YOLO processed all 18 original images. Visual screening identified 15 tank images, one screenshot of fish image search results and two likely negatives. Multi-fish images and the screenshot were used only to inspect detector output. A street scene produced no detection. A cycling image produced one box at about 0.772 confidence and remains a false-positive regression case. No model or threshold was adjusted based on this finding.

### Scope

- All 17 tests at the time passed. A simulated source verified that inference stride did not affect raw video recording. No extended physical camera test was performed.
- The Tk smoke test exercised language switching, calibration cancellation, repeated start protection, both tank shapes, preview, early stop, saving and number increments.
- Defaults matched the original `CONFIG` for `features`, `preview_settings`, `tank`, `image_processing`, `freeze_detection` and `recording`. Legacy absolute Windows video paths were removed. The model was not retrained. The server-side package and training pipeline were outside this validation.
