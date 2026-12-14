# zebrAI_fish

[![Download for macOS · Apple Silicon](https://img.shields.io/badge/Download_for_macOS-Apple_Silicon-007AFF?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/Tsutayaaa/zebrAI_fish/releases/download/v2.1.0/zebrAI_fish-2.1.0-macOS-arm64.zip)
[![Download for Windows · x64](https://img.shields.io/badge/Download_for_Windows-x64-0078D4?style=for-the-badge)](https://github.com/Tsutayaaa/zebrAI_fish/releases/download/v2.1.0/zebrAI_fish-2.1.0-Windows-x64.zip)

[![License AGPL v3](https://img.shields.io/badge/License-AGPL--3.0-2E7D32)](LICENSE)
[![Citation](https://img.shields.io/badge/Citation-CFF-6F42C1)](CITATION.cff)
[![Release](https://img.shields.io/github/v/release/Tsutayaaa/zebrAI_fish?sort=semver)](https://github.com/Tsutayaaa/zebrAI_fish/releases/latest)
[![Downloads](https://img.shields.io/github/downloads/Tsutayaaa/zebrAI_fish/total?label=Downloads)](https://github.com/Tsutayaaa/zebrAI_fish/releases)
![README views](https://komarev.com/ghpvc/?username=Tsutayaaa-zebrai-fish&label=README%20views&color=blue)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![YOLO weights](https://img.shields.io/badge/YOLO_weights-v1.3-00A896)

**English** · [中文说明](docs/README.zh-CN.md) · [Install](#download-and-install) · [How to use](#how-to-use) · [Results](#reading-your-results) · [For developers](#for-developers)

**[Report a bug](https://github.com/Tsutayaaa/zebrAI_fish/issues/new?template=bug.yml)** · **[Share a lab test](https://github.com/Tsutayaaa/zebrAI_fish/issues/new?template=lab-test.yml)** · [How to report](#testing-and-bug-reports)

**Track a single zebrafish from a video or live camera and measure where it swims, how fast it moves and when it freezes.**

zebrAI_fish runs locally on your Mac or Windows PC. Mark the tank corners, set the upper zone and review the track alongside a heatmap, speed plot and behavior timeline. Each run saves the calibration and frame-level measurements so you can trace a summary value back to the video.

**Download → Unzip → Open** · Both v2.1.0 packages include Python and the v1.3 YOLO weights.

## Download and install

| Platform | Direct download | Open the app |
| --- | --- | --- |
| macOS · Apple Silicon (M series) | [Mac ZIP · 213 MiB](https://github.com/Tsutayaaa/zebrAI_fish/releases/download/v2.1.0/zebrAI_fish-2.1.0-macOS-arm64.zip) | Unzip, drag `zebrAI_fish.app` into Applications and double-click it. |
| Windows · x64 | [Windows ZIP · 286 MiB](https://github.com/Tsutayaaa/zebrAI_fish/releases/download/v2.1.0/zebrAI_fish-2.1.0-Windows-x64.zip) | Choose **Extract All** and open `zebrAI_fish.exe`. Keep the `_internal` folder beside it. |

The Mac package requires Apple Silicon. The Windows build uses the CPU and needs no CUDA installation. The app opens in **English**. Select **Chinese** in the upper-right menu to switch languages.

The first launch may take a moment. macOS may show a warning because the app has an ad hoc signature and lacks Apple notarization. The Windows build has no Authenticode signature. Check the [v2.1.0 release and SHA-256 files](https://github.com/Tsutayaaa/zebrAI_fish/releases/tag/v2.1.0) if you need to verify a download.

## What you can do

- **Track one fish per tank.** Analyze an existing recording or capture a camera feed. Save the original camera video and an annotated replay independently.
- **Calibrate in millimeters.** Choose a rectangle or a trapezoid with a left or right sloping wall for the novel tank test (NTT).
- **Measure movement and behavior.** Calculate swimming distance, speed, upper-zone occupancy (Top) and freezing (Freeze). Review the start and end of each qualifying event.
- **Inspect the evidence.** Compare the trajectory and heatmap with the replay. Use the CSV to locate tracking gaps and the JSON files to check settings and totals.

## How to use

### 1. Choose the recording

On **Main Interface**, choose **Video File → Browse** or **Camera** and a device number (start with `0`). Leave **YOLO weights** at the bundled model for your first run. Choose **Rectangle** or **Trapezoid(NTT)** to match the tank.

<img src="docs/images/desktop-en.png" alt="English main window with an example NTT video, Control group and preview recording enabled" width="760">

*Example setup for a recorded NTT session. The file paths are illustrative. Preview recording is optional.*

### 2. Set the scale and output

In **Tank Settings**, enter the dimensions of the area you will mark. The defaults are 200 × 200 mm for a rectangle and 270 mm top width, 220 mm bottom width and 145 mm height for a trapezoid. A wrong dimension changes the reported speed and distance.

Back on **Main Interface**, check these settings before starting.

| Setting | What to choose |
| --- | --- |
| **Output Path** | The desktop app saves to `~/zebrAI_fish/results` on Mac or `%USERPROFILE%\zebrAI_fish\results` on Windows by default. |
| **Group Name** and **Number** | `Control` and `1` give `Control_001`. Check **Export Preview** for the folder. The app advances to the next free number if needed. |
| **Frame stride** | `1` processes every frame. `2` samples frames 0, 2, 4 and so on. Keep this consistent across recordings you plan to compare. |
| **Set Record Time** | The default **5-minute limit also applies to files**. Clear it to analyze an entire video. |
| **Options & Output** | Enable the metrics and plots you need. Select **Save Preview Video** for an annotated MP4. **Save raw camera video** applies only to cameras. |

### 3. Calibrate on the first frame

1. Click **Start Tracking**. Click the four corners of the tank in any order. Drag a point to adjust it or use **Reset**, then press **Enter**.
2. For a trapezoid, press **L** or **R** for the slanted wall as seen in the image.
3. With **Calculate Top Time** enabled, drag the red line on the corrected view to set the lower edge of the upper zone. It starts halfway down. Press **Enter** to begin.

Press **Esc** during calibration to cancel without starting a run. Camera recording begins after a short warm-up.

### 4. Review the track and save

Use **Preview Settings** to show the heatmap or recent trajectory. Check that the track follows the fish through turns and near the walls. If you see reflections being tracked, review those frames before using the results.

Let the run finish, click **Stop Tracking**, or press **q** or **Esc** in the preview to save a partial run. Wait for export to finish before closing the app. Check **Log** for messages.

## Reading your results

Open `summary.json` first. Compare `observed_s` with the recording duration. It counts time between consecutive valid positions. If coverage is low, inspect `tracks.csv` and the replay before interpreting the totals.

### Why does the timeline show only one Top event?

In this **20-second synthetic example**, the fish spends 1 second above the line on its first visit and 7 seconds on its second. Both visits contribute to **8 seconds of Top time**. Only the longer visit reaches the default 1.5-second threshold, so the orange row shows **one event**. The second blue bar overlaps it because a fish can freeze in the upper zone.

![Example timeline showing one Top event and two Freeze events totaling 5.2 seconds](docs/images/timeline_chart.png)

### Files in a run folder

| File | What to look for |
| --- | --- |
| `summary.json` | Distance, mean speed, Top and Freeze durations, event counts, time ranges, tracking status counts and `observed_s`. |
| `tracks.csv` | One row per sampled frame with the original frame number, timestamp, status, candidate count, position, box size, confidence, movement and behavior labels. Blank measurements are unavailable. |
| `run.json` | Run status, app version, settings, original corners, transform, zone boundary, frame rate and model SHA-256. |
| `capture.csv` | Camera timestamps. `stride` marks intentional skips and `dropped` marks frames lost to processing backlog. |
| `track_last_frame.png` and `heatmap_last_frame.png` | Track segments and detection counts overlaid on the last frame. Heatmap intensity counts observations and depends on sampling rate. |
| `speed_plot.png` and `timeline_chart.png` | Speed over time and qualifying behavior events. |
| `Control_001.mp4` and `Control_001_raw.mp4` | Optional annotated replay and original camera video for this example. |
| `*_behavior_data.npy` and `*_heatmap_data.npy` | NumPy data for downstream analysis. Only enable `allow_pickle` for trusted files. |

For group summaries and combined heatmaps, see [Findex](https://github.com/Tsutayaaa/Findex).

<details>
<summary><strong>How the measurements are calculated</strong></summary>

- **Position.** YOLO supplies bounding boxes. The tracker follows one center inside the tank, using confidence and proximity to the previous center when several candidates appear. It cannot maintain separate identities for multiple fish.
- **Scale.** The default transform uses 5 × 0.6 = 3 pixels/mm. The measurements describe motion in a calibrated 2D plane. Tank dimensions, corner placement and depth can affect the estimates.
- **Distance and speed.** `total_displacement_mm` sums valid steps along the path. `speed_mm_s` averages up to five recent intervals. Confirmed Freeze intervals are set to zero in this series. `avg_speed_mm_s` is its arithmetic mean. Check `raw_speed_mm_s` for the original values.
- **Top.** The end position determines whether an interval is above the line. `top_time` includes short visits. `top_times` and `top_frequency` include visits lasting at least 1.5 seconds by default.
- **Freeze.** The default window covers up to five intervals. Mean speed, mean step length and the larger of the mean absolute width and height changes use scales of 10 mm/s, 2 mm and 5 mm. Each component scores `max(0, 1 − value / scale)`. Their weights are 40%, 40% and 20%. The combined score must stay strictly above 0.8 for at least 1.5 seconds. This score is independent of YOLO confidence. Adjust thresholds in **Freeze/Top Detection**.
- **Gaps.** `missing`, `outside`, `dropped` and `jump` interrupt the track and reset event windows. Distance never bridges a gap. The jump cutoff of 1,000 mm/s is a software quality check without biological validation.
- **Timing.** Files use video timestamps, advancing by one frame at the original FPS when timestamps are missing or fail to increase. Cameras use a monotonic clock. For variable timing, use the CSV timestamps because exported MP4s have a fixed frame rate.

Version 2 changed calibration, timing, gap handling and Freeze confirmation. Reanalyze older videos with matching settings before pooling results across versions. See the [validation notes](VALIDATION.md).

</details>

## Testing and bug reports

Real-world testing of v2.1.0 is still limited, especially for extended camera sessions. **Successful runs are useful too.** Reports are voluntary. GitHub Issues and their attachments are public.

1. Sign in to GitHub. [Search bug reports](https://github.com/Tsutayaaa/zebrAI_fish/issues?q=is%3Aissue+label%3Abug) and add details to a matching issue, or choose a form below. English and Chinese are welcome.
2. Give the issue a short title after the prefix. Include the app version (window title or ZIP name), OS version and whether you used the desktop package or source.
3. Review the text and any attachments, tick the sharing confirmation and select **Create**. Use **Log** in the app for errors. Find results under **Output Path**.

| Form | What to include |
| --- | --- |
| [Report a bug](https://github.com/Tsutayaaa/zebrAI_fish/issues/new?template=bug.yml) | One problem per issue. List the steps and settings, how often it happened, and expected versus actual results. Include the exact error or an example timestamp and frame number if available. A startup failure needs no output files. |
| [Share a lab test](https://github.com/Tsutayaaa/zebrAI_fish/issues/new?template=lab-test.yml) | One setup per report. Include the tank dimensions, input, resolution, FPS, duration, stride, outcome and what you checked manually. For example, “Three 10-minute runs completed. Checked 00:20–00:40 against the video. The tracker lost the fish at 00:32 near a reflection.” |

**Text is enough.** If your lab permits it, copy `samples`, `observed_s` and `status_counts` from `summary.json`. For a tracking problem, paste a few relevant `frame_id`, `timestamp_s` and `status` values from `tracks.csv`. For camera issues, check `capture.csv` for `dropped` frames. Counts describe coverage. State separately whether you reviewed the video.

**Before posting**, remove names, sample IDs, file paths and unpublished results. Check screenshot overlays and filenames. Skip attachments if unsure. Never upload raw footage, complete logs, `run.json` or the whole output folder.

[View bug reports](https://github.com/Tsutayaaa/zebrAI_fish/issues?q=is%3Aissue+label%3Abug) · [View lab test reports](https://github.com/Tsutayaaa/zebrAI_fish/issues?q=is%3Aissue+label%3Alab-test)

## Troubleshooting

| Symptom | First check |
| --- | --- |
| A long file stops after five minutes | Clear **Set Record Time** before starting. |
| Camera preview is unavailable | Check camera permission, close other camera apps and try another device number. |
| Windows cannot find a dependency | Extract the whole ZIP again and keep the executable with `_internal`. |
| The heatmap has unexpected bright spots | Check the annotated video for reflections and inspect `candidates`, `confidence` and `status` in `tracks.csv`. |
| Speed looks implausible | Verify the measured dimensions, corners, slanted wall and timestamps. Check `raw_speed_mm_s` for jumps. |

## Citation and license

If you use zebrAI_fish in your research, please cite the version you used. Select **Cite this repository** on GitHub or download [CITATION.cff](CITATION.cff).

> He, S. (2026). *zebrAI_fish* (Version 2.1.0) [Computer software]. GitHub. [v2.1.0](https://github.com/Tsutayaaa/zebrAI_fish/releases/tag/v2.1.0)

The project software is licensed under the [GNU Affero General Public License, version 3](LICENSE) (`AGPL-3.0-only`). See the [model card](MODEL_CARD.md) for provenance and limitations and [third-party notices](THIRD_PARTY_NOTICES.md) for dependency licenses. The software license excludes experimental recordings and separately distributed datasets.

## For developers

Use English by default for edits, commits, pull requests and release notes. Keep the [Chinese guide](docs/README.zh-CN.md) in sync when the workflow changes.

### Run from source

Use Python 3.11 with Tk and Git LFS. From the repository root in an activated environment, run

```bash
git lfs pull --include="zebrafish_AI_v1.3.pt"
python -m pip install -r requirements.txt
python -m zebrai
```

The v1.3 weights should be 5,492,435 bytes. Load only trusted models. In PyCharm, run module `zebrai` from the repository root. Source runs default to `./results`.

### Analyze a video without the desktop

```bash
python -m zebrai "NTT_01.mp4" --corners 139 117 842 117 827 420 237 414 --side left --division 0.46 --group Control --seconds 0 --preview-video
```

Replace the file and all four pixel pairs with your own original-frame coordinates. The division is measured from the top as a fraction of tank height. Omit `--side` for a rectangle. `--seconds 0` processes the entire file. See `python -m zebrai --help` for all options.

<details>
<summary><strong>Python API and tests</strong></summary>

Use the Python API for custom tank dimensions. This example assumes a rectangular tank.

```python
from zebrai.config import defaults
from zebrai.geometry import Calibration
from zebrai.session import run

cfg = defaults()
cfg["paths"].update(video_path="example.mp4", video_output_name="Control", output_base_path="results")
cfg["tank"]["rectangle"].update(real_width_mm=200, real_height_mm=200)
cal = Calibration([(418, 132), (1312, 125), (1302, 1001), (449, 1000)], division=0.51)
result = run(cfg, cal)
print(result.folder, result.summary)
```

```bash
python -m unittest discover -v
python -m tests.gui_smoke
python -m scripts.demo_inventory --detect-images
python -m scripts.check_results results/Control_001
```

Unit tests use synthetic videos and mock cameras. The GUI smoke test requires a desktop, weights and local NTT 01 and FreezeDemo recordings. The inventory reads local test media. The results checker recomputes metrics from the CSV and compares them with the JSON summary. Test recordings are excluded from the repository.

[Session](zebrai/session.py) connects [configuration](zebrai/config.py), [calibration](zebrai/geometry.py), [detection](zebrai/detection.py), [video capture](zebrai/video.py), [behavior](zebrai/behavior.py) and [export](zebrai/output.py).

</details>

[Build desktop packages](PACKAGING.md) · [Changelog](CHANGELOG.md) · [Validation](VALIDATION.md) · [Report an issue](https://github.com/Tsutayaaa/zebrAI_fish/issues/new/choose)
