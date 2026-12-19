# zebrAI_fish

[![Download for macOS · Apple Silicon](https://img.shields.io/badge/Download_for_macOS-Apple_Silicon-007AFF?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/Tsutayaaa/zebrAI_fish/releases/download/v2.1.0/zebrAI_fish-2.1.0-macOS-arm64.zip)
[![Download for Windows · x64](https://img.shields.io/badge/Download_for_Windows-x64-0078D4?style=for-the-badge)](https://github.com/Tsutayaaa/zebrAI_fish/releases/download/v2.1.0/zebrAI_fish-2.1.0-Windows-x64.zip)

[![License AGPL v3](https://img.shields.io/badge/License-AGPL--3.0-2E7D32)](../LICENSE)
[![Citation](https://img.shields.io/badge/Citation-CFF-6F42C1)](../CITATION.cff)
[![Release](https://img.shields.io/github/v/release/Tsutayaaa/zebrAI_fish?sort=semver)](https://github.com/Tsutayaaa/zebrAI_fish/releases/latest)
[![Downloads](https://img.shields.io/github/downloads/Tsutayaaa/zebrAI_fish/total?label=Downloads)](https://github.com/Tsutayaaa/zebrAI_fish/releases)
![README views](https://komarev.com/ghpvc/?username=Tsutayaaa-zebrai-fish&label=README%20views&color=blue)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![YOLO weights](https://img.shields.io/badge/YOLO_weights-v1.3-00A896)

[English](../README.md) · **中文说明** · [下载安装](#下载安装) · [使用步骤](#使用步骤) · [五分钟计时](#五分钟从什么时候开始算) · [结果解读](#结果解读) · [开发者指南](#开发者指南)

**[提问、报故障或提建议](https://github.com/Tsutayaaa/zebrAI_fish/issues/new?template=bug.yml)** · [分享实验室测试结果](https://github.com/Tsutayaaa/zebrAI_fish/issues/new?template=lab-test.yml)

**用录像或实时摄像头追踪单条斑马鱼，测量游泳路程、速度、上层停留时间和冻结行为。**

zebrAI_fish 在 Mac 或 Windows 电脑上本地运行。标记鱼缸四角、划定上层区域后，就能查看轨迹、热图、速度曲线和行为时间轴。每次分析都会保存标定信息和逐帧数据，方便从汇总指标回到视频里核对细节。

**下载 → 解压 → 打开** · v2.1.0 两个平台的安装包都内置了 Python 和 v1.3 YOLO 权重。

## 下载安装

| 平台 | 直接下载 | 打开方式 |
| --- | --- | --- |
| macOS · Apple Silicon（M 系列） | [Mac 版 ZIP · 213 MiB](https://github.com/Tsutayaaa/zebrAI_fish/releases/download/v2.1.0/zebrAI_fish-2.1.0-macOS-arm64.zip) | 解压后将 `zebrAI_fish.app` 拖入“应用程序”，双击打开。 |
| Windows · x64 | [Windows 版 ZIP · 286 MiB](https://github.com/Tsutayaaa/zebrAI_fish/releases/download/v2.1.0/zebrAI_fish-2.1.0-Windows-x64.zip) | 右键选择“全部解压”，打开 `zebrAI_fish.exe`，保留旁边的 `_internal` 文件夹。 |

Mac 版适用于 Apple Silicon 机型。Windows 版使用 CPU，无需安装 CUDA。软件**默认使用英文**，在右上角的 **English** 下拉菜单中选择 **Chinese** 即可切换到中文。

首次启动可能需要稍等。Mac 版使用本地临时签名，未经 Apple 公证。Windows 版没有 Authenticode 签名。系统可能会显示安全提示，可前往 [v2.1.0 发布页](https://github.com/Tsutayaaa/zebrAI_fish/releases/tag/v2.1.0) 下载对应的 SHA-256 文件，核对安装包。

## 主要功能

- **单鱼追踪**。分析已有录像，或直接连接摄像头。可分别保存摄像头原视频和带检测标注的回放视频。
- **鱼缸标定**。支持矩形鱼缸和新缸实验（Novel Tank Test，NTT）常用的梯形鱼缸，可选择左斜边或右斜边，按实际尺寸换算毫米。
- **运动与行为统计**。计算累计游泳路程、速度、上层停留（Top）和冻结（Freeze），记录达到阈值的每次事件及其起止时间。
- **结果复核**。对照回放查看轨迹和热图，通过 CSV 定位跟踪中断的位置，在 JSON 中核对分析参数和汇总指标。

## 使用步骤

### 1. 选择录像或摄像头

在**主界面**选择**视频文件**，点击**浏览**打开录像。实时采集时选择**摄像头**，设备编号可以从 `0` 开始尝试。首次使用建议保留内置的 **YOLO 权重**。根据鱼缸形状选择**矩形**或**梯形(NTT)**。

<img src="images/desktop-zh.png" alt="中文主界面示例，已选中 NTT 录像、Control 组和保存预览视频" width="760">

*图中以一段 NTT 录像为例，路径仅供参考。可按需勾选“保存预览视频”。*

### 2. 设置尺寸和输出

打开**鱼缸参数**，输入准备在画面上标记的区域的实际尺寸。矩形默认宽、高各 200 mm。梯形默认顶宽 270 mm、底宽 220 mm、高 145 mm。尺寸填错会直接影响速度和路程。

回到**主界面**，开始前检查以下设置。

| 设置 | 如何选择 |
| --- | --- |
| 输出路径 | 桌面版在 Mac 上默认写入 `~/zebrAI_fish/results`，在 Windows 上默认写入 `%USERPROFILE%\zebrAI_fish\results`。 |
| 组名称和编号 | `Control` 组的 `1` 号对应 `Control_001`。在“导出预览”查看目标文件夹。遇到重名时自动使用下一个空号。 |
| 采样间隔（帧） | `1` 表示逐帧处理，`2` 表示处理第 0、2、4…帧。需要相互比较的录像建议使用相同的采样间隔。 |
| 设置录制时长 | **默认 5 分钟的上限对视频文件也生效**。要分析整段录像，请取消勾选。 |
| 选项和输出 | 勾选需要的指标和图表。“保存预览视频”会输出带标注的 MP4。“保存摄像头原视频”仅适用于摄像头。 |

#### 五分钟从什么时候开始算？

**分析已有录像时，从视频第一帧开始计时。** 使用实时摄像头时，标定完成后会预热约 1 秒，随后开始计时。两种模式都不会等到检测到鱼才开始。追踪中断期间计时继续，这段时间不计入冻结时长。

例如，鱼在 **00:10** 入缸，默认分析到 **05:00** 就结束，入缸后最多只有 **4 分 50 秒**。要从入缸起算满 5 分钟，可以在鱼入缸时开始录像，或在分析前从原视频中另存 **00:10–05:10** 这一段。如果原视频只录到了 05:00，裁剪也无法补足最后 10 秒。

### 3. 在首帧上标定鱼缸

1. 点击**开始跟踪**，按任意顺序点击鱼缸四角。拖动角点微调，或点击**重置**重新选点，完成后按 **Enter**。
2. 如果是梯形鱼缸，按画面中的斜边位置选择 **L**（左侧）或 **R**（右侧）。
3. 如果勾选了**计算顶部时间**，在校正后的画面中拖动红色水平线，线以上为上层区域。默认分界线位于高度的一半。按 **Enter** 开始。

在标定期间按 **Esc** 可取消本次操作。

### 4. 检查追踪效果并保存

在**预览设置**中开启热图或近期轨迹。观察鱼转向和靠近缸壁时，轨迹是否仍跟随鱼体。如果轨迹跟着反光移动，建议先回看对应帧再使用统计结果。

等待分析完成，或点击**停止跟踪**提前结束。也可以在预览窗口按 **q** 或 **Esc**，保留已记录的数据。请等导出完成后再关闭软件，运行信息可在**日志**中查看。

## 结果解读

### Excel 里每帧一行，汇总数据在哪里？

在**输出路径**下找到本次分析的文件夹（例如 `Control_001`），**用记事本或“文本编辑”打开 `summary.json`** 即可查看汇总数据。Excel 打开的 `tracks.csv` 记录了每个采样帧的测量值。v2.1.0 暂不导出 Excel 工作簿。

只想快速查看次数和总时长，可以直接看 **`timeline_chart.png`** 左侧的标签。如果缺少图表或指标，请在重新分析前检查**选项和输出**中的**生成时间轴图**、**计算顶部时间**和**计算Freeze时间**是否已勾选。

| 想了解的指标 | `summary.json` 字段 | 如何解读 |
| --- | --- | --- |
| 上层总时长 | `top_time` | 在分界线上方累计停留的秒数，包含短暂访问。 |
| 上层停留次数和时段 | `top_frequency`、`top_times` | 默认只统计连续停留至少 1.5 秒的访问。 |
| 冻结总时长 | `freeze_time` | 所有已确认冻结事件的累计秒数。 |
| 冻结次数和时段 | `freeze_frequency`、`freeze_times` | 已确认的冻结事件数和每次的起止时间。 |
| 游泳路程和速度 | `total_displacement_mm`、`avg_speed_mm_s` | 累计路程（mm）和平均速度（mm/s）。 |
| 有效追踪时长和末次采样时间 | `observed_s`、`last_sample_s` | 前者累计连续有效定位之间的时长，后者是最后一个采样帧的时间戳，单位均为秒。 |
| 采样数 | `samples`、`status_counts` | 采样总数及各追踪状态的计数，包括漏检。 |

两个 `_frequency` 字段都表示本次分析的事件总次数。`_times` 中的每对数字表示从分析开始算起的起止秒数。例如，`[12.0, 15.5]` 表示一次持续 **3.5 秒**的事件。若 `observed_s` 明显短于分析时长，请结合 `tracks.csv` 和标注回放检查追踪中断的位置。

**冻结判定**综合考虑速度、单步路程和检测框尺寸变化。默认综合得分持续高于 0.8 且达到 1.5 秒才确认冻结。可在 **Freeze/Top设置** 中调整上层停留和冻结阈值。v2.1.0 暂不自动识别**异常急游（erratic movements）**。

### 为什么上层停留了 8 秒，时间轴却只显示一次事件？

下面是一段 **20 秒的模拟轨迹**。鱼第一次进入上层停留了 1 秒，第二次停留了 7 秒，合计 **8 秒**。默认情况下，一次停留达到 1.5 秒才计入事件，因此橙色时间轴只显示第二次访问。第二段蓝条与橙条重叠，表示鱼在上层也出现了冻结行为。

![模拟时间轴，上层停留事件 1 次，冻结事件 2 次，共冻结 5.2 秒](images/timeline_chart.png)

### 每个结果文件夹里有什么

| 文件 | 用途 |
| --- | --- |
| `summary.json` | 累计路程、平均速度、Top 和 Freeze 的时长、次数、起止时间、各状态计数及 `observed_s`。 |
| `tracks.csv` | 每个采样帧一行，包含原始帧号、时间戳、状态、候选数、位置、检测框尺寸、置信度、运动指标和行为标签。空白表示没有有效测量值。 |
| `run.json` | 运行状态、软件版本、设置、原始角点、变换矩阵、分界线、帧率和模型 SHA-256。 |
| `capture.csv` | 摄像头采集时间戳。`stride` 表示按设定跳帧，`dropped` 表示处理积压导致丢帧。 |
| `track_last_frame.png` 和 `heatmap_last_frame.png` | 叠加在末帧上的分段轨迹和热图。热图累积有效定位次数，颜色强度会受采样频率影响。 |
| `speed_plot.png` 和 `timeline_chart.png` | 速度曲线和达到时长阈值的行为事件。 |
| `Control_001.mp4` 和 `Control_001_raw.mp4` | 本例中可选的标注回放和摄像头原视频。 |
| `*_behavior_data.npy` 和 `*_heatmap_data.npy` | 用于后续分析的 NumPy 数据。仅对可信文件启用 `allow_pickle`。 |

如需汇总多组数据或合并热图，可以参考 [Findex](https://github.com/Tsutayaaa/Findex)。

<details>
<summary><strong>指标算法和参数说明</strong></summary>

- **位置**。软件追踪鱼缸内一个 YOLO 检测框的中心。有多个候选时，综合置信度和与上一帧中心的距离进行选择。软件无法区分多条鱼并分别维持身份。
- **空间换算**。默认每毫米对应 5 × 0.6 = 3 个像素。测量值来自标定后的二维平面，实际尺寸、角点和鱼在水体中的深度都会影响估计。
- **路程和速度**。`total_displacement_mm` 累加相邻有效位置之间的路程。`speed_mm_s` 对最近最多 5 个有效区间取滑动平均，确认冻结的区间会回填为 0。`avg_speed_mm_s` 是该序列的算术平均值，原始速度另存为 `raw_speed_mm_s`。
- **上层停留**。按区间终点是否在线上方分类。`top_time` 包含短暂访问。默认只有连续停留至少 1.5 秒才会计入 `top_times` 和 `top_frequency`。
- **冻结**。默认使用最近最多 5 个区间，分别计算平均速度、平均单步路程和检测框宽高变化（宽、高各自的平均绝对变化量取较大值）。三项尺度依次为 10 mm/s、2 mm 和 5 mm。按 `max(0, 1 − 观测值 / 尺度)` 评分，权重依次为 40%、40% 和 20%。综合得分严格大于 0.8 且持续至少 1.5 秒才确认冻结。此分数独立于 YOLO 置信度。可在 **Freeze/Top设置** 中调整阈值。
- **轨迹中断**。`missing`、`outside`、`dropped` 和 `jump` 都会中断轨迹并重置行为统计窗口。路程不会跨缺失段累加。瞬时速度超过 1,000 mm/s 时标记为 `jump`，这项软件质控规则尚未经过生物学验证。
- **计时**。离线文件使用视频时间戳，缺失或不递增时按原帧率推进一帧。摄像头使用单调时钟。导出的 MP4 采用固定帧率，遇到变帧率视频或采集间隔波动时，以 CSV 时间戳为准。

2.0 起调整了标定、计时、缺失处理和冻结确认逻辑。跨版本合并结果前，建议按同一套设置重新分析原视频。详见[验证记录](VALIDATION.zh-CN.md)。

</details>

## 测试反馈与故障上报

[打开反馈表单](https://github.com/Tsutayaaa/zebrAI_fish/issues/new?template=bug.yml)，登录 GitHub，写个简短标题。**正文用中文或英文写一句话就行。** 例如“能否从鱼入缸时开始计时，分析完整的 5 分钟？”

遇到故障时，手边有软件版本、操作系统或报错信息的话，可以顺便写上。测试顺利也欢迎[分享实验室测试结果](https://github.com/Tsutayaaa/zebrAI_fish/issues/new?template=lab-test.yml)。遇到相同问题，可以直接在[已有的 Issue](https://github.com/Tsutayaaa/zebrAI_fish/issues) 下留言。

**正文和附件都会公开。** 请隐去姓名、路径、样本编号和未公开数据。请勿上传视频、完整日志、`run.json` 或结果目录。

## 常见问题

| 现象 | 优先检查 |
| --- | --- |
| 长视频分析到 5 分钟就停了 | 开始前取消勾选“设置录制时长”。 |
| 摄像头没有画面 | 检查系统相机权限，关闭占用相机的其他程序，再尝试其他设备编号。 |
| Windows 启动时提示缺少依赖 | 重新完整解压 ZIP，确保 `_internal` 和程序在同一目录。 |
| 热图出现异常亮点 | 回看标注视频，查看是否有反光干扰，并核对 `tracks.csv` 中的 `candidates`、`confidence` 和 `status`。 |
| 速度明显异常 | 核对实际尺寸、角点、斜边方向和时间戳，检查 `raw_speed_mm_s` 中的跳变。 |

## 引用与许可

如果研究中使用了 zebrAI_fish，请引用实际使用的软件版本。可在 GitHub 仓库首页选择 **Cite this repository**，或下载 [CITATION.cff](../CITATION.cff)。

> He, S. (2026). *zebrAI_fish* (Version 2.1.0) [Computer software]. GitHub. [v2.1.0](https://github.com/Tsutayaaa/zebrAI_fish/releases/tag/v2.1.0)

本项目软件采用 [GNU Affero 通用公共许可证第 3 版](../LICENSE)（`AGPL-3.0-only`）。模型来源、训练信息和已知限制见[模型卡](../MODEL_CARD.md#中文说明)。依赖项的授权见[第三方声明](../THIRD_PARTY_NOTICES.md#中文说明)。实验录像及单独发布的数据集不在软件许可范围内。

## 开发者指南

项目编辑、提交信息、PR 和发布说明默认使用英文。操作流程变更时，请同步更新[英文主页](../README.md)和中文说明。

### 从源码运行

准备带 Tk 的 Python 3.11 和 Git LFS，激活环境后在仓库根目录执行以下命令。

```bash
git lfs pull --include="zebrafish_AI_v1.3.pt"
python -m pip install -r requirements.txt
python -m zebrai
```

v1.3 权重应为 5,492,435 字节。仅加载可信来源的模型。在 PyCharm 中选择模块名 `zebrai`，工作目录选仓库根目录。源码模式默认输出到 `./results`。

### 无界面分析

```bash
python -m zebrai "NTT_01.mp4" --corners 139 117 842 117 827 420 237 414 --side left --division 0.46 --group Control --seconds 0 --preview-video
```

请将文件名和四组角点替换为自己视频的原始像素坐标。分界线比例从鱼缸顶部向下计算。矩形鱼缸省略 `--side`，`--seconds 0` 表示分析整段文件。使用 `python -m zebrai --help` 查看完整选项。

<details>
<summary><strong>Python 接口与测试</strong></summary>

如需自定义鱼缸尺寸，可参考下面的矩形鱼缸示例。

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

单元测试使用合成视频和模拟相机。窗口测试需要图形桌面、模型权重和本地 NTT 01、FreezeDemo 录像。清单脚本只读检查本地素材，校验脚本从 CSV 独立重算指标并比对 JSON。仓库不包含实验录像。

[运行流程](../zebrai/session.py)连接[配置](../zebrai/config.py)、[标定](../zebrai/geometry.py)、[检测](../zebrai/detection.py)、[视频与采集](../zebrai/video.py)、[行为统计](../zebrai/behavior.py)和[导出](../zebrai/output.py)。

</details>

[打包与分发](PACKAGING.zh-CN.md) · [版本变更](CHANGELOG.zh-CN.md) · [验证记录](VALIDATION.zh-CN.md) · [反馈问题](https://github.com/Tsutayaaa/zebrAI_fish/issues/new/choose)
