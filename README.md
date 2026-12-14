# zebrAI_fish 2.1.0

[打包与分发](PACKAGING.md) · [版本变更](CHANGELOG.md) · [本地验证记录](VALIDATION.md)

单鱼视频与摄像头追踪，支持矩形鱼缸、左右梯形 NTT 鱼缸、上下区停留、Freeze、游泳速度、累计路程、热图、轨迹、时间轴及录像。沿用 v1.3 检测权重与 1.1.0 的行为参数。

## 使用桌面版

下载对应平台的 ZIP 并完整解压。程序包含 Python 运行时及 v1.3 模型，首次启动可能需要一些时间。

- macOS Apple Silicon 打开 `zebrAI_fish.app`。首次使用摄像头时允许访问。
- Windows x64 打开 `zebrAI_fish` 文件夹中的 `zebrAI_fish.exe`，保留旁边的 `_internal` 目录。
- 桌面版默认输出目录为用户主目录下的 `zebrAI_fish/results`。可在主界面修改。

## 从源码启动

使用 Python 3.11、Tk 和 Git LFS。已在 macOS 的 Anaconda 环境 `yolov12` 测试。进入仓库根目录后运行以下命令。

```bash
conda activate yolov12
python -m zebrai
```

新环境在启动前执行 `python -m pip install -r requirements.txt` 和 `git lfs pull --include="zebrafish_AI_v1.3.pt"`。权重应为 5,492,435 字节。仅加载可信来源的模型。PyCharm 运行配置请选择模块名 `zebrai`，工作目录选仓库根目录。2.1 已移除根目录旧启动脚本。

1. 右上角可切换中文。选择视频文件或摄像头，检查鱼缸形状及毫米尺寸。组名默认 Control，源码模式默认写入当前工作目录下的 results。相同组名及编号已存在时自动寻找下一空号。
2. 采样间隔 1 表示每帧，2 表示第 0、2、4…帧。默认上限 5 分钟，取消时长限制可分析整段。保存原视频仅对摄像头生效。
3. 点击开始后，在首帧上依次点击鱼缸四角，拖动微调，回车确认。梯形按 L 或 R 选择斜边。开启 Top 统计时拖动分界线并回车。相机完成标定后预热 1 秒。
4. 预览中按 q、Esc 或点击停止可提前结束并保存已有记录。标定时取消不会启动实验。参数在每次启动时独立复制。结果写完后再关闭程序。

## 无界面运行

示例中的 `_DemoTest` 和 `results` 是本地目录，仓库不包含测试视频和运行产物。四角使用原始视频像素，分界线比例自上而下。下例使用 [验证记录](VALIDATION.md) 中估计的 NTT 标定，仅适用于相应样片。

```bash
python -m zebrai "_DemoTest/video/AP Interaction Test NTT 01.avi" \
  --corners 139 117 842 117 827 420 237 414 --side left \
  --division 0.46 --group NTT01 --seconds 0 --preview-video
```

省略 `--side` 使用矩形。其他选项见 `python -m zebrai --help`。自定义实验参数可在界面设置，或在 Python 中调用以下接口。

```python
from zebrai.config import defaults
from zebrai.geometry import Calibration
from zebrai.session import run

cfg = defaults()
cfg["paths"].update(video_path="_DemoTest/video/FreezeDemo.mp4",
                    video_output_name="FreezeDemo", output_base_path="results")
cfg["tank"]["rectangle"].update(real_width_mm=200, real_height_mm=200)
cal = Calibration([(418,132), (1312,125), (1302,1001), (449,1000)], division=0.51)
result = run(cfg, cal)
print(result.folder, result.summary)
```

## 输出与判读

| 文件 | 用途 |
| --- | --- |
| run.json | 运行状态、版本、配置、原图角点、变换矩阵、有效像素比例、分界线、帧率和模型 SHA-256。无限时长记为 null |
| tracks.csv | 每个采样帧的原始帧号、时间戳、候选数、目标置信度、中心坐标、框尺寸、区间路程、原始与平滑速度、Freeze 得分和行为标签。空白代表无有效测量 |
| summary.json | 汇总指标、事件起止时间、状态计数和有连续检测的有效秒数 observed_s |
| capture.csv | 摄像头每一采集帧的时间戳及处理状态。stride 为计划跳过，dropped 为推理积压 |
| *_behavior_data.npy、*_heatmap_data.npy | 兼容旧字典字段的数值输出。只对可信文件使用 NumPy 的 allow_pickle |
| heatmap_last_frame.png、track_last_frame.png | 末帧叠加的检测频次热图和分段轨迹 |
| speed_plot.png、timeline_chart.png | 有效速度序列、通过时长阈值的 Top 和 Freeze 事件 |
| 组名_编号.mp4、*_raw.mp4 | 可选的标注视频、摄像头原画面。奇数边长在编码时补一行或一列黑边 |

### 计时、标定与缺失值

- 离线从第 0 帧开始，使用 OpenCV 返回的视频时间戳。遇到缺失或不递增的时间戳，按原 FPS 推进一帧。相机按读帧完成时的单调时钟计时。MP4 使用固定帧率编码，变帧率或相机抖动时以 CSV 为准。
- 标定平面每毫米像素数为 scale_factor × resize_factor，默认 5 × 0.6 = 3。直接从原始画面做一次透视变换。实际尺寸、角点和鱼在水体中的深度都可能影响二维距离估计。
- 单鱼模式优先选择缸内目标。多个候选时综合置信度与上一帧的中心距离。missing 为无检测，outside 为没有合格的缸内目标。沿用旧代码 1000 mm/s 的上限数值，将超过该瞬时速度的区间标记为 jump 并断轨。这是工程质控规则，尚未做生物学验证。各类中断均重置窗口，保留原始记录，不跨缺失段计算路程或延续事件。
- 路程沿用字段 total_displacement_mm，累加有效相邻中心距离。速度序列为最近 5 个有效区间的滑动均值，确认 Freeze 的区间回填为 0。avg_speed_mm_s 为该序列的算术均值。原始速度另存 raw_speed_mm_s。热图累积有效位置次数。
- 每个区间按终点样本分类。Top 总时间含短访问，只有持续至少 1.5 秒才计入事件列表与次数。Freeze 速度、单步路程、框宽高变化的尺度为 10 mm/s、2 mm、5 mm。各项按 max(0, 1 − 观测值 / 尺度) 评分，权重 0.4、0.4、0.2。得分严格大于 0.8 且持续至少 1.5 秒才累计。末尾事件在达到阈值时即生效。得分与 YOLO 置信度分开存储。
- 旧版空间换算和计时会影响历史数值，2.0 还调整了缺失处理和冻结确认。比较不同版本前应以相同原视频和标定重算，避免直接合并。

## 工程与测试

[配置](zebrai/config.py)、[标定](zebrai/geometry.py)、[检测](zebrai/detection.py)、[视频与采集](zebrai/video.py)、[行为统计](zebrai/behavior.py)、[导出](zebrai/output.py) 由 [session.run](zebrai/session.py) 组合。桌面端使用 Tk 主线程管理窗口，分析在工作线程运行。摄像头采集单独写盘，最多排队 3 张待推理图像。逐帧数值记录随时长线性增长。

```bash
python -m unittest discover -v
python -m tests.gui_smoke
python -m scripts.demo_inventory --detect-images
python -m scripts.check_results results/NTT01_001 results/FreezeDemo_001
```

单元测试使用合成视频和模拟相机，无需模型。窗口测试需要图形桌面、v1.3 权重及 NTT 01 和 FreezeDemo。清单脚本只读检查本地素材，校验脚本从 CSV 独立重算指标并比对 JSON。数据、图片和结果目录默认不纳入 Git。
