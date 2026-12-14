# Model card · zebrafish_AI_v1.3

[中文说明](#中文说明) · [Validation](https://github.com/Tsutayaaa/zebrAI_fish/blob/main/VALIDATION.md) · [Detection code](https://github.com/Tsutayaaa/zebrAI_fish/blob/main/zebrai/detection.py)

**Intended use** — Locate a zebrafish in an image of a calibrated tank. zebrAI_fish tracks one fish per recording. A researcher should review the annotated video and tracking gaps before interpreting results.

## Identity and provenance

| Field | Value |
| --- | --- |
| File | `zebrafish_AI_v1.3.pt` · 5,492,435 bytes · Git LFS |
| SHA-256 | `9e8fc40be97addb969910264e4ef4859c745033396afd499d696822955b4eeaa` |
| Task and class | Object detection · class 0, `zebra_fish` |
| Checkpoint metadata | 2025-02-23 · Ultralytics 8.3.63 · [AGPL-3.0](https://www.ultralytics.com/license) |
| Project inference environment | Ultralytics 8.3.232 with PyTorch 2.9.1 |
| Recorded training arguments | `model=zebrafish_AI_v1.pt`, `pretrained=True`, `imgsz=640`, `epochs=200`, `data=data.yaml` |

The project retains its existing v1.3 checkpoint. The recorded arguments describe a configuration. They do not establish how many epochs completed, which checkpoint was selected or the lineage of the earlier weights.

## Training data and reproducibility

The repository does not include the referenced training manifest, training scripts or split lists. Dataset size, acquisition conditions, annotation protocol, permissions and overlap with regression clips are unverified. No link between this checkpoint and the separately published Narrow Cylinder Dataset has been established. The local validation videos should not be treated as a documented training set or an independent benchmark.

For inference, fetch the model with `git lfs pull --include="zebrafish_AI_v1.3.pt"`. Verify its digest before loading it. Only load trusted checkpoints. Each run with the built-in detector records the model SHA-256 and calibration in `run.json`.

## How predictions become measurements

The app rectifies each sampled frame using the four tank corners. YOLO returns bounding boxes and confidence scores. The tracker selects a center inside the tank using confidence and proximity to the previous center. The behavior module computes movement, Top and Freeze from consecutive valid observations. The network itself does not classify behavior.

## Evidence and limits

- Four local video regressions produced 4,489/4,501, 2,029/2,030, 2,990/2,990 and 2,997/2,999 valid positions. The first two videos overlap substantially. These counts measure coverage only.
- An unrelated cycling image produced a false positive with confidence around 0.772. A high score alone cannot verify the target. Review reflections, occlusion, unusual backgrounds and frames with multiple candidates.
- No independently labeled precision, recall, mAP or behavior accuracy is reported. The model does not maintain multiple identities or estimate motion in three dimensions. Long physical-camera sessions remain unverified.
- For a new setup, compare a sample of detections and event boundaries with manual annotations. Include empty-tank frames. Verify the tank dimensions, division line, sampling rate and timebase.

## 中文说明

`zebrafish_AI_v1.3.pt` 是项目沿用的单类别斑马鱼检测权重。文件内记录的日期为 2025-02-23，训练环境标记为 Ultralytics 8.3.63，许可标记为 AGPL-3.0。当前软件使用 Ultralytics 8.3.232 推理。文件大小和 SHA-256 见上表。

权重中保存的参数指向 `zebrafish_AI_v1.pt` 和 `data.yaml`，设置为使用预训练权重、图像尺寸 640、训练 200 轮。仅凭配置无法确认实际完成轮数、最优模型选择或更早的权重来源。仓库未附训练清单、脚本和数据划分，样本数量、采集条件、标注规范、使用授权及与验证样片的重叠情况均待核实。尚无证据表明单独发布的 Narrow Cylinder Dataset 用于训练这份权重。

程序先校正画面，再根据检测框置信度和相邻位置选择缸内单个目标。上层停留和冻结由行为模块根据连续有效定位计算。模型不直接判断行为，也不支持多鱼身份区分或三维运动估计。

四段录像的有效定位数见上文，其中两段高度重叠。检测覆盖率不能用于推算准确率、召回率、mAP 或行为分类准确率。一张骑车图片曾产生置信度约 0.772 的误检。更换实验环境时，请用空缸画面和人工标注样本检查误检、漏检与事件边界，核实标定和计时，并对照[中文验证记录](https://github.com/Tsutayaaa/zebrAI_fish/blob/main/docs/VALIDATION.zh-CN.md)。
