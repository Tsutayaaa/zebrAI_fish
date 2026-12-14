# Third-party notices

[中文说明](#中文说明) · [Project license](https://github.com/Tsutayaaa/zebrAI_fish/blob/main/LICENSE) · [Source and build files](https://github.com/Tsutayaaa/zebrAI_fish)

zebrAI_fish uses the following components. Each retains its own copyright and license. The project license covers the original software in this repository. It does not grant rights to the underlying experimental recordings or to separately distributed datasets.

## Runtime and model

The versions below follow the [runtime requirements](https://github.com/Tsutayaaa/zebrAI_fish/blob/main/requirements.txt). Platform builds may use different patches of Python and Tcl/Tk or a CPU-specific PyTorch wheel.

| Component | Role | License and notices |
| --- | --- | --- |
| [Python 3.11](https://docs.python.org/3.11/license.html) | Interpreter and standard library | PSF License and the historical and incorporated software notices in the Python distribution |
| [Tcl/Tk 8.6](https://www.tcl-lang.org/software/tcltk/license.html) | Desktop interface via Tkinter | Tcl/Tk license terms, including component-specific notices |
| [Ultralytics 8.3.232](https://github.com/ultralytics/ultralytics/blob/v8.3.232/LICENSE) | YOLO inference | GNU AGPL v3 |
| [zebrafish_AI_v1.3.pt](https://github.com/Tsutayaaa/zebrAI_fish/blob/main/MODEL_CARD.md) | Single-class detection weights | Checkpoint metadata declares AGPL-3.0 and identifies Ultralytics 8.3.63 |
| [PyTorch 2.9.1](https://github.com/pytorch/pytorch/blob/v2.9.1/LICENSE) and [TorchVision 0.24.1](https://github.com/pytorch/vision/blob/v0.24.1/LICENSE) | Tensor operations and vision utilities | BSD 3-Clause and applicable bundled component notices |
| [NumPy 2.2.6](https://github.com/numpy/numpy/blob/v2.2.6/LICENSE.txt) | Numerical analysis and arrays | BSD 3-Clause and bundled library notices |
| [opencv-python 4.12.0.88](https://pypi.org/project/opencv-python/4.12.0.88/) | Capture, transforms and video export | MIT for the packaging scripts, Apache 2.0 for OpenCV. See the wheel's `LICENSE-3RD-PARTY.txt` for additional components, including multimedia libraries. |
| [Matplotlib 3.10.7](https://matplotlib.org/3.10.7/project/license.html) | Plots | Matplotlib license agreement and separate font notices |
| [Pillow 12.0.0](https://github.com/python-pillow/Pillow/blob/12.0.0/LICENSE) | Image display | MIT-CMU and incorporated library notices |

## Build tools

- [PyInstaller 6.19.0](https://pyinstaller.org/en/stable/license.html) packages the desktop application under GPL-2.0-or-later with its distribution exception. The exception does not replace the licenses of the packaged libraries.
- [PyInstaller community hooks 2026.11](https://github.com/pyinstaller/pyinstaller-hooks-contrib/blob/master/LICENSE) use GPL-2.0-or-later for standard hooks and Apache-2.0 for runtime hooks.

## Distribution

Keep the original copyright notices, licenses and disclaimers with redistributed copies. The table identifies direct dependencies. Transitive packages, codecs, fonts and system libraries vary by build. Review the actual distribution and its source obligations before redistributing it.

Builds from this revision place project documents under `notices` and library metadata under the respective `*.dist-info` directories in `Contents/Resources` on macOS and `_internal` on Windows. The original v2.1.0 downloads predate the project notices folder. See the [tagged source](https://github.com/Tsutayaaa/zebrAI_fish/tree/v2.1.0) and [build instructions](https://github.com/Tsutayaaa/zebrAI_fish/blob/main/PACKAGING.md). Obtain the weights with Git LFS when checking out the source.

## 中文说明

本项目的原创软件采用 GNU AGPL 第 3 版。以上依赖和模型各自保留原版权、协议及免责声明。软件许可不覆盖实验录像或单独发布的数据集。

上表列出了直接依赖。再分发时请保留随包提供的许可文件，并按实际平台检查间接依赖、编解码器、字体及相应源码的提供要求。新版打包配置将项目声明放入 Mac 应用的 `Contents/Resources/notices` 或 Windows 的 `_internal/notices`。已发布的 v2.1.0 安装包早于此项调整。
