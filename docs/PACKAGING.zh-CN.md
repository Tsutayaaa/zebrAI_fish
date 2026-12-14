# 桌面版打包

[English](../PACKAGING.md) · [中文使用说明](README.zh-CN.md)

[PyInstaller](https://pyinstaller.org/en/stable/) 在对应操作系统上生成原生程序。Mac 可以通过 [GitHub Actions Windows 运行器](https://docs.github.com/en/actions/reference/runners/github-hosted-runners) 触发 Windows 打包。两端使用同一个 [构建脚本](../scripts/build.py) 和 [打包配置](../packaging/zebrAI_fish.spec)。

## 成品使用

| 系统 | 分发文件 | 打开方式 |
| --- | --- | --- |
| Apple Silicon Mac | `zebrAI_fish-2.1.0-macOS-arm64.zip` | 用系统归档实用工具解压。可将整个 `zebrAI_fish.app` 拖入“应用程序” |
| Windows x64 | `zebrAI_fish-2.1.0-Windows-x64.zip` | 右键全部解压，在解压目录双击 `zebrAI_fish.exe`。移动时复制整个目录 |

Windows 包使用 CPU PyTorch，不需要 CUDA。请保留解压目录中的 `_internal` 文件夹。两端均已包含模型、Tk、推理与绘图依赖。桌面版将结果默认写入 `~/zebrAI_fish/results`（Windows 为 `%USERPROFILE%\zebrAI_fish\results`）。旧版本的实验文件不会被打包。

当前 Mac 产物使用本地临时签名，未做 Developer ID 签名或 Apple 公证。Windows 包未做 Authenticode 签名。外部分发时可能出现系统信任提示。首次使用相机时请检查系统隐私权限。

## 通过 GitHub Actions 构建

1. [工作流](../.github/workflows/desktop.yml) 监听打包分支 `codex/desktop-packaging-2.1` 上的代码、打包配置、测试及模型变更。推送命中这些路径时，默认在 Windows x64 运行。仅修改文档不会触发构建。
2. 打开 [Actions](https://github.com/Tsutayaaa/zebrAI_fish/actions)，选择对应提交的 **Desktop packages**。下载成功运行的 Artifacts。先解压 Actions 外层归档，再解压内层平台 ZIP。工作流保留产物 14 天，长期使用请另存。
3. 工作流合入默认分支后，可在 **Run workflow** 中选择 Windows 或 macOS 运行器。目前分支只负责构建，不自动合并或创建 Release。

CI 只需要读取仓库。checkout 使用 Git LFS 获取已跟踪的模型。自测自行生成短片，仓库不需要实验视频、照片或用户目录。上传范围限定为 `release` 下的 ZIP 和 SHA-256 文件。

## 本机重新构建

使用含 Tk 的 Python 3.11 和 Git LFS。先在仓库根目录执行 `git lfs pull --include="zebrafish_AI_v1.3.pt"`。若权重是指针或哈希不同，构建会停止。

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

构建脚本先跑单元测试，再生成 `dist` 中的程序并在独立临时工作目录运行成品自测。通过后生成 `release/*.zip` 和相邻的 `.sha256`。重复构建会更新同版本同平台的文件。应用采用目录打包，避免每次启动都解压整个 PyTorch 环境。

本次调整后的构建会将协议、第三方声明、引用文件和模型卡放入 Mac 应用的 `Contents/Resources/notices` 或 Windows 的 `_internal/notices`。原 v2.1.0 安装包早于此项调整。

## 验证

- Mac 在 `release` 目录执行 `shasum -a 256 -c *macOS*.sha256`。Windows 执行 `Get-FileHash .\*Windows*.zip -Algorithm SHA256`，与随包的 `.sha256` 对照。
- 本地诊断可运行 `dist/zebrAI_fish.app/Contents/MacOS/zebrAI_fish --self-test report.json`。Windows 在完整解压后的程序目录中执行 `Start-Process .\zebrAI_fish.exe -ArgumentList '--self-test','report.json' -Wait`。
- 报告中的 `ok` 为 true 代表真实的 Tk 窗口组件、模型推理、AVI 读取、MP4 编解码、图表与数据输出均可运行。此检查不接入摄像头，也不证明模型准确率。
