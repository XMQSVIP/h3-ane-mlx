# 用 Mac 加速海螺 H3 视频生成 · h3-ane-mlx

已经在 **Phosphene 免费版**里用海螺 H3 生成视频，想让 Mac 跑得更快？这个命令行工具让 Apple M4 的神经网络引擎（ANE）和 GPU 一起生成视频。输入一段文字，或者一张首帧图片加文字，就能在本机生成带声音的 MP4。

**需要在终端里运行。** 工具直接读取你已安装的 H3 模型，保留原有分辨率、三步 Fast 采样和完整视频解码。安装后，Phosphene 面板里的生成按钮仍按原来的方式工作。

[安装和试跑](#quickstart) · [图生视频](#image) · [检查加速](#verify) · [实测数据](#speed) · [开发与实验](#research)

## 我的 Mac 能用吗？

| 条件 | 当前支持范围 |
|---|---|
| 芯片 | 基础款 Apple M4，实测机器为 16 GiB 统一内存。加速路径只对设备名为 Apple M4 的机器开放 |
| 软件 | 原生 arm64 macOS，Phosphene Free 5.2.14，内置 MLX 0.32.5 |
| 模型 | 在 Phosphene 中已能运行海螺 H3 Standard Fast，包含 Q6 视频模型、Q4 文本编码器、三步 LoRA 和完整 VAE |
| 输出 | 横屏 768 × 448，24 fps，单次生成 3 秒或 5 秒。另有 22 帧短测试 |
| 首次构建 | Python 3.12、Xcode Command Line Tools、约 3.4 GiB 本地资源空间，另需编译临时空间 |

仓库不含 Phosphene、模型权重或预编译文件。请先在 Phosphene 里跑通 H3。M4 Pro、M4 Max、其他芯片及 High 画质均不在当前支持范围。

<a id="speed"></a>
## 能快多少？

在同一台 M4 上，用同一条 **22 帧文生视频**做历史对照，原版用时约 2 分 33 秒，接入加速后约 1 分 56 秒，省了约 38 秒。

| 运行方式 | 生成耗时 | 相对原版速度 |
|---|---:|---:|
| 原版 GPU | 153.44 秒 | 1.00× |
| 加速方案集成测试 | 115.86 秒 | 1.32× |
| 实验中最快的一次 | 103.75 秒 | 1.48× |

这些记录来自拆分独立工具前的测试。系统是否需要重新编译 ANE 模型，会影响耗时。独立工具的[首次回归](docs/validation.md)用时 126.55 秒，成片与拆分前的加速版本逐字节一致。**没有足够数据保证 3 秒或 5 秒视频也能达到同样倍数。** [查看原始对照及解码排查](benchmarks/archive/)

<a id="quickstart"></a>
## 第一次使用

### 1. 下载项目，构建加速资源

等 Phosphene 队列空闲后，打开终端，依次执行下面的命令。安装依赖需要联网，构建会读取本机权重。首次构建耗时另计。

```sh
git clone https://github.com/XMQSVIP/h3-ane-mlx.git
cd h3-ane-mlx
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-build.txt
.venv/bin/python -m h3ane build
.venv/bin/python -m h3ane doctor
```

看到 `compatible` 和 `assets_ready` 都为 `true`，就可以继续。以后在项目目录里直接运行生成命令即可。

### 2. 用 22 帧试跑

```sh
.venv/bin/python -m h3ane render --smoke \
  --prompt "A paper boat drifts across a pond in morning light." \
  --seed 42 --output outputs/boat.mp4
```

完成后在 `outputs` 目录里查看视频 `boat.mp4`、音频 `boat.wav` 和运行记录 `boat.metrics.json`。再次运行时换一个输出文件名，以免覆盖已有文件。生成期间请保持面板队列空闲。

<a id="image"></a>
### 3. 用自己的图片生成 5 秒视频

把首帧图片放在项目目录下，命名为 `frame.png`。提示词描述画面里要发生的动作和镜头变化。

```sh
.venv/bin/python -m h3ane render --seconds 5 --image ./frame.png \
  --prompt "The leaves stir gently in the wind. A fixed camera." \
  --seed 42 --output outputs/leaves.mp4
```

只用文字生成时，去掉 `--image ./frame.png`。时长可选 `--seconds 3` 或 `--seconds 5`，默认 3 秒。`--smoke` 是独立的短测试选项。

<a id="verify"></a>
## 怎么确认加速生效？

```sh
.venv/bin/python -m h3ane report outputs/boat.metrics.json
```

| 字段 | 含义 |
|---|---|
| `status: done` | 已成功生成 |
| `denoising: true` | ANE 和 GPU 共同完成了去噪阶段的矩阵投影 |
| `decoding: true` | 把模型结果还原成画面时也使用了协同加速 |
| `seconds` | 引擎记录的生成秒数。发生重试时另计首次尝试的时间 |

如果某项为 `false`，查看 `h3ane` 中的原因。输入尺寸、可用内存或资源状态可能让某个阶段回退到原生计算。回执里的 `ane_percent` 表示分给 ANE 的投影行数比例，不能用来计算整片提速。

**在自己的机器上做对照**，用相同的提示词、种子、输入图和时长再跑一次，加上 `--native` 并更换输出名。以下命令对应第 2 步。

```sh
.venv/bin/python -m h3ane render --smoke --native \
  --prompt "A paper boat drifts across a pond in morning light." \
  --seed 42 --output outputs/boat-native.mp4
.venv/bin/python -m h3ane report outputs/boat-native.metrics.json
```

用原生耗时除以加速耗时得到速度倍数。浮点运算顺序会变化，原生与加速结果可能存在画面差异。建议正常速度回看动作和纹理，再逐帧检查细节。[详细验证方法](docs/validation.md)

## 常见问题

- **环境检查失败怎么办？** 先核对芯片、Phosphene 版本和模型是否齐全。若更新了权重或引擎，在版本仍兼容的前提下，先移走旧的 `assets` 目录，再执行构建和检查。不要使用 Python 的 `-O` 选项。
- **资源放在哪里？** 默认在 `~/Library/Application Support/h3-ane-mlx/assets`。可用 `H3ANE_HOME` 指定上级目录，构建和运行时保持一致。目录中有动态库，请只使用自己构建的资源。
- **加速失败会怎样？** 如果加速解码失败，工具可以保留去噪结果并重新解码。若去噪加速异常且音视频尚未写出，工具会按原参数用新进程原生重试一次。主动取消或宿主内存检查失败时不会自动重试。

<a id="research"></a>
## 开发与实验

默认流程在去噪阶段让 CPU 提前准备 Q6 权重，由 ANE 和 GPU 分行处理 QKV、FC1 投影，用 Metal 合并部分计算，注意力仍覆盖完整序列。视频解码阶段保留 VAE 的分块和重叠融合，每段 8 个空间块中有 7 个块的前馈计算交给 ANE。

下列实验均需显式选择，正常生成无需添加这些参数。

| 实验 | 使用方式 | 报告 |
|---|---|---|
| Metal 权重解包与融合 | 22 帧测试中选用 `--metal-q6` 或 `--packed-q6` | [第一轮](docs/metal-q6.md) · [第二轮](docs/packed-q6.md) |
| 长序列注意力 | 5 秒模式下使用 `--flash-attention`，仅匹配指定形状时启用 | [Metal 内核](docs/long-attention.md) · [ANE 分工](docs/long-balance.md) |
| 单条视频内复用解码模型 | 5 秒模式下使用 `--reuse-vae` | [缓存原理与复测](docs/vae-cache.md) |

[五轮实验归档](benchmarks/archive/)还收录了动态权重、按头分配和多镜头连续生成等实验。最后一轮在已有加速基础上额外提高了 1.24%，未达到 5% 目标，跨镜常驻未启用。

在项目根目录运行 `python3 -m unittest discover -s tests -v` 检查代码。可选用 `.venv/bin/python -m pip install .` 安装 `h3ane` 命令。构建依赖仍需单独安装。[第三方依赖与致谢](THIRD_PARTY_NOTICES.md)
