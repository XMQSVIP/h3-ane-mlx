# h3-ane-mlx

Experimental local ANE + GPU scheduling for Phosphene H3 on Apple M4. Bring your own installed H3 runtime and weights.

这是一个独立的命令行加速器。它从本机 Phosphene 加载 H3，在单次生成进程里分配 ANE 和 GPU 工作。沿用原有 Q6 权重、Fast 采样日程和完整 VAE 解码。无需更改 Phosphene 文件，也不会更改面板的默认行为。

## 支持范围

| 项目 | 当前范围 |
| --- | --- |
| 硬件 | Apple M4，开发和验证使用 16 GiB 统一内存 |
| 运行环境 | 原生 arm64 macOS，Phosphene Free 5.2.14，内置 MLX 0.32.5 |
| 模型 | 已安装的 H3 Q6、Compact Q4 文本编码器、原版 Fast 三步 LoRA、完整 VAE |
| 视频 | 单窗口文生或首帧图生，Standard 768 × 448，24 fps，3 秒或 5 秒 |
| 构建 | Python 3.12、Xcode Command Line Tools、约 3.4 GiB 本地资源及额外编译临时空间 |

加速开关只针对已验证的基础款 M4。其他芯片、其他版本和高分辨率没有做兼容性验证。安装包不包含 Phosphene、模型或预编译图。先在 Phosphene 中确认本地 H3 可以正常使用。

## 从源码运行

在项目根目录执行一次。构建时会读取本地模型，首次安装 Python 依赖需要联网。请在 Phosphene 队列空闲时运行。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-build.txt
.venv/bin/python -m h3ane build
.venv/bin/python -m h3ane doctor
```

构建产物默认保存在 `~/Library/Application Support/h3-ane-mlx/assets`。设置 `H3ANE_HOME` 可以指定其上级目录，构建和运行时须一致。仅使用自己构建的本地资源，目录里包含会被加载的动态库。若本机权重或引擎有变化，先把旧的 `assets` 目录移走再构建。不要使用 Python 的 `-O` 选项。

### 生成并查看回执

```sh
.venv/bin/python -m h3ane render --smoke \
  --prompt "A paper boat drifts across a pond in morning light." \
  --seed 42 --output outputs/boat.mp4
.venv/bin/python -m h3ane report outputs/boat.metrics.json
```

`--smoke` 只跑 22 帧，便于快速测试。正常生成默认 3 秒，传入首帧图片即可做图生视频。

```sh
.venv/bin/python -m h3ane render --seconds 5 --image ./frame.png \
  --prompt "The leaves stir gently in the wind. A fixed camera." \
  --seed 42 --output outputs/leaves.mp4
```

- `doctor` 检查主程序、MLX、芯片和本地资源清单。未就绪时返回非零退出码。
- `render` 在引擎自带的 Python 中运行。开始前检查面板队列，运行期间也请避免另开渲染。会生成 MP4、WAV 和指标文件，请使用新的输出名。
- `report` 中的 `denoising` 和 `decoding` 分别表示完成的任务是否用到了去噪和解码加速。检查 `h3ane` 字段可查看行数、调用次数或回退原因。
- 做对照时给同一条生成命令加上 `--native`，保持种子、提示词、输入图和时长一致，另选输出名。逐帧对照并以正常速度检查动作和分块接缝。浮点计算路径有所变化，不保证和原生输出逐像素一致。

## 可选的 Metal Q6 实验

在 `--smoke` 命令中增加 `--metal-q6` 并另选输出名，即可试用新的分块和等待顺序。仅当序列为 2,541 行、ANE 分到 1,344 行时启用。检查回执中的 `metal_q6` 和 `metal_q6_calls`，以确认实际运行路径。默认加速方案和 3 秒、5 秒命令保持原有设置。详见[实测结果与复测方法](docs/metal-q6.md)。

第二轮可用 `--packed-q6` 试验一次解出 16 个权重的 Metal 内核和 LoRA 输出融合。它与 `--metal-q6` 二选一，同样只在已验证的 22 帧形状下启用。[分层数据和短片结果](docs/packed-q6.md)

## 五秒长序列注意力实验

在 `render --seconds 5` 命令中加入 `--flash-attention`，可在 13,641 行、56 个头的形状下使用 H3 专用 Metal 注意力内核。保持默认 Q6 和 ANE 分工，回执中的 `flash_calls` 记录调用次数。详见[长序列测试及复测方法](docs/long-attention.md)。

[三组分层复测](docs/long-balance.md)发现，开启专用注意力并提高 ANE 分工到 55.83% 后，完整层平均比默认方案多用 1.21% 的时间。五秒样本继续使用 52.90% 的分工。

## 五秒 VAE 模型复用实验

在独立项目的 `render --seconds 5` 中加 `--reuse-vae`，让 4 段和 3 段两批解码共用 36 个 Core ML 前馈模型。仅在这次视频解码期间保留，完成或异常退出时释放。内存不足时按层流式处理。查看回执中的 `reuse_vae`、`vae_model_loads` 与 `vae_model_hits`。另有[使用既有去噪结果的批量复测方法及计时](docs/vae-cache.md)。

## 工作原理

1. 根据实际序列行数为 QKV 和 FC1 选择已编译的矩阵尺寸。CPU 预先解包 Q6，ANE 计算部分行，GPU 并行处理其余行。Metal 内核合并投影结果、LoRA 和激活。注意力仍计算完整序列。
2. 在去噪结束后释放工作缓冲区。VAE 保留原有时空分块与重叠融合，按最多 4 个时间段成组处理。在每段的 8 个空间块中，7 个块的前馈层交给 ANE，其余工作由 GPU 处理。
3. 宿主版本不匹配时停止。资源变化、形状不匹配或内存不足时，相关阶段可走原生计算。加速解码失败时复用去噪结果。去噪加速异常且尚未写出音视频时，用新进程按原参数原生重试一次。用户中断和宿主内存准入失败不会触发重试。

[验证与测量方法](docs/validation.md) · [第三方依赖和致谢](THIRD_PARTY_NOTICES.md)

## 开发

```sh
python3 -m unittest discover -s tests -v
```

单元测试不需要模型。可选执行 `.venv/bin/python -m pip install .` 安装同名 Python 包和 `h3ane` 命令。Core ML 构建依赖由 `requirements-build.txt` 单独提供。

提交代码前请检查暂存文件，特别是运行日志、包含本地路径和提示词的回执、权重、生成素材及编译产物。
