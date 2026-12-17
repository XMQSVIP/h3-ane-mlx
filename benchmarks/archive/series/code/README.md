# 三镜实验存档

本目录只记录本机一次性对照的输入与脚本。没有安装启动钩子或后台进程。依赖本机 Phosphene Free 5.2.14、已校验的 H3 资源及 ~/h3-ane-mlx 的 ee9d8ab 版本。仅适用于此处三个 22 帧的文生视频样本。

- [execute.py](execute.py) 获取项目锁并对子进程计时。本轮依次使用参数 0、1、series 2，最后两个参数同一次传入。它使用 Phosphene 引擎 Python，PYTHONPATH 指向本机 h3-ane-mlx 项目。输出写在脚本所在目录并拒绝覆盖。
- [runner.py](runner.py) 生成两组相同的单镜参数，读取回执并检查加速状态。[series.py](series.py) 在同一进程中串行生成，[pool.py](pool.py) 分层读取文本编码器，[saved.py](saved.py) 沿用五秒调度实验的部分权重常驻及内存核算逻辑。
- [review.py](review.py) 检查两组中间结果、PNG、WAV、MP4 和实际媒体参数。[events.py](events.py) 统计对应时段内的系统级 ANE 事件，系统事件可能包含其他进程的活动。[table.py](table.py) 整理 CSV。[preview.py](preview.py) 接收一个 MP4 输出路径，并比对拼接后的所有视频帧。
- 实测报告和校验摘要留在上级目录。未发布逐帧图像、原始日志或中间数组。脚本归档不影响正式生成。
