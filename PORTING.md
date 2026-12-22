# 昇腾适配说明

## 参考环境

[env](env) 记录实际 Python 及关键包版本，用于对照。四个环境相互独立，清单仅列关键依赖。原始 CUDA 包版本仅供复现 GPU 参考实现。移植时需选用与目标硬件和编译工具链匹配的框架版本。

| 环境 | 当前参考版本 | 需准备的资源 |
|---|---|---|
| [ACT](env/act.json) | Python 3.10，Torch 2.6.0，torchvision 0.21.0，LeRobot 0.4.4 | ResNet18 ImageNet 权重缓存、PyAV 和 NumPy |
| [DP](env/diffusion_policy.json) | Python 3.9，Torch 2.0.1，torchvision 0.15.2，diffusers 0.11.1 | einops、zarr 2.x、SciPy、NumPy、PyAV、huggingface-hub，图像编码器随机初始化 |
| [π0.5](env/openpi.json) | Python 3.11，JAX 0.5.3，Flax 0.10.2 | [openpi 依赖](models/openpi/pyproject.toml)、[openpi-client](models/openpi/packages/openpi-client/pyproject.toml)、PyAV、pi05_base 和 tokenizer |
| [OpenWAM](env/OpenWAM.json) | Python 3.10，Torch 2.7.1，DeepSpeed 0.18.9 | [openwam 依赖](models/OpenWAM/pyproject.toml)、Alpha 预训练目录、对应的 config.yaml、权重及 tokenizer |

π0.5 默认缓存根目录为 `~/.cache/openpi`，可通过 `OPENPI_DATA_HOME` 指定。其下需有 `openpi-assets/checkpoints/pi05_base/params/_METADATA` 及完整参数分片，以及 `big_vision/paligemma_tokenizer.model`。OpenWAM 用 `OPENWAM_BASE` 指向完整的 Alpha 预训练目录，默认位于 `models/OpenWAM/assets/openwam_ckpt/openwam_alpha/OpenWAM-Alpha-Pretrain-Foundation-Model`。检查模型配置中的资源引用，使其指向目标机器可访问的文件。各环境均需 PyAV 以读取视频。

### ACT 环境与接口

在独立的 Python 3.10 环境中安装设备对应的 PyTorch 2.6 和 torchvision 0.21。参考环境可使用以下命令进行 CPU 自检。

```bash
python -m pip install "torch==2.6.0" "torchvision==0.21.0" "lerobot==0.4.4" "av==15.1.0"
python verify_act.py
```

[ACT 适配代码](src/ace_training/act_starvla.py) 采用 StarVLA VM4A 的输入接口和单次归一化设计，直接调用 LeRobot 的 `ACTPolicy`。运行时无需安装 StarVLA。正式训练前应让 torchvision 能读取 `resnet18-f37072fd.pth`。推理时按训练配置构造 `make_policy(device, pretrained=False)`，加载 `policy_latest.ckpt`，用同次训练的 `dataset_stats.pkl` 传给 `predict(policy, raw, stats)`。仅从可信来源加载文件。输入 `raw["image"]` 是 [B,1,3,240,320,3] 的 uint8 RGB，依次为头部、左腕、右腕，`raw["state"]` 是 [B,16] 的 float32。输出为 [B,30,16] 的绝对动作。

## 计算路径

1. [启动器](plan.py) 通过当前 Python 解释器启动。ACT、DP 和 OpenWAM 使用 torchrun，π0.5 使用单个 JAX 控制进程。先核查可见设备变量、进程数、rank 映射和通信初始化，再核查 [每次更新的样本数](src/ace_training/l0_settings.py)。
2. [ACT 和 DP](src/ace_training/l0_small.py) 的 `main`、`parallel`、`loss_for` 和 `run` 集中使用 CUDA、NCCL、BF16 autocast、TF32、锁页内存、异步复制、显存统计与同步。迁移时逐项对照设备 API、通信后端、精度和计时。DP 启用 DDP 未使用参数检测。ACT 要求所有可训练参数参与反向传播。ACT 确认各 rank 的 FrozenBatchNorm 初始缓冲区一致，检查 attention、掩码 L1 和 FP32 KL。DP 的 U-Net 经 `forward` 进入 `compute_loss`，核查噪声调度、GroupNorm、EMA 和恢复后的优化器参数引用。
3. [π0.5](src/ace_training/l0_pi.py) 使用 JAX 的设备网格、分片与 JIT。重点检查后端支持、`jax.default_backend()`、`make_mesh`、`NamedSharding`、`device_put`、编译缓存和 Orbax。MB4 时每微批全机 32 个样本，累积 8 次。MB8 时每微批全机 64 个样本，累积 4 次。状态和动作从 16 维补零到 32 维。累积和断点逻辑见 [train.py](models/openpi/scripts/train.py) 与 [optimizer.py](models/openpi/src/openpi/training/optimizer.py)。这条路径需要独立验证 JAX 后端可用性。
4. [OpenWAM](src/ace_training/l0_wam.py) 使用 Accelerate、ZeRO-2、梯度检查点和 BF16。核查 Wan 视频骨干、联合注意力、设备专用算子和 DeepSpeed 扩展。每段从第 0 到 32 帧间隔 4 帧抽出 9 帧，拼成高 384、宽 320 的三视角视频。四元数转换为旋转矩阵前两列，双臂 20 维映射到 80 维的 0–9、34–43 位置。检查视频、动作损失和有效掩码。MB4 时 8 个微步、MB8 时 4 个微步对应 1 个优化步，断点目录用微步计数。
5. 建议按单步前向与损失、反向梯度、八卡同步、短训、断点恢复的顺序验收。固定同一批输入及随机噪声，分别报告精度差异、吞吐、显存和 I/O 等待。ACT 和 DP 的 `--check-ddp` 使用不同 rank 的合成输入对比同步后的梯度。

[DP-Transformer](src/ace_training/dp_transformer.py) 复用三路图像编码、归一化、DDIM 加噪和 EMA，单独使用 8 层、4 头、宽度 256 的条件 Transformer。两种 DP 架构的参数与优化器分组不同，需使用独立输出目录。训练必须保留两帧观测、三路图像、32 步动作和逐样本噪声。参数累积时只在最后一个微批同步 DDP 梯度，每次更新只执行一次 AdamW 和 EMA。ACT 也支持这种累积方式。

预取路径在 CPU 端并行读取视频并检查时间戳，仅转换采样窗口使用的 RGB 帧，直接填入锁页缓冲区。设备侧使用单独的拷贝流、事件等待和张量生命周期登记。适配其他运行时可先用 `--input-pipeline baseline` 验证同步语义，再单独替换并核验预取。`--workers` 计数每个进程的相机读取解码线程，与 `--prefetch-groups` 控制的未来示范组数无关。另有 4 个协调线程及一个批处理线程。详见[短测与一致性检查](BENCHMARKS.md)。

## 数据接口

`ACE_L0_ROOT` 默认为仓库目录。外部数据目录下放置 `experiment.json`、`index/`、`splits/`。可用 [demo.py](demo.py) 生成一份格式示例。合成样本不代表机器人运动或任务语义。

- `index/<task>.json` 是示范记录数组，每条包含 `source`（robot 或 human）、唯一 `path`、动作内容的 `sha256`、`action_type`、`fps`、`frames`、`longest`、`arrays` 及 `videos`。视频键为 head、left_wrist、right_wrist。
- `arrays` 相对 index 目录定位 NPZ 文件。state 和 action 都是 float32、形状 [T,16]。先左臂后右臂，每臂依次为 xyz 米、四元数 xyzw、夹爪宽度米。segments 是整数 [N,2] 的连续有效帧区间，左闭右开。机器人使用实测状态，人类使用同一有效段上一帧的动作作为状态，去掉段首无对应状态的帧。
- 输入视频需三路 30 Hz 同步。默认 `ACE_VIDEO_ROOT=data`，此时 videos 中的 `data/head.mp4` 相对数据根目录解析。远端读取可把该变量设为已配置的 rclone 前缀，例如 `myremote:bucket/training`，记录中使用相同前缀的完整对象路径。可通过 `RCLONE` 设置可执行文件路径。凭据由运行环境提供。
- [make_splits.py](make_splits.py) 从四份任务索引生成固定名单和统计。每任务至少准备 150 条机器人和 112 条人类示范，最长连续有效段至少 15 帧。已有名单时可直接复用。使用 `python check_plan.py` 和 `python verify_streams.py` 检查。
- [采样器](src/ace_training/l0_stream.py) 每步从 64 条示范各取 4 个窗口。每 5 步轮换 8 条示范。短于完整预测窗口的有效段采用末帧延续，ACT 和 OpenWAM 另有补齐掩码。归一化统计仅根据本组数据生成。

## 已完成的检查

ACT 的 CPU 测试覆盖 7 层解码器反向传播、学习率预热与衰减、梯度裁剪和恢复后下一步对照。DP 检查了微批数据，π0.5 的模型输入形状为 [32,50,32]，OpenWAM 单样本动作为 [32,80]。这些检查覆盖输入处理。公开副本尚未进行昇腾训练或完整的四模型端到端复训。
