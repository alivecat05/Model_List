# ACE L0 单任务训练 · ACT / Diffusion Policy / π0.5 / OpenWAM-Alpha

本仓库用于华为昇腾适配，收录四条实际训练路径的源码快照、实验配置、数据接口和离线验证工具。当前参考实现运行在 NVIDIA GPU 上，尚未在昇腾设备上验证。训练入口和适配代码随仓库提供，ACT 使用独立安装的 LeRobot 0.4.4。无需初始化 Git 子模块。数据、预训练权重和私有基础设施配置需另行准备。

| 模型 | 模型源码 | 训练入口 | 参考框架 | 每卡微批 × 卡数 × 累积 | 预测长度 |
|---|---|---|---|---|---|
| ACT | [StarVLA 风格的 LeRobot ACT](src/ace_training/act_starvla.py) | [l0_small.py](src/ace_training/l0_small.py) | PyTorch DDP | 32 × 8 × 1 | 30 |
| Diffusion Policy（DP-Transformer） | [dp_transformer.py](src/ace_training/dp_transformer.py) · [diffusion_policy](models/diffusion_policy) | [l0_small.py](src/ace_training/l0_small.py) | PyTorch DDP | 16 × 8 × 2 | 32 |
| π0.5 | [openpi](models/openpi) | [l0_pi.py](src/ace_training/l0_pi.py) | JAX / Flax / Optax，单进程八卡 FSDP | 4 × 8 × 8 | 50 |
| OpenWAM-Alpha | [OpenWAM](models/OpenWAM) | [l0_wam.py](src/ace_training/l0_wam.py) | PyTorch / Accelerate / DeepSpeed ZeRO-2 | 4 × 8 × 8 | 32 |

## 训练启动命令

每条命令单独启动一个模型，使用**单机 8 卡、Global Batch 256、30,000 次优化器更新**。示例统一训练整理玩具（`toy`），机器人和人类各 75 条（`--ratio 1`）。微批和累积次数沿用上表的[正式训练配置](experiment.json)。

在仓库根目录执行。先按[环境与权重说明](PORTING.md#参考环境)激活对应模型的 Python 环境，准备预训练权重和[数据目录](PORTING.md#数据接口)。启动器负责分配八张卡，直接运行 `python plan.py` 即可。**去掉 `--train` 可预览命令**，预览不会占用 GPU。

```bash
# 改成包含 experiment.json、index/ 和 splits/ 的实际目录
export ACE_L0_ROOT="/path/to/ace-l0"
# 仅在从桶读取视频时设置，前缀须与索引中的视频路径一致
# export ACE_VIDEO_ROOT="myremote:bucket/training"
```

### ACT

`--model act` 使用 [StarVLA VM4A 风格的 ACT](src/ace_training/act_starvla.py)。请在单独的 Python 3.10 环境中安装 [ACT 依赖](env/act.json)，并将本仓库的 `experiment.json` 放到 `ACE_L0_ROOT`。每个节点同时只启动一组。

```bash
python plan.py --model act --task toy --ratio 1 \
  --micro-batch 32 --accumulate 1 --input-pipeline baseline \
  --steps 30000 --train
```

- 使用三路 240×320 RGB、16 维状态和 30 帧绝对动作。图像仅除以 255 一次。状态和动作分别按本组统计量做 Z-score，推理函数 `predict` 将动作还原到采集量纲。
- 使用 7 层解码器的最后一层输出。注意力前启用 LayerNorm，潜变量采样和 KL 计算使用 FP32。AdamW 预热 1,200 步，视觉主干和其余参数的峰值学习率分别为 1e-5、5e-5，随后余弦衰减至 1e-6。梯度范数从第 1 步起限制到 1.0。
- 结果默认写入 `$ACE_L0_ROOT/runs/act_starvla_v1/`。完整断点包含模型、优化器、归一化统计和运行配置。第 1 步和每 100 步记录各解码层梯度、视觉投影峰值和首层注意力输入峰值。只恢复同版本、同配置、同数据清单的断点。
- 在 ACT 环境执行 `python verify_act.py` 可用合成样本在 CPU 上检查训练、断点恢复和动作反归一化。无需准备视频或预训练权重。

### Diffusion Policy（DP-Transformer）

主要使用 **DP-Transformer**。启动时显式指定 `--model dp_transformer`。每卡微批 16，累积 2 次，每个训练进程用 6 个线程读取和解码视频。断点和日志默认写入 `$ACE_L0_ROOT/runs/dp_transformer/` 下。

```bash
python plan.py --model dp_transformer --task toy --ratio 1 \
  --micro-batch 16 --accumulate 2 --input-pipeline prefetch --workers 6 \
  --steps 30000 --train
```

<details>
<summary>可选的 U-Net 对照实验</summary>

原 64 组实验矩阵中的 `dp` 对应 U-Net。该架构使用独立的 `runs/dp/` 目录，两种架构的断点不能混用。

```bash
python plan.py --model dp --task toy --ratio 1 \
  --micro-batch 16 --accumulate 2 --input-pipeline prefetch --workers 6 \
  --steps 30000 --train
```

</details>

### π0.5

```bash
python plan.py --model pi05 --task toy --ratio 1 \
  --micro-batch 4 --accumulate 8 \
  --steps 30000 --train
```

### OpenWAM-Alpha

```bash
python plan.py --model openwam_alpha --task toy --ratio 1 \
  --micro-batch 4 --accumulate 8 --gradient-checkpointing on \
  --steps 30000 --train
```

### 切换任务、配比和输出目录

- `--task` 可选 `dish` 收好餐具、`toy` 整理玩具、`dental` 整理牙具、`tissue` 补充台面纸巾。
- `--ratio` 按下表选择。四个模型共用同一任务、同一配比的名单，每组 150 条，每条在完整训练中贡献 51,200 个窗口。
- 断点和日志默认写入 `$ACE_L0_ROOT/runs/<模型>/<任务>/robot_<机器人条数>_human_<人类条数>/`。可用 `--output` 指定独立目录。沿用相同配置和目录可从完整断点续训。重新开始实验请使用新目录。
- 当前仓库提供本地训练与保存功能。集群调度、桶上传和自动清理由部署环境负责。

| `--ratio` | 机器人 ∶ 人类 | 机器人条数 | 人类条数 |
|---|---|---:|---:|
| `0` | 1 ∶ 0 | 150 | 0 |
| `1` | 1 ∶ 1 | 75 | 75 |
| `2` | 1 ∶ 2 | 50 | 100 |
| `3` | 1 ∶ 3 | 38 | 112 |

**吞吐测试**使用独立的 `--benchmark` 模式。ACT 和 DP 每卡 16、累积 2 次、每进程 6 个解码线程，π0.5 和 OpenWAM 每卡 8、累积 4 次。详见[测速命令、实测结果和精度检查](BENCHMARKS.md)。

## 从无数据检查开始

在仓库根目录，使用 Python 3.9 及以上和 NumPy。下列命令不下载数据、不初始化 GPU、不启动训练。第一条检查四个模型的采样计划和原始输入形状，第二条预览一次训练命令。

```bash
python smoke.py
python plan.py --model act --task dish --ratio 1
```

安装 PyAV 后可以生成 3 个小型 30 Hz MP4 文件和合成的动作、状态与索引。输出目录须为新目录。所有示范共享三段合成视频，仅供测试计算流程。真实数据不得混用。使用新终端或清除 ACE_L0_ROOT 即可退出示例环境。

```bash
python demo.py ../ace-demo
export ACE_L0_ROOT="$(cd ../ace-demo && pwd)"
python check_plan.py
python verify_streams.py
python verify_optimizations.py frames --task toy --ratio 1
```

`check_plan.py` 检查 64 组计划、每组 150 条示范和 30k 步采样总数。`verify_streams.py` 验证真实索引与采样范围，使用模拟帧。下列命令在相应模型环境中运行。请先准备需要的模型资源，参见 [适配说明](PORTING.md)。

```bash
export PYTHONPATH="$PWD/src"
# π0.5 与 OpenWAM 仅检查实际视频读取和模型输入转换，分别在各自环境执行
python -m ace_training.l0_pi --task toy --ratio 1 --output ../pi-check --check
python -m ace_training.l0_wam --task toy --ratio 1 --output ../wam-check --check
# ACT 和 DP-Transformer 八卡梯度一致性测试，分别在各自环境执行，不更新参数
python -m torch.distributed.run --standalone --nproc_per_node=8 -m ace_training.l0_small --model act --task dish --ratio 1 --output ../ddp-check --check-ddp
python -m torch.distributed.run --standalone --nproc_per_node=8 -m ace_training.l0_small --model dp --architecture transformer --task toy --ratio 1 --output ../dpt-check --check-ddp
```

如需用合成数据检查本地断点写入，可在 ACT 环境执行两步训练。完成后请将 `ACE_L0_ROOT` 切回真实数据目录。

```bash
python plan.py --model act --task dish --ratio 1 --steps 2 --train
```

## 来源和许可

[SOURCES.json](SOURCES.json) 记录各上游仓库、基准提交、本地修改和新增模块。这里保留 L0 训练所需的源码和许可证，省略无关仿真、其他项目配置、部署服务与原仓库历史。ACT 调用独立安装的 LeRobot，DP 使用 MIT 许可证，OpenPI 和 OpenWAM 包含 Apache-2.0 许可证。各模型及其组件的许可证、NOTICE 和相关条款以相应子目录为准。权重需从各自授权来源另行取得。
