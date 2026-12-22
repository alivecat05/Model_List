# 八卡训练短测与一致性检查

每条命令在对应模型的环境中运行。按 [PORTING.md](PORTING.md) 准备模型资源、索引、名单和视频路径。下列命令使用同一任务的 75 条机器人和 75 条人类示范。每个输出目录必须是新路径。测速不写模型权重，保留 30,000 步训练所用的学习率计划。将预热排除后，用全局样本数除以计时段的实际耗时，包含视频读取等待、反向传播、梯度同步、优化器和适用的 EMA 更新。

## 复现命令

ACT 和 DP 的测速默认值是每卡微批 16、每个训练进程 6 个相机读取解码线程、累积 2 次。两种 DP 主干各自独立。π0.5 和 OpenWAM 的测速使用每卡 8、累积 4 次。每次更新都核对批量 256。π0.5 使用一个 JAX 进程管理 8 卡，其他模型使用 8 个进程。

```bash
python plan.py --model act --task toy --ratio 1 --benchmark --micro-batch 16 --workers 6 --warmup 12 --steps 30 --audit-update --output ../act-fast
python plan.py --model dp --task toy --ratio 1 --benchmark --micro-batch 16 --workers 6 --warmup 10 --steps 35 --audit-update --output ../unet-fast
python plan.py --model dp_transformer --task toy --ratio 1 --benchmark --micro-batch 16 --workers 6 --warmup 20 --steps 100 --audit-update --output ../dpt-fast
python plan.py --model pi05 --task toy --ratio 1 --benchmark --micro-batch 8 --accumulate 4 --warmup 3 --steps 12 --output ../pi8
python plan.py --model openwam_alpha --task toy --ratio 1 --benchmark --micro-batch 8 --accumulate 4 --gradient-checkpointing on --warmup 3 --steps 8 --output ../wam-on
python plan.py --model openwam_alpha --task toy --ratio 1 --benchmark --micro-batch 8 --accumulate 4 --gradient-checkpointing off --warmup 3 --steps 8 --output ../wam-off
```

查看输出中的 `benchmark.json`、`metrics.jsonl` 和 `run.json`。本地运行元数据含数据集标识，请勿公开。正式训练用 `--train` 和独立输出目录，省略 `--steps` 执行 30,000 次更新。用相同微批、架构、重计算设置和名单恢复对应断点。默认训练配置见 [README](README.md)。ACT 如需沿用固定档，可显式指定 `--micro-batch 16 --workers 6 --accumulate 2`。ACT 的 `--max-grad-norm` 默认关闭，显式传入正值后从第 101 步开始生效，本次测速未使用。

## 对照结果

单机 8 张 A800 80 GB，桶内真实三视角视频，单次短跑。速度单位为样本/秒。单项的串行和预取对照在同一节点、相同微批和相同计算环境下完成，不同架构之间不做等价假设。下表的串行指每段视频内逐个读取相机，原有跨示范预取仍开启。

| 模型 | 每卡微批 × 累积 | 预热 + 计时更新数 | 串行 | 6 线程预取 |
|---|---|---|---|---|
| ACT | 16 × 2 | 12 + 30 | 881.80 | 1,002.89 |
| ACT | 32 × 1 | 12 + 30 | 892.19 | 1,169.05 |
| DP U-Net | 16 × 2 | 10 + 35 | 946.93 | 1,002.94 |
| DP Transformer | 16 × 2 | 20 + 100 | 827.22 | 915.84 |

DP 升级到 PyTorch 2.0.1、torchvision 0.15.2、CUDA 11.8。先前 PyTorch 1.12.1 下 DP Transformer 的同档流式记录为 522.72 样本/秒，跨环境的 120 步最大绝对损失差为 0.000044。跨运行对照受设备和存储负载影响。各组保持原图像尺寸与动作长度。ACT 和 [DP](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/config/task/real_pusht_image.yaml) 每路高 240、宽 320，[π0.5](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/model.py) 每路 224 × 224，[OpenWAM](https://github.com/OpenWAM-Official/OpenWAM/blob/main/configs/dataloader/robotwin.yaml) 拼接后高 384、宽 320，共 9 帧。

| 模型 | 每卡微批 × 累积 | 预热 + 计时更新数 | 样本/秒 |
|---|---|---|---|
| π0.5 | 8 × 4 | 3 + 12 | 43.51 |
| OpenWAM 开重计算 | 8 × 4 | 3 + 8 | 31.66 |
| OpenWAM 关重计算 | 8 × 4 | 3 + 8 | 36.84 |

π0.5 先前 MB4 同长度记录为 35.57 样本/秒，15 步平均训练损失从 0.088405 变为 0.089212。OpenWAM 先前 MB4 开重计算的前 11 步按相同口径为 24.85 样本/秒。MB8 关重计算时首个进程的峰值分配从 37.81 增至 65.09 GiB，11 步动作损失最大绝对差为 0.0000265，总损失最大绝对差为 0.0000273。正式配置保持大模型 MB4 和 OpenWAM 重计算开启。改变微批可能改变随机数分配和浮点归约顺序。

## 质量检查

```bash
python smoke.py
python verify_optimizations.py frames --task toy --ratio 1 --workers 6
python plan.py --model dp_transformer --task toy --ratio 1 --benchmark --input-pipeline baseline --warmup 20 --steps 100 --audit-update --output ../dpt-base
python verify_optimizations.py compare ../dpt-base ../dpt-fast
```

- `smoke.py` 用合成输入核查 64 组配置、命令行批量约束以及改变微批前后同一步的样本顺序、视图、目标动作与掩码。真实数据的 `frames` 抽取两种来源各一段，320 个采样窗口共 1,116 张去重后的各相机图像，逐像素一致。
- 对 ACT 和 DP，去掉 `--workers 6` 并指定 `--input-pipeline baseline` 即可生成对应基线。两组都带 `--audit-update`。上表四组各自的八进程首批输入、初始参数、首步梯度、更新后的参数及适用的 EMA 参数摘要相同。含预热的全部记录中，损失、梯度范数、学习率和来源计数逐步相等。参数和梯度摘要只在首步计算，取自同步后的 rank 0。
- `compare` 要求记录完全一致，报告最大绝对差并在不一致时返回非零值。可用 `python verify_optimizations.py compare ../wam-on ../wam-off` 定位重计算差异。π0.5 的累积和恢复测试位于 [gradient_accumulation_test.py](models/openpi/scripts/gradient_accumulation_test.py)，验证累积 4 次和 8 次的优化器更新边界、EMA 和参数。
- 这些结果只覆盖上述数据、步数与数值检查。评估最终训练质量应使用独立的同任务评测集，固定起始场景、推理设置与训练预算，按任务和配比分别对比动作误差、夹爪误差及真机成功率。当前训练名单没有预留验证集，不能用短测训练损失承诺最终成功率不变。
