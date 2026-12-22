# ACE L0 单任务训练 · ACT / Diffusion Policy / π0.5 / OpenWAM-Alpha

本仓库用于华为昇腾适配，收录四条实际训练路径的源码快照、实验配置、数据接口和离线验证工具。当前参考实现运行在 NVIDIA GPU 上，尚未在昇腾设备上验证。模型文件直接随仓库提供，无需初始化 Git 子模块。数据、预训练权重和私有基础设施配置需另行准备。

| 模型 | 模型源码 | 训练入口 | 参考框架 | 每卡微批 × 卡数 × 累积 | 预测长度 |
|---|---|---|---|---|---|
| ACT | [act](models/act) | [l0_small.py](src/ace_training/l0_small.py) | PyTorch DDP | 32 × 8 × 1 | 30 |
| Diffusion Policy（U-Net） | [diffusion_policy](models/diffusion_policy) | [l0_small.py](src/ace_training/l0_small.py) | PyTorch DDP | 16 × 8 × 2 | 32 |
| π0.5 | [openpi](models/openpi) | [l0_pi.py](src/ace_training/l0_pi.py) | JAX / Flax / Optax，单进程八卡 FSDP | 4 × 8 × 8 | 50 |
| OpenWAM-Alpha | [OpenWAM](models/OpenWAM) | [l0_wam.py](src/ace_training/l0_wam.py) | PyTorch / Accelerate / DeepSpeed ZeRO-2 | 4 × 8 × 8 | 32 |

上表为仓库内 `experiment.json` 的训练默认值。**八卡测速固定档**用 ACT 和 DP 每卡 16、累积 2 次、每进程 6 个视频读取解码线程，π0.5 和 OpenWAM 每卡 8、累积 4 次。所有组合每次优化器更新都用 256 个样本。`dp_transformer` 可独立测评或训练，不改变原有 64 组矩阵中的 U-Net。

[测速命令、实测结果和精度检查](BENCHMARKS.md) 包含重计算、预取对照及验收范围。预览和正式训练都能显式指定微批与累积次数。保留旧数据目录的用户请注意，`ACE_L0_ROOT/experiment.json` 可能定义了其他训练默认值。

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
# ACT 或 DP 八卡梯度一致性测试，使用随机输入，不执行优化器更新
python -m torch.distributed.run --standalone --nproc_per_node=8 -m ace_training.l0_small --model act --task dish --ratio 1 --output ../ddp-check --check-ddp
```

## 单组训练

选择对应模型的独立环境，保留上一步的合成数据设置或提供真实数据目录。默认只打印命令，显式传入 `--train` 后才会启动。以下二步训练会更新权重并在本地写入断点。

```bash
python plan.py --model act --task dish --ratio 1 --steps 2 --train
```

- 模型参数为 `act`、`dp`、`dp_transformer`、`pi05`、`openwam_alpha`。单次只启动一组。完整训练省略 `--steps`，每组执行 30,000 次优化器更新，global batch 256。
- 任务为 `dish` 收好餐具、`toy` 整理玩具、`dental` 整理牙具、`tissue` 补充台面纸巾。
- `--ratio` 取 0、1、2、3，对应机器人和人类条数分别为 150/0、75/75、50/100、38/112。四个模型使用同一批名单，单次训练只用一个任务。每组保持 150 条，每条在全程贡献 51,200 个窗口。
- [实验配置](experiment.json) 定义网络、优化器和采样规格。匿名节点名仅用于复现排程顺序。启动器使用当前 Python 环境，默认将结果保存到数据根目录的 `runs/` 下。可用 `--output` 指定独立目录。使用相同配置与输出目录可从已有完整断点恢复。请勿让两个进程写入同一目录。
- [适配说明](PORTING.md) 包含硬件相关代码位置、环境版本、真实数据接口、权重和验收项目。发布版不含集群调度、桶上传和自动清理脚本。

## 来源和许可

[SOURCES.json](SOURCES.json) 记录各上游仓库、基准提交、本地修改和新增模块。这里保留 L0 训练所需的源码和许可证，省略无关仿真、其他项目配置、部署服务与原仓库历史。ACT 和 DP 使用 MIT 许可证，OpenPI 和 OpenWAM 包含 Apache-2.0 许可证。各模型及其组件的许可证、NOTICE 和相关条款以相应子目录为准。权重需从各自授权来源另行取得。
