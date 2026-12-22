"""Preview the experiment matrix or launch a single run from the active model environment."""

import argparse, os, sys, subprocess, shlex, json, math, statistics
from pathlib import Path


CODE = Path(__file__).resolve().parent
ROOT = Path(os.getenv("ACE_L0_ROOT", CODE)).expanduser().resolve()
sys.path.insert(0, str(CODE / "src"))
from ace_training.l0_settings import settings, counts, manifest

cfg = settings()


def matrix():
    for host, models in cfg["hosts"].items():
        # Each independent run uses all eight GPUs on exactly one host.
        for model, tasks in models.items():
            h = cfg["models"][model]
            for task, ratios in tasks.items():
                for ratio in ratios:
                    gpu = ",".join(map(str, range(h["gpus"])))
                    nr, nh = counts(ratio)
                    folder = "act_starvla_v1" if model == "act" else model
                    path = f"{folder}/{task}/robot_{nr:03d}_human_{nh:03d}"
                    ratio_name = cfg["robot_to_human"][ratio].replace(":", "_")
                    group = f"L0_{cfg['tasks'][task]['name']}_{ratio_name}"
                    total = cfg["optimizer_steps"] * cfg["global_batch"]
                    yield dict(
                        host=host,
                        gpu=gpu,
                        gpus=h["gpus"],
                        model=model,
                        task=task,
                        name=cfg["tasks"][task]["name"],
                        ratio=cfg["robot_to_human"][ratio],
                        updates=cfg["optimizer_steps"],
                        global_batch=cfg["global_batch"],
                        micro_per_gpu=h["micro_per_gpu"],
                        accumulate=h["accumulate"],
                        robot_episodes=nr,
                        human_episodes=nh,
                        total_episodes=nr + nh,
                        manifest=manifest(task, ratio),
                        robot_examples=total * nr // 150,
                        human_examples=total * nh // 150,
                        run=path,
                        archive=f"{cfg['checkpoint_root']}/{folder}/{group}",
                    )


def command(row):
    model = row["model"]
    env = os.environ.copy()
    for k in list(env):
        if k.lower() in ("http_proxy", "https_proxy", "all_proxy"):
            env.pop(k)
    env.update(
        CUDA_VISIBLE_DEVICES=row["gpu"],
        PYTHONPATH=os.pathsep.join(filter(None, [str(CODE / "src"), env.get("PYTHONPATH")])),
        ACE_L0_ROOT=str(ROOT),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        MUJOCO_GL="disable",
        WANDB_MODE="disabled",
        NO_PROXY="*",
        no_proxy="*",
        HF_HUB_OFFLINE="1",
    )
    exe = Path(sys.executable)
    cmd = [str(exe), "-u", "-m"]
    if model == "pi05":
        # One JAX controller owns a single mesh spanning all 8 local devices.
        cmd += ["ace_training.l0_pi"]
    else:
        cmd += ["torch.distributed.run"]
        cmd += ["--standalone"]
        cmd += ["--nnodes=1", f"--nproc_per_node={row['gpus']}", "-m"]
        if model == "openwam_alpha":
            cmd += ["ace_training.l0_wam"]
        else:
            cmd += ["ace_training.l0_small", "--model", model]
    dest = (ROOT / "runs") / row["run"]
    cmd += [
        "--task",
        row["task"],
        "--ratio",
        row["ratio"].split(":")[1],
        "--steps",
        str(row["updates"]),
        "--output",
        str(dest),
    ]
    return cmd, env, dest


def report(path, warmup, steps, micro, accum, model, cmd):
    records = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
    if len(records) != steps + warmup:
        raise RuntimeError("Incomplete benchmark")
    for i, x in enumerate(records, 1):
        if (x["step"] != i or x.get("optimizer_steps", i) != i or x["global_batch"] != 256
                or x.get("micro_per_gpu", x.get("per_gpu")) != micro or x.get("accumulate", 1) != accum
                or not math.isfinite(x["loss"])):
            raise RuntimeError(f"Invalid update at step {i}")
    end = [r["wall_time"] for r in records[warmup - 1:]]
    durations = [b - a for a, b in zip(end, end[1:])]
    if min(durations) <= 0:
        raise RuntimeError("Nonmonotonic timestamps")
    result = dict(devices=8, global_batch=256, micro_per_gpu=micro, accumulate=accum,
                  warmup=warmup, steps=steps, elapsed=sum(durations),
                  samples_per_second=256 * steps / sum(durations),
                  median_seconds=statistics.median(durations), last_loss=records[-1]["loss"])
    result["model"] = model
    if "--input-pipeline" in cmd:
        result["input_pipeline"] = cmd[cmd.index("--input-pipeline") + 1]
    if "--workers" in cmd:
        result["workers"] = int(cmd[cmd.index("--workers") + 1])
        result["prefetch_groups"] = int(cmd[cmd.index("--prefetch-groups") + 1])
    if "gradient_checkpointing" in records[0]:
        result["gradient_checkpointing"] = records[0]["gradient_checkpointing"]
    (path / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=[*cfg["models"], "dp_transformer"],
                   help="dp selects U-Net, dp_transformer selects the image Transformer")
    p.add_argument("--input-pipeline", choices=("baseline", "prefetch"), help="ACT/DP benchmark default: prefetch. ACT training default: baseline")
    p.add_argument("--workers", "--decode-workers", dest="decode_workers", type=int, choices=range(1, 13),
                   help="camera read/decode workers per process (prefetch only, default 6)")
    p.add_argument("--prefetch-groups", type=int, choices=range(1, 9), help="future episode groups per rank")
    p.add_argument("--task", choices=cfg["tasks"])
    p.add_argument("--ratio", type=int, choices=range(4), help="human parts per robot part")
    p.add_argument("--steps", type=int, help="optimizer updates, excluding benchmark warmup")
    p.add_argument("--output", type=Path)
    p.add_argument("--micro-batch", type=int, help="per GPU, ACT/DP 16 or 32, large models 4 or 8. Benchmark defaults: 16 and 8")
    p.add_argument("--accumulate", type=int, help="default 32 / micro-batch")
    p.add_argument("--gradient-checkpointing", choices=("on", "off"), help="OpenWAM activations")
    p.add_argument("--audit-update", action="store_true", help="ACT/DP benchmarks: fingerprint first update")
    p.add_argument("--max-grad-norm", type=float, help="ACT gradient norm cap from update 1 (default 1.0)")
    p.add_argument("--warmup", type=int, help="benchmark warmup iterations (default 3 large / 20 small)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true", help="run local training with checkpoints")
    mode.add_argument("--benchmark", action="store_true", help="time optimizer updates without saving weights")
    a = p.parse_args()
    transformer = a.model == "dp_transformer"
    if transformer:
        a.model = "dp"
    if a.input_pipeline or a.decode_workers or a.prefetch_groups:
        if a.model not in ("act", "dp"):
            p.error("input-pipeline and decode options require ACT or DP")
        if a.input_pipeline is None and (a.decode_workers or a.prefetch_groups):
            a.input_pipeline = "prefetch"
        if a.input_pipeline == "baseline" and (a.decode_workers or a.prefetch_groups):
            p.error("baseline uses the original pipeline settings")
    large = a.model in ("pi05", "openwam_alpha")
    if a.audit_update and (not a.benchmark or large):
        p.error("--audit-update requires an ACT or DP benchmark")
    if a.max_grad_norm is not None and (a.model != "act" or not math.isfinite(a.max_grad_norm) or a.max_grad_norm <= 0):
        p.error("only ACT supports a positive --max-grad-norm")
    if a.gradient_checkpointing and a.model != "openwam_alpha":
        p.error("--gradient-checkpointing only applies to OpenWAM")
    if not a.benchmark and a.warmup is not None:
        p.error("--warmup requires --benchmark")
    if a.benchmark and not a.output:
        p.error("select a fresh --output directory for the benchmark")
    if (a.micro_batch is not None or a.accumulate is not None) and not a.model:
        p.error("select --model with batch options")
    if a.steps is None:
        a.steps = (12 if large else 100) if a.benchmark else cfg["optimizer_steps"]
    warmup = 0
    if a.benchmark:
        warmup = (3 if large else 20) if a.warmup is None else a.warmup
        if warmup < 1:
            p.error("--warmup must be positive")
    if a.steps < 1 or a.steps + warmup > cfg["optimizer_steps"]:
        p.error("step count including benchmark warmup must be 1..30000")
    jobs = [r for r in matrix() if (a.model is None or r["model"] == a.model)
            and (a.task is None or r["task"] == a.task)
            and (a.ratio is None or r["ratio"] == cfg["robot_to_human"][a.ratio])]
    if (a.train or a.output or a.benchmark) and len(jobs) != 1:
        p.error("select one run with --model, --task and --ratio")
    for row in jobs:
        default_micro = 16 if transformer else row["micro_per_gpu"]
        if a.benchmark:
            default_micro = 8 if large else 16
        micro = a.micro_batch if a.micro_batch is not None else default_micro
        choices = (16, 32) if row["model"] in ("act", "dp") else (4, 8)
        if micro not in choices:
            p.error("unsupported per-device micro-batch for this model")
        accum = 32 // micro if a.accumulate is None else a.accumulate
        if row["gpus"] != 8 or 8 * micro * accum != 256:
            p.error("8 devices x micro-batch x accumulation must equal 256")
        if not a.benchmark:
            row["updates"] = a.steps
        cmd, env, dest = command(row)
        if transformer:
            dest = ROOT / "runs/dp_transformer" / Path(row["run"]).relative_to("dp")
        if a.output:
            dest = a.output.expanduser().resolve()
        elif a.steps != cfg["optimizer_steps"]:
            dest = dest / f"smoke-{a.steps}"
        cmd[-1] = str(dest)
        if row["model"] in ("pi05", "openwam_alpha"):
            cmd.extend(["--micro-batch", str(micro), "--accumulate", str(accum)])
            if a.gradient_checkpointing:
                cmd.extend(["--gradient-checkpointing", a.gradient_checkpointing])
            if a.benchmark:
                cmd.extend(["--benchmark-steps", str(warmup + a.steps)])
        else:
            if a.audit_update:
                cmd.append("--audit-update")
            if row["model"] == "act":
                act_cfg = cfg["models"]["act"]
                if act_cfg.get("model") != "act_starvla_v1" or act_cfg.get("pre_norm") is not True:
                    p.error("Use the current experiment.json in ACE_L0_ROOT for ACT")
                cmd.extend(["--max-grad-norm", str(a.max_grad_norm or act_cfg["max_grad_norm"])])
            policy = cfg["models"][row["model"]]
            if row["model"] == "dp":
                cmd.extend(["--architecture", "transformer" if transformer else "unet"])
            cmd.extend(["--micro-batch", str(micro), "--accumulate", str(accum)])
            pipeline = a.input_pipeline or ("prefetch" if a.benchmark or row["model"] == "dp" else "baseline")
            cmd.extend(["--input-pipeline", pipeline])
            if pipeline == "prefetch":
                cmd.extend(["--workers", str(a.decode_workers or policy.get("decode_workers", 6)),
                            "--prefetch-groups", str(a.prefetch_groups or policy.get("prefetch_groups", 6))])
            if a.benchmark:
                cmd.extend(["--benchmark", "--benchmark-steps", str(warmup + a.steps)])
        print("dp_transformer" if transformer else row["model"], row["name"], row["ratio"], f"8 x {micro} x {accum} = 256",
              row["manifest"], shlex.join(cmd), flush=True)
        if a.train or a.benchmark:
            if not (ROOT / row["manifest"]).is_file():
                p.error("Missing split. Run make_splits.py after preparing index/ or supply the split.")
            if a.train and (dest / "benchmark.json").exists():
                p.error("Choose a training directory separate from benchmark results")
            if a.benchmark:
                if dest.exists():
                    p.error("benchmark --output must not exist")
                dest.mkdir(parents=True)
            subprocess.run(cmd, env=env, cwd=ROOT, check=True)
            if a.benchmark:
                report(dest, warmup, a.steps, micro, accum, "dp_transformer" if transformer else row["model"], cmd)


if __name__ == "__main__":
    main()
