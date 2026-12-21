"""Preview the experiment matrix or launch a single run from the active model environment."""

import argparse, os, sys, subprocess, shlex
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
                    path = f"{model}/{task}/robot_{nr:03d}_human_{nh:03d}"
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
                        archive=f"{cfg['checkpoint_root']}/{model}/{group}",
                    )


def command(row):
    model = row["model"]
    env = os.environ.copy()
    for k in list(env):
        if k.lower() in ("http_proxy", "https_proxy", "all_proxy"):
            env.pop(k)
    env.update(
        CUDA_VISIBLE_DEVICES=row["gpu"],
        PYTHONPATH=str(CODE / "src"),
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
        if model == "act" and cfg["act_parallelism"][row["host"]] > 1:
            # This torch version uses a fixed port for --standalone.
            cmd += ["--rdzv_backend=c10d", "--rdzv_endpoint=localhost:0",
                    "--rdzv_id=" + row["run"].replace("/", "-")]
        else:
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=cfg["models"])
    p.add_argument("--task", choices=cfg["tasks"])
    p.add_argument("--ratio", type=int, choices=range(4), help="human parts per robot part")
    p.add_argument("--steps", type=int, default=cfg["optimizer_steps"])
    p.add_argument("--output", type=Path)
    p.add_argument("--train", action="store_true", help="execute one experiment, local checkpoint output only")
    a = p.parse_args()
    if not 1 <= a.steps <= cfg["optimizer_steps"]:
        p.error("--steps must be 1..30000")
    jobs = [r for r in matrix() if (a.model is None or r["model"] == a.model)
            and (a.task is None or r["task"] == a.task)
            and (a.ratio is None or r["ratio"] == cfg["robot_to_human"][a.ratio])]
    if (a.train or a.output) and len(jobs) != 1:
        p.error("select one run with --model, --task and --ratio")
    for row in jobs:
        row["updates"] = a.steps
        cmd, env, dest = command(row)
        if a.output:
            dest = a.output.expanduser().resolve()
            cmd[-1] = str(dest)
        elif a.steps != cfg["optimizer_steps"]:
            dest = dest / f"smoke-{a.steps}"
            cmd[-1] = str(dest)
        print(row["name"], row["ratio"], row["manifest"], shlex.join(cmd), flush=True)
        if a.train:
            if not (ROOT / row["manifest"]).is_file():
                p.error("Missing split. Run make_splits.py after preparing index/ or supply the split.")
            subprocess.run(cmd, env=env, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
