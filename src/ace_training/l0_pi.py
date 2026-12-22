"""Single-node pi0.5 fine-tuning on PiperX and human L0 data."""

import argparse, functools, json, math, os, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "models/openpi"
CACHE = Path(os.environ.get("OPENPI_DATA_HOME", Path.home() / ".cache/openpi")).expanduser()
PARAMS = CACHE / "openpi-assets/checkpoints/pi05_base/params"
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "packages/openpi-client/src"), str(ROOT)]
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.88")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["WANDB_MODE"] = "disabled"
import jax
import jax.numpy as jnp
from openpi.models import model, pi0_config, tokenizer
from openpi.shared import normalize
from openpi.training import checkpoints, config, optimizer, sharding, weight_loaders
from openpi_client import image_tools
from scripts import train as op
from .l0_stream import CAMS, Stream
from .l0_settings import verify_world, settings, atomic


def configure(a, gpus):
    h = settings()["models"]["pi05"]
    assert (PARAMS / "_METADATA").is_file()
    verify_world("pi05", gpus)
    return config.TrainConfig(
        name="pi05_l0",
        exp_name=f"{a.task}_r1h{a.ratio}",
        seed=42,
        model=pi0_config.Pi0Config(pi05=True, action_dim=32, action_horizon=h["horizon"]),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(PARAMS)),
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=h["warmup"],
            peak_lr=h["lr"],
            decay_steps=max(501, a.steps),
            decay_lr=h["end_lr"],
        ),
        ema_decay=h["ema"],
        num_train_steps=a.steps,
        batch_size=h["micro_per_gpu"] * gpus,
        gradient_accumulation_steps=h["accumulate"],
        fsdp_devices=gpus,
        num_workers=0,
        save_interval=h["save_every"],
        keep_period=None,
        wandb_enabled=False,
    )


class Input:
    def __init__(self, a, cfg):
        self.stream = Stream(a.task, a.ratio, horizon=cfg.model.action_horizon)
        self.prompt = settings()["tasks"][a.task]["prompt"]
        self.size = cfg.batch_size
        assert (CACHE / "big_vision/paligemma_tokenizer.model").is_file()
        self.tokenizer = tokenizer.PaligemmaTokenizer(max_len=cfg.model.max_token_len)
        self.stats = {}
        for k, src in [("state", "state"), ("actions", "action")]:
            val = {f: self.stream.stats[src + "_" + f].copy() for f in ["mean", "std", "q01", "q99"]}
            low, high = val["q01"], val["q99"]
            small = high - low < 1e-5
            low[small] = (val["mean"] - 3 * val["std"])[small]
            high[small] = (val["mean"] + 3 * val["std"])[small]
            self.stats[k] = normalize.NormStats(**val)

    def data_config(self):
        return SimpleNamespace(asset_id="piperx", norm_stats=self.stats)

    def scaled(self, key, x):
        s = self.stats[key]
        return (x - s.q01) / (s.q99 - s.q01 + 1e-6) * 2 - 1

    def batch(self, step, micro):
        b = self.stream.batch(step, micro, self.size)
        state = self.scaled("state", b["state"])
        act = self.scaled("actions", b["action"])
        assert np.isfinite(act).all() and np.isfinite(state).all()
        tokens, masks = zip(*(self.tokenizer.tokenize(self.prompt, state=x) for x in state))
        rgb = image_tools.resize_with_pad(b["image"][:, 0], 224, 224)
        obs = model.Observation.from_dict(
            {
                "image": {k: rgb[:, i] for i, k in enumerate(model.IMAGE_KEYS)},
                "image_mask": {k: np.ones(self.size, dtype=bool) for k in model.IMAGE_KEYS},
                "state": np.pad(state, ((0, 0), (0, 16))),
                "tokenized_prompt": np.asarray(tokens, dtype=np.int32),
                "tokenized_prompt_mask": np.asarray(masks, dtype=bool),
            }
        )
        return obs, np.pad(act, ((0, 0), (0, 0), (0, 16)))


def run(a):
    from .l0_settings import runtime_settings
    h = runtime_settings("pi05", a.micro_batch, a.accumulate)
    out = a.output.resolve()
    stop = a.steps if a.benchmark_steps is None else a.benchmark_steps
    if not 1 <= stop <= a.steps <= 30000:
        raise ValueError("Invalid training or benchmark duration")
    if a.benchmark_steps and (out / "metrics.jsonl").exists():
        raise ValueError("Use a fresh benchmark directory")
    jax.config.update("jax_compilation_cache_dir", str(out.parent / ".jax_cache"))
    cfg = configure(a, 8 if a.check else jax.device_count())
    data = Input(a, cfg)
    if a.check:
        obs, act = data.batch(0, 0)
        print("pi05 data only", obs.state.shape, act.shape)
        return
    if (
        jax.default_backend() != "gpu"
        or jax.process_count() != 1
        or jax.local_device_count() != 8
        or cfg.batch_size * cfg.gradient_accumulation_steps != 256
    ):
        raise RuntimeError("pi0.5 requires eight local GPUs, one JAX controller and global batch 256")
    out.mkdir(parents=True, exist_ok=True)
    spec = json.dumps(
        dict(
            model="pi05",
            task=a.task,
            ratio=a.ratio,
            steps=a.steps,
            global_batch=256,
            seed=42,
            cameras=dict(zip(CAMS, model.IMAGE_KEYS)),
            index=data.stream.digest,
            episode_counts=data.stream.episode_counts,
            prompt=data.prompt,
            normalization="quantile",
            asset_id="piperx",
            config=settings()["models"]["pi05"],
        ),
        indent=2,
    )
    if (out / "run.json").exists() and (out / "run.json").read_text() != spec:
        raise ValueError("config mismatch")
    atomic(out / "run.json", spec)
    mesh = sharding.make_mesh(cfg.fsdp_devices)
    ds = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    train_rng, init_rng = jax.random.split(jax.random.key(cfg.seed))
    manager, resuming = None, False
    if not a.benchmark_steps:
        manager, resuming = checkpoints.initialize_checkpoint_dir(
            out / "checkpoints", keep_period=None, overwrite=False, resume=True
        )
    try:
        state, ss = op.init_train_state(cfg, init_rng, mesh, resume=resuming)
        if resuming:
            state = checkpoints.restore_state(manager, state, data)
        jax.block_until_ready(state)
        start = int(state.step)
        assert (not start or start == manager.latest_step()) and int(state.opt_state.mini_step) == 0
        update = jax.jit(
            functools.partial(op.train_step, cfg),
            in_shardings=(rep, ss, ds),
            out_shardings=(ss, rep),
            donate_argnums=(1,),
        )
        print("pi05 starting at", start, flush=True)
        with (out / "metrics.jsonl").open("a", buffering=1) as log:
            for step in range(start, stop):
                begin = time.monotonic()
                losses = []
                for micro in range(cfg.gradient_accumulation_steps):
                    batch = jax.device_put(data.batch(step, micro), ds)
                    with sharding.set_mesh(mesh):
                        state, info = update(train_rng, state, batch)
                    losses.append(info["loss"])
                if a.benchmark_steps:
                    jax.block_until_ready(state)
                loss = float(jnp.mean(jnp.stack(losses)))
                grad = float(info["grad_norm"])
                if not (math.isfinite(loss) and math.isfinite(grad) and int(state.step) == step + 1):
                    raise RuntimeError("invalid optimizer step")
                event = json.dumps(
                    dict(
                        step=step + 1,
                        loss=loss,
                        grad_norm=grad,
                        seconds=time.monotonic() - begin,
                        wall_time=time.time(),
                        peak_gib=max((d.memory_stats() or {}).get("peak_bytes_in_use", 0)
                                     for d in jax.local_devices()) / 2**30,
                        global_batch=cfg.batch_size * cfg.gradient_accumulation_steps,
                        micro_per_gpu=h["micro_per_gpu"],
                        accumulate=cfg.gradient_accumulation_steps,
                        optimizer_steps=int(state.step),
                    )
                )
                print(event, file=log)
                if a.benchmark_steps or step == start or (step + 1) % 10 == 0:
                    print(event, flush=True)
                if not a.benchmark_steps and ((step + 1) % cfg.save_interval == 0 or step + 1 == a.steps):
                    checkpoints.save_state(manager, state, data, step + 1)
                    manager.wait_until_finished()
                    assert manager.latest_step() == step + 1
                    atomic(out / "READY", f"checkpoints/{step + 1}\n")
        if manager is not None:
            assert manager.latest_step() == a.steps
    finally:
        data.stream.close()
        if manager is not None:
            manager.close()
    if not a.benchmark_steps:
        atomic(out / "DONE", str(a.steps) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=settings()["tasks"])
    p.add_argument("--ratio", type=int, choices=range(4), required=True)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--benchmark-steps", type=int, help="No checkpoints, count optimizer updates")
    p.add_argument("--micro-batch", type=int, choices=(4, 8))
    p.add_argument("--accumulate", type=int, choices=(4, 8))
    p.add_argument("--check", action="store_true")
    run(p.parse_args())
