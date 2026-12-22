"""OpenWAM-Alpha joint training with current and future three-view video."""

import argparse, os, sys, json, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "models/OpenWAM"
BASE = Path(os.environ.get("OPENWAM_BASE", ROOT / "assets/openwam_ckpt/openwam_alpha/OpenWAM-Alpha-Pretrain-Foundation-Model")).expanduser().resolve()
sys.path.insert(0, str(ROOT))
os.environ.update(
    HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false"
)
import torch
from PIL import Image
from scipy.spatial.transform import Rotation
from omegaconf import OmegaConf
from .l0_stream import Stream, CAMS
from .l0_settings import verify_world, settings, atomic
from openwam.dataloader.transforms.multiview import (
    assemble_multiview_layout,
    format_prompt_for_inference,
)
from openwam.dataloader.utils.normalization import (
    apply_normalization,
    pin_rot6d_identity,
    ROT6D_DIMS_EEF20,
)
from openwam.dataloader.utils.unify_action import map_to_unify
from openwam.train.utils import checkpointing as ckpt


def stats16to20(stats):
    result = {}
    for src, key in [("action", "eef"), ("state", "eef_state")]:
        d = {}
        for k in ("min", "max", "mean", "std", "q01", "q99"):
            raw = stats[f"{src}_{k}"]
            z = np.zeros(20, np.float32)
            z[[0, 1, 2, 9, 10, 11, 12, 19]] = raw[[0, 1, 2, 7, 8, 9, 10, 15]]
            d[k] = z
        d["min"][[9, 19]] = 0
        d["max"][[9, 19]] = 0.1
        pin_rot6d_identity(d, ROT6D_DIMS_EEF20)
        result[key] = d
    return result


def unify(x, stats):
    arms = np.asarray(x, np.float32).reshape(-1, 8)
    rot = Rotation.from_quat(arms[:, 3:7]).as_matrix()
    eef = (
        np.concatenate((arms[:, :3], rot[:, :, 0], rot[:, :, 1], arms[:, 7:]), axis=-1)
        .astype("f")
        .reshape(-1, 20)
    )
    return map_to_unify(apply_normalization(eef, stats, "min-max"), np.r_[0:10, 34:44], 80)


def convert(b, stats, prompt, size):
    assert b["image"].shape == (size, 9, 3, 240, 320, 3) and b["action"].shape == (size, 32, 16)
    samples = []
    for i in range(size):
        video = [
            assemble_multiview_layout(
                {cam: Image.fromarray(x) for cam, x in zip(CAMS, frames)}, list(CAMS), 384, 320
            )
            for frames in b["image"][i]
        ]
        act, mask = unify(b["action"][i], stats["eef"])
        obs, _ = unify(b["state"][i], stats["eef_state"])
        assert np.isfinite(act).all() and np.isfinite(obs).all()
        samples.append(
            dict(
                video=video,
                first_frame_image=[video[0]],
                video_mask=torch.from_numpy(b["video_valid"][i].copy()),
                prompt=prompt,
                action=torch.from_numpy(act),
                proprio=torch.from_numpy(obs),
                action_mask=torch.from_numpy(
                    np.broadcast_to(mask, (32, 80)).copy() & (~b["pad"][i, :, None])
                ),
                proprio_mask=torch.from_numpy(mask[None, :]),
                vace_video=None,
                active_arm="both",
            )
        )
    return samples


def run(a):
    from .l0_settings import runtime_settings
    h = runtime_settings("openwam_alpha", a.micro_batch, a.accumulate)
    out = a.output.resolve()
    stop = a.steps if a.benchmark_steps is None else a.benchmark_steps
    if not 1 <= stop <= a.steps <= 30000:
        raise ValueError("Invalid training or benchmark duration")
    if a.benchmark_steps and (out / "metrics.jsonl").exists():
        raise ValueError("Use a fresh benchmark directory")
    if a.gradient_checkpointing == "off":
        h["use_gradient_checkpointing"] = False
    elif a.gradient_checkpointing == "on":
        h.pop("use_gradient_checkpointing", None)
    rank = 0 if a.check else int(os.environ["RANK"])
    world = h["gpus"] if a.check else int(os.environ["WORLD_SIZE"])
    size = h["micro_per_gpu"]
    accum = h["accumulate"]
    verify_world("openwam_alpha", world)
    if not a.check and (
        torch.cuda.device_count() != 8 or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != 8
    ):
        raise RuntimeError("OpenWAM-alpha requires eight local GPUs")
    resume = None if a.check or a.benchmark_steps else ckpt.find_latest_accel_state(str(out))
    cfg = OmegaConf.load(ROOT / "configs/train.yaml")
    del cfg.defaults
    cfg.model = OmegaConf.load(BASE / "config.yaml").model
    cfg.project.seed = 42
    cfg.project.output_dir = str(out)
    cfg.project.wandb.project = None
    text = settings()["tasks"][a.task]["prompt"]
    cfg.dataloader = dict(
        type="piperx_l0",
        task=a.task,
        ratio=a.ratio,
        prompt=text,
        action_mode="eef",
        action_representation="absolute_xyz_rot6d_grip_m",
        normalize_mode="min-max",
        unify_action=True,
        unify_action_map=["0-9", "34-43"],
        unify_state_map=None,
        camera_layout=list(CAMS),
        target_camera="head",
        height=384,
        width=320,
        multiview=True,
        num_frames=33,
        video_stride=4,
        window_stride=1,
        normalization_stats_path="normalization_stats.npy",
    )
    cfg.training.update(
        dict(
            batch_size=size,
            gradient_accumulation_steps=accum,
            num_epochs=None,
            learning_rate=h["lr"],
            weight_decay=h["weight_decay"],
            warmup_ratio=h["warmup_ratio"],
            lambda_video=h["lambda_video"],
            lambda_action=h["lambda_action"],
            max_steps=a.steps * accum,
            save_steps=h["save_every"] * accum,
            zero_stage=2,
            mixed_precision="bf16",
            use_gradient_checkpointing=h.get("use_gradient_checkpointing", True),
            save_full_states_for_resume=True,
            keep_last_k_ckpts=1,
            output_path=str(out),
            finetune_ckpt_path=None if resume else str(BASE),
            resume_ckpt_path=str(out) if resume else None,
        )
    )
    if not a.check:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    stream = Stream(
        a.task,
        a.ratio,
        horizon=h["horizon"],
        offsets=tuple(range(0, 33, 4)),
        cameras=CAMS,
        rank=rank,
        world=world,
        seed=42,
    )
    stats = stats16to20(stream.stats)
    prompt = format_prompt_for_inference(text)

    def get(i):
        step, micro = divmod(i, accum)
        return convert(stream.batch(step, micro, size), stats, prompt, size)

    if a.check:
        sample = get(0)[0]
        print("WAM data only", sample["action"].shape, sample["video"][0].size, len(sample["video"]))
        return
    from accelerate import Accelerator, DeepSpeedPlugin
    from openwam.train.openwam_trainer import OpenWAMTrainer
    from openwam.train.utils.ckpt_model_loader import copy_ckpt_artifacts
    from openwam.train.utils.seeding import per_step_seed, seed_everything

    out.mkdir(parents=True, exist_ok=True)
    spec = json.dumps(
        dict(
            index=stream.digest,
            episode_counts=stream.episode_counts,
            task=a.task,
            ratio=a.ratio,
            steps=a.steps,
            config=h,
        ),
        sort_keys=True,
    )
    if (out / "run.json").exists() and (out / "run.json").read_text() != spec:
        raise ValueError("run settings differ")
    if resume:
        old = np.load(out / "normalization_stats.npy", allow_pickle=True).item()
        assert all(np.array_equal(v, old[k][n]) for k, d in stats.items() for n, v in d.items())
    ds = DeepSpeedPlugin(
        zero_stage=2,
        gradient_accumulation_steps=accum,
        gradient_clipping=float(cfg.training.max_grad_norm),
    )
    ds.deepspeed_config["train_micro_batch_size_per_gpu"] = size
    acc = Accelerator(mixed_precision="bf16", deepspeed_plugin=ds, gradient_accumulation_steps=accum)
    assert acc.num_processes == world and acc.distributed_type.name == "DEEPSPEED"
    seed_everything(42, rank=rank)
    trainer = OpenWAMTrainer(cfg, accelerator=acc)
    if rank == 0 and not resume:
        atomic(out / "run.json", spec)
    if rank == 0 and not resume and not a.benchmark_steps:
        trainer.architecture.save_assets_for_deployment(str(out), cfg)
        copy_ckpt_artifacts(str(BASE), str(out))
        ckpt.save_config(str(out), cfg)
        np.save(out / "normalization_stats.npy", stats)
    acc.wait_for_everyone()
    opt = trainer.build_optimizer()
    sched = trainer.build_lr_scheduler(opt, a.steps)
    opt, _, sched = trainer.prepare_accelerate(opt, None, sched)
    engine = trainer.architecture
    if acc.unwrap_model(engine)._use_gradient_checkpointing != cfg.training.use_gradient_checkpointing:
        raise RuntimeError("OpenWAM recomputation setting mismatch")
    if (
        engine.train_batch_size() != 256
        or engine.train_micro_batch_size_per_gpu() != size
        or engine.gradient_accumulation_steps() != accum
    ):
        raise RuntimeError("DeepSpeed did not configure the requested global batch")
    start = 0
    if resume:
        meta = ckpt.load_full_state(acc, resume)
        start = int(meta["opt_step"])
        assert start * accum == int(meta["global_step"])
    engine.train()
    history = out / "metrics.jsonl"
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(get, start * accum) if start < a.steps else None
        for step in range(start, stop):
            t0 = time.monotonic()
            sums = torch.zeros(3, device=acc.device)
            for micro in range(accum):
                i = step * accum + micro
                batch = pending.result()
                if i + 1 < stop * accum:
                    pending = pool.submit(get, i + 1)
                torch.manual_seed(per_step_seed(42, rank=rank, step=i))
                with acc.accumulate(engine):
                    assert acc.sync_gradients == (micro == accum - 1)
                    losses = trainer.compute_loss(batch)
                    vals = torch.stack(
                        [losses[k].detach().float() for k in ("total", "video", "action")]
                    )
                    if not torch.isfinite(vals).all():
                        raise FloatingPointError(f"nonfinite loss at microstep {i}")
                    sums += vals
                    acc.backward(losses["total"])
                    if acc.sync_gradients:
                        opt.step()
                        if sched is not None:
                            sched.step()
                        opt.zero_grad()
            total, video, action = acc.reduce(sums / accum, reduction="mean").tolist()
            if a.benchmark_steps:
                torch.cuda.synchronize()
            if rank == 0:
                record = dict(
                    wall_time=time.time(), global_batch=engine.train_batch_size(),
                    optimizer_steps=engine.global_steps, peak_gib=torch.cuda.max_memory_allocated()/2**30,
                    micro_per_gpu=size, accumulate=accum,
                    gradient_checkpointing=cfg.training.use_gradient_checkpointing,
                    step=step + 1,
                    loss=total,
                    video=video,
                    action=action,
                    lr=opt.param_groups[0]["lr"],
                    seconds=time.monotonic() - t0,
                )
                with history.open("a") as log:
                    print(json.dumps(record), file=log)
                if a.benchmark_steps or step == start or (step + 1) % 10 == 0:
                    print(json.dumps(record), flush=True)
            if a.benchmark_steps:
                continue
            if (step + 1) % h["save_every"] == 0 or step + 1 == a.steps:
                staging = out.parent / ("." + out.name + ".wam-staging")
                name = f"accel_state_step_{(step + 1) * accum}"
                ckpt.save_full_state(acc, str(staging), (step + 1) * accum, step + 1, epoch=0)
                if rank == 0:
                    (staging / name).rename(out / name)
                    atomic(out / "READY", name + "\n")
                    ckpt.manage_checkpoints(str(out), keep_last_k=1)
                acc.wait_for_everyone()
    stream.close()
    if a.benchmark_steps:
        acc.wait_for_everyone()
        return
    ckpt.save_weights(acc, engine, str(out), a.steps, final=True)
    acc.wait_for_everyone()
    if rank == 0:
        atomic(out / "DONE", str(a.steps) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=settings()["tasks"], required=True)
    p.add_argument("--ratio", type=int, choices=range(4), required=True)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--benchmark-steps", type=int, help="No checkpoints, count optimizer updates")
    p.add_argument("--micro-batch", type=int, choices=(4, 8))
    p.add_argument("--accumulate", type=int, choices=(4, 8))
    p.add_argument("--gradient-checkpointing", choices=("on", "off"))
    p.add_argument("--check", action="store_true")
    try:
        run(p.parse_args())
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
