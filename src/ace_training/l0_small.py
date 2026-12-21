"""ACT and Diffusion Policy, one independent experiment per eight-GPU node."""

import argparse, sys, time, json, math, copy, random, pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import os
from contextlib import nullcontext
import torch.distributed as dist
from .l0_settings import settings, verify_world
from .l0_stream import Stream, CAMS, quota

ROOT = Path(__file__).resolve().parents[2] / "models"


def make_dp(data):
    h = settings()["models"]["dp"]
    sys.path.insert(0, str(ROOT / "diffusion_policy"))
    from diffusion_policy.model.vision.model_getter import get_resnet
    from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
    from diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
    from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy
    from diffusion_policy.model.diffusion.ema_model import EMAModel
    from diffusers.schedulers.scheduling_ddim import DDIMScheduler

    obs = {k: dict(type="rgb", shape=[3, 240, 320]) for k in CAMS}
    obs["qpos"] = dict(type="low_dim", shape=[16])
    meta = dict(obs=obs, action=dict(shape=[16]))
    config = dict(
        shape_meta=meta,
        horizon=h["horizon"],
        n_action_steps=h["action_steps"],
        n_obs_steps=h["obs"],
        num_inference_steps=h["diffusion_steps"],
        obs_as_global_cond=True,
        diffusion_step_embed_dim=128,
        down_dims=h["down_dims"],
        kernel_size=5,
        n_groups=8,
        cond_predict_scale=True,
    )
    enc = MultiImageObsEncoder(meta, get_resnet(h["backbone"]), use_group_norm=True, imagenet_norm=True)
    noise = DDIMScheduler(
        num_train_timesteps=h["diffusion_steps"],
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
        set_alpha_to_one=True,
        steps_offset=0,
        prediction_type="epsilon",
    )
    model = DiffusionUnetImagePolicy(noise_scheduler=noise, obs_encoder=enc, **config)
    norm = LinearNormalizer()
    norm.fit({"qpos": data.s[data.valid], "action": data.a[data.valid]}, mode="limits")
    for k in CAMS:
        norm[k] = SingleFieldLinearNormalizer.create_identity()
    model.set_normalizer(norm)
    model.cuda()
    ema = EMAModel(copy.deepcopy(model), power=h["ema_power"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=h["lr"], betas=(0.95, 0.999), weight_decay=h["weight_decay"]
    )
    return model, optimizer, ema, config


def make_act(out):
    sys.path.insert(0, str(ROOT / "act"))
    from policy import ACTPolicy

    h = settings()["models"]["act"]
    config = {
        k: h[k]
        for k in [
            "lr",
            "lr_backbone",
            "weight_decay",
            "kl_weight",
            "hidden_dim",
            "dim_feedforward",
            "enc_layers",
            "dec_layers",
            "nheads",
            "backbone",
        ]
    }
    config.update(num_queries=h["horizon"], camera_names=list(CAMS), state_dim=16)
    model = ACTPolicy(
        config,
        argv=[
            "--ckpt_dir",
            str(out),
            "--policy_class",
            "ACT",
            "--task_name",
            "piperx_l0",
            "--seed",
            "42",
            "--num_epochs",
            "1",
        ],
    )
    return model, model.configure_optimizers(), None, config


def atomic(path, text):
    tmp = path.with_suffix(".partial")
    tmp.write_text(text)
    tmp.replace(path)


def parallel(model, act, device):
    # ACT has an unused padding head, DP has unused module marker parameters.
    return torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[device],
        output_device=device,
        find_unused_parameters=True,
        broadcast_buffers=False,
    )


def loss_for(net, act, b):
    rgb, q, qs, action, pad = b
    images = rgb.permute(0, 1, 2, 5, 3, 4).float().div_(255.0)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if act:
            return net(q, images[:, 0], action, pad)["loss"]
        obs = {cam: images[:, :, i] for i, cam in enumerate(CAMS)}
        obs["qpos"] = qs
        return net({"obs": obs, "action": action})


def totals(loss, nr, count, step, ratio):
    metric = torch.stack(
        (
            loss.detach().float(),
            loss.new_tensor(float(nr), dtype=torch.float32),
            loss.new_tensor(float(count), dtype=torch.float32),
        )
    )
    dist.all_reduce(metric)
    value, robot, batch = metric.tolist()
    if int(batch) != 256 or int(robot) != quota(step, ratio) or not math.isfinite(value):
        raise RuntimeError(f"invalid reduced batch: {metric}")
    return value / dist.get_world_size(), int(robot)


def check_ddp(args, rank, local_rank, bs):
    # Two reductions with different synthetic data on every rank. Never step an optimizer.
    from types import SimpleNamespace

    d = np.stack([-np.ones(16, np.float32), np.ones(16, np.float32)])
    act = args.model == "act"
    model, _, _, _ = (
        make_act(args.output) if act else make_dp(SimpleNamespace(s=d, a=d, valid=np.arange(2)))
    )
    net = parallel(model, act, local_rank)
    torch.manual_seed(42 + rank)
    nobs = 1 if act else 2
    horizon = 30 if act else 32
    for step in range(2):
        net.zero_grad(set_to_none=True)
        b = [
            torch.randint(256, (bs, nobs, 3, 240, 320, 3), dtype=torch.uint8, device="cuda"),
            torch.randn(bs, 16, device="cuda"),
            torch.randn(bs, nobs, 16, device="cuda"),
            torch.randn(bs, horizon, 16, device="cuda"),
            torch.zeros(bs, horizon, dtype=torch.bool, device="cuda"),
        ]
        loss = loss_for(net, act, b)
        loss.backward()
        gs = [p.grad.detach() for p in model.parameters() if p.grad is not None]
        if not gs:
            raise RuntimeError("no gradients")
        # Exact per-tensor equality against rank zero without storing a second model.
        same = torch.ones((), device="cuda", dtype=torch.bool)
        for g in gs:
            reference = g.contiguous().clone()
            dist.broadcast(reference, 0)
            same.logical_and_(torch.isfinite(g).all() & (g == reference).all())
        norm = torch.stack([g.float().norm() for g in gs]).norm()
        status = (same & (norm > 0) & torch.isfinite(norm)).int()
        dist.all_reduce(status)
        if int(status) != 8:
            raise RuntimeError("gradient mismatch")
        robot = len(range(rank, quota(step, args.ratio), 8))
        val, n = totals(loss, robot, len(b[0]), step, args.ratio)
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        model=args.model,
                        test="synthetic DDP",
                        pass_index=step + 1,
                        world_size=8,
                        per_rank=bs,
                        global_batch=8 * bs,
                        robot=n,
                        human=256 - n,
                        grad_tensors=len(gs),
                        all_gradients_equal=True,
                        optimizer_steps=0,
                        peak_GB=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                    )
                ),
                flush=True,
            )


def run(args, rank, local_rank, world):
    act = args.model == "act"
    h = settings()["models"][args.model]
    bs = h["micro_per_gpu"]
    if args.check_ddp:
        return check_ddp(args, rank, local_rank, bs)
    out = args.output
    if args.benchmark:
        bench = ROOT.parent / "runs/benchmarks"
        if bench not in out.resolve().parents or (out / "last.pt").exists():
            raise ValueError("Benchmark runs must use a separate scratch directory")
    out.mkdir(parents=True, exist_ok=True)
    data = Stream(
        args.task,
        args.ratio,
        h["horizon"],
        offsets=(0,) if act else tuple(range(h["obs"])),
        rank=rank,
        world=world,
        prefetch_groups=6,
    )
    model, opt, ema, config = make_act(out) if act else make_dp(data)
    stats = {
        k.replace("state_", "qpos_"): v for k, v in data.stats.items() if k.endswith(("_mean", "_std"))
    }
    spec = dict(
        task=args.task,
        model=args.model,
        ratio=args.ratio,
        seed=42,
        steps=args.steps,
        index_sha256=data.digest,
        robot_episodes=data.episode_counts[0],
        human_episodes=data.episode_counts[1],
        policy_config=config,
        global_batch=256,
        world_size=world,
        micro_per_gpu=bs,
        accumulation=h["accumulate"],
        episodes=data.ids,
        source_order=["robot", "human"],
        fps=30,
        action="xyz xyzw gripper_m x 2",
        image_size=[240, 320],
        precision="bf16",
    )
    meta = out / "run.json"
    ck = out / "last.pt"
    log = out / "metrics.jsonl"
    if meta.exists() and json.loads(meta.read_text()) != spec:
        raise ValueError("resume config mismatch")
    step = 0
    if ck.exists():
        saved = torch.load(ck, map_location="cpu")
        if saved["spec"] != spec:
            raise ValueError("checkpoint config mismatch")
        model.load_state_dict(saved["policy"])
        if ema:
            # DP's normalizer rebuilds its frozen ParameterDict on the checkpoint
            # device. Move both copies back to this rank and refresh AdamW's refs.
            model.cuda(local_rank)
            ema.averaged_model.load_state_dict(saved["ema"])
            ema.averaged_model.cuda(local_rank)
            opt.param_groups[0]["params"] = list(model.parameters())
        opt.load_state_dict(saved["optimizer"])
        step = int(saved["step"])
        if ema:
            ema.optimization_step = step
        del saved
    if rank == 0:
        atomic(meta, json.dumps(spec, ensure_ascii=False, indent=1))
        if act and not args.benchmark:
            with (out / "dataset_stats.pkl").open("wb") as f:
                pickle.dump(stats, f)
        if log.exists():
            lines = []
            for line in log.read_text().splitlines():
                try:
                    if json.loads(line)["step"] <= step:
                        lines.append(line + "\n")
                except ValueError:
                    pass
            atomic(log, "".join(lines))
        print(
            "start",
            args.model,
            args.task,
            args.ratio,
            "step",
            step,
            "gpus",
            world,
            "per_gpu",
            bs,
            "global",
            world * bs,
            flush=True,
        )
    net = parallel(model, act, local_rank)
    net.train()

    def get(st):
        torch.cuda.set_device(local_rank)
        b = data.batch(st, 0, bs)
        if act:
            b["action"] = (b["action"] - stats["action_mean"]) / stats["action_std"]
            b["state"] = (b["state"] - stats["qpos_mean"]) / stats["qpos_std"]
        return int((b["domain"] == 0).sum()), [
            torch.from_numpy(b[k]).pin_memory() for k in ("image", "state", "states", "action", "pad")
        ]

    with ThreadPoolExecutor(1) as ex, log.open("a", buffering=1) if rank == 0 else nullcontext() as f:
        pending = ex.submit(get, step) if step < args.steps else None
        while step < args.steps:
            begin = time.monotonic()
            nr, b = pending.result()
            if step + 1 < args.steps:
                pending = ex.submit(get, step + 1)
            wait = time.monotonic() - begin
            if not act:
                warm = h["warmup"]
                factor = (
                    (step + 1) / warm
                    if step < warm
                    else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(args.steps - warm, 1)))
                )
                opt.param_groups[0]["lr"] = factor * h["lr"]
            # Per-rank noise/dropout can be reproduced at the same update after a resume.
            torch.manual_seed(42 + world * step + rank)
            opt.zero_grad(set_to_none=True)
            loss = loss_for(net, act, [v.cuda(non_blocking=True) for v in b])
            loss.backward()
            value, robot = totals(loss, nr, len(b[0]), step, args.ratio)
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float("inf"), error_if_nonfinite=True
            )
            if norm == 0:
                raise RuntimeError("zero gradient")
            opt.step()
            if ema:
                ema.step(model)
            step += 1
            torch.cuda.synchronize()
            elapsed = torch.tensor(
                [time.monotonic() - begin, wait, torch.cuda.max_memory_allocated() / 1e9], device="cuda"
            )
            dist.reduce(elapsed, dst=0, op=dist.ReduceOp.MAX)
            if rank == 0:
                seconds, stall, peak = elapsed.tolist()
                record = dict(
                    step=step,
                    loss=value,
                    grad_norm=float(norm),
                    global_batch=256,
                    world_size=world,
                    per_gpu=bs,
                    robot=robot,
                    human=256 - robot,
                    lr=opt.param_groups[0]["lr"],
                    wall_time=time.time(),
                    seconds=round(seconds, 4),
                    wait=round(stall, 4),
                    peak_gb=round(peak, 2),
                )
                print(json.dumps(record), file=f)
                if step <= 3 or step % 20 == 0:
                    print(json.dumps(record), flush=True)
            if args.benchmark:
                # All ranks leave at the same step. Never publish READY, DONE or weights.
                if step % 10 == 0:
                    stop = torch.tensor(int(rank == 0 and (out / "STOP").exists()), device="cuda")
                    dist.broadcast(stop, src=0)
                    if stop.item():
                        break
                continue
            if step % h["save_every"] == 0 or step == args.steps or step == 100:
                if rank == 0:
                    payload = dict(
                        step=step,
                        spec=spec,
                        policy=model.state_dict(),
                        optimizer=opt.state_dict(),
                        world_size=world,
                        global_batch_size=256,
                        policy_config=config,
                        norm_stats=stats,
                        image_size=[240, 320],
                    )
                    if ema:
                        payload["ema"] = ema.averaged_model.state_dict()
                    torch.save(payload, out / "last.partial")
                    (out / "last.partial").replace(ck)
                    atomic(out / "READY", "last.pt\n")
                    if step == args.steps:
                        torch.save(payload.get("ema", payload["policy"]), out / "policy_latest.ckpt")
                dist.barrier()
    if rank == 0 and not args.benchmark:
        atomic(out / "DONE", str(step) + "\n")


def main(args):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    verify_world(args.model, world)
    local_rank = int(os.environ["LOCAL_RANK"])
    if torch.cuda.device_count() != 8 or int(os.environ.get("LOCAL_WORLD_SIZE", world)) != 8:
        raise RuntimeError("Expected one host with eight visible CUDA devices")
    torch.set_num_threads(2)
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    try:
        verify_world(args.model, dist.get_world_size())
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)
        run(args, dist.get_rank(), local_rank, world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["act", "dp"], required=True)
    p.add_argument("--task", choices=["dish", "toy", "dental", "tissue"], required=True)
    p.add_argument("--ratio", type=int, choices=range(4), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--check-ddp", action="store_true")
    p.add_argument("--benchmark", action="store_true", help="Only write benchmark metrics and metadata")
    p.add_argument("--local-rank", "--local_rank", type=int)
    main(p.parse_args())
