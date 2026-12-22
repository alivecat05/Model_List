"""ACT and Diffusion Policy, one independent experiment per eight-GPU node."""

import argparse
import sys
import time
import json
import math
import copy
import random
import pickle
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


def make_dp(data, architecture="unet"):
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
    if architecture == "transformer":
        from .dp_transformer import ImageTransformer
        config = dict(shape_meta=meta, horizon=h["horizon"], n_obs_steps=h["obs"],
                      architecture=architecture, layers=8, heads=4, width=256,
                      num_train_timesteps=h["diffusion_steps"])
        model = ImageTransformer(enc, noise, config)
    else:
        model = DiffusionUnetImagePolicy(noise_scheduler=noise, obs_encoder=enc, **config)
    norm = LinearNormalizer()
    norm.fit({"qpos": data.s[data.valid], "action": data.a[data.valid]}, mode="limits")
    for k in CAMS:
        norm[k] = SingleFieldLinearNormalizer.create_identity()
    model.set_normalizer(norm)
    model.cuda()
    ema = EMAModel(copy.deepcopy(model), power=h["ema_power"])
    optimizer = model.optimizer(h) if architecture == "transformer" else torch.optim.AdamW(
        model.parameters(), lr=h["lr"], betas=(0.95, 0.999), weight_decay=h["weight_decay"]
    )
    return model, optimizer, ema, config


def make_act(device, pretrained=True):
    # Keep the LeRobot dependency out of the diffusion policy environment.
    from . import act_starvla as act

    policy = act.make_policy(device, pretrained=pretrained)
    return policy, act.optimizer(policy), None, dict(act.H)


def atomic(path, text):
    tmp = path.with_suffix(".partial")
    tmp.write_text(text)
    tmp.replace(path)


def parallel(model, act, device):
    # Only DP has unused module marker parameters.
    return torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[device],
        output_device=device,
        find_unused_parameters=not act,
        broadcast_buffers=False,
    )


def loss_for(net, act, b, parts=None):
    rgb, q, qs, action, pad = b
    if act:
        from .act_starvla import to_device

        batch = to_device([rgb[:, 0], q, action, pad], rgb.device)
        with torch.autocast(rgb.device.type, dtype=torch.bfloat16):
            loss, detail = net(batch)
        if parts is not None:
            parts.append([detail["l1_loss"], detail["kld_loss"]])
        return loss
    images = rgb.permute(0, 1, 2, 5, 3, 4).float().div_(255.0)
    with torch.autocast("cuda", dtype=torch.bfloat16):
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
        make_act(torch.device("cuda", local_rank)) if act else make_dp(SimpleNamespace(s=d, a=d, valid=np.arange(2)), args.architecture)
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
        if act:
            from .act_starvla import decoder_norms

            if not (decoder_norms(model) > 0).all():
                raise RuntimeError("Inactive ACT decoder layer")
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


def audit_digest(tensors):
    """Hash exact tensor bytes once during warmup, never write model tensors."""
    import hashlib
    digest = hashlib.sha256()
    for t in tensors:
        if t is not None:
            digest.update(str((t.dtype, tuple(t.shape))).encode())
            digest.update(t.detach().contiguous().cpu().numpy().tobytes())
        else:
            digest.update(b"none")
    return digest.hexdigest()


def run(args, rank, local_rank, world):
    act = args.model == "act"
    h = settings()["models"][args.model]
    bs = h["micro_per_gpu"] * h["accumulate"]  # samples per rank and optimizer update
    if args.check_ddp:
        return check_ddp(args, rank, local_rank, bs)
    out = args.output
    if args.audit_update and not args.benchmark:
        raise ValueError("Update audit requires a benchmark")
    if args.benchmark and any((out / key).exists() for key in ("last.pt", "DONE", "metrics.jsonl")):
        raise ValueError("Benchmark runs must use a fresh scratch directory")
    stop_step = args.benchmark_steps if args.benchmark_steps is not None else args.steps
    if not 1 <= stop_step <= args.steps <= 30000 or (args.benchmark_steps is not None and not args.benchmark):
        raise ValueError("Invalid benchmark length")
    micro = args.micro_batch if args.micro_batch is not None else h["micro_per_gpu"]
    accum = args.accumulate if args.accumulate is not None else bs // micro
    if world * micro * accum != 256 or (act and args.architecture != "unet"):
        raise ValueError("Expected 8 GPUs x micro-batch x accumulation = 256, transformer requires DP")
    fast = (args.input_pipeline or ("baseline" if act else "prefetch")) == "prefetch"
    out.mkdir(parents=True, exist_ok=True)
    data = Stream(
        args.task,
        args.ratio,
        h["horizon"],
        offsets=(0,) if act else tuple(range(h["obs"])),
        rank=rank,
        world=world,
        prefetch_groups=args.prefetch_groups if fast else 6,
        parallel_views=fast,
        decode_workers=args.decode_workers,
    )
    if act:
        from . import act_starvla

        model, opt, ema, config = make_act(torch.device("cuda", local_rank), pretrained=not (out / "last.pt").exists())
        diagnostics = act_starvla.Diagnostics(model)
    else:
        model, opt, ema, config = make_dp(data, args.architecture)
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
        micro_per_gpu=micro,
        accumulation=accum,
        episodes=data.ids,
        source_order=["robot", "human"],
        fps=30,
        action="xyz xyzw gripper_m x 2",
        image_size=[240, 320],
        precision="bf16",
    )
    if args.max_grad_norm is not None and not act:
        raise ValueError("Only ACT accepts --max-grad-norm")
    limit = float("inf")
    if act:
        limit = args.max_grad_norm if args.max_grad_norm is not None else h["max_grad_norm"]
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("Expected a positive finite ACT gradient limit")
        config.update(max_grad_norm=limit, micro_per_gpu=micro, accumulate=accum)
        spec.update(implementation=h["model"], max_grad_norm=limit, clip_after=0, views=list(CAMS))
    meta = out / "run.json"
    ck = out / "last.pt"
    log = out / "metrics.jsonl"
    if meta.exists() and json.loads(meta.read_text()) != spec:
        raise ValueError("resume config mismatch")
    step = 0
    if ck.exists():
        if act:
            saved = torch.load(ck, map_location="cpu", weights_only=True)
            if any(not torch.equal(torch.as_tensor(value), saved["norm_stats"][key]) for key, value in stats.items()):
                raise ValueError("ACT normalization statistics changed since the last checkpoint")
        else:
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
            if args.architecture == "unet":
                opt.param_groups[0]["params"] = list(model.parameters())
            else:
                opt = model.optimizer(h)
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
            "micro_per_gpu",
            micro,
            "accumulate",
            accum,
            "workers",
            args.decode_workers if fast else "baseline",
            "global",
            world * bs,
            flush=True,
        )
    net = parallel(model, act, local_rank)
    net.train()

    copy_stream = torch.cuda.Stream(device=local_rank) if fast else None

    def get(st):
        torch.cuda.set_device(local_rank)
        if fast:
            # Assemble RGB directly in page-locked storage. The copy stream
            # transfers the next batch during the current backward pass.
            rgb = torch.empty((bs, len(data.offsets), len(CAMS), 240, 320, 3),
                              dtype=torch.uint8, pin_memory=True)
            b = data.batch(st, 0, bs, image_out=rgb.numpy())
        else:
            b = data.batch(st, 0, bs)
        if act:
            b["state"], b["action"] = act_starvla.normalize(b, stats)
        if fast:
            host = [rgb] + [torch.from_numpy(b[k]).pin_memory() for k in ("state", "states", "action", "pad")]
            with torch.cuda.stream(copy_stream):
                device = [t.to(local_rank, non_blocking=True) for t in host]
                ready = copy_stream.record_event()
            return int((b["domain"] == 0).sum()), device, ready
        return int((b["domain"] == 0).sum()), [
            torch.from_numpy(b[k]).pin_memory() for k in ("image", "state", "states", "action", "pad")
        ], None

    with ThreadPoolExecutor(1) as ex, log.open("a", buffering=1) if rank == 0 else nullcontext() as f:
        pending = ex.submit(get, step) if step < stop_step else None
        while step < stop_step:
            begin = time.monotonic()
            nr, b, ready = pending.result()
            if ready is not None:
                current = torch.cuda.current_stream()
                current.wait_event(ready)
                for tensor in b:
                    tensor.record_stream(current)
            if step + 1 < stop_step:
                pending = ex.submit(get, step + 1)
            wait = time.monotonic() - begin
            if act:
                act_starvla.set_lr(opt, step + 1)
                diagnostics.begin(step + 1)
            else:
                warm = h["warmup"]
                factor = (
                    (step + 1) / warm
                    if step < warm
                    else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(args.steps - warm, 1)))
                )
                for group in opt.param_groups:
                    group["lr"] = factor * h["lr"]
            # Per-rank noise/dropout can be reproduced at the same update after a resume.
            torch.manual_seed(42 + world * step + rank)
            opt.zero_grad(set_to_none=True)
            if ready is None:
                b = [v.cuda(non_blocking=True) for v in b]
            audit = args.audit_update and step == 0
            if audit:
                hashes = [None] * world
                dist.all_gather_object(hashes, audit_digest(b))
                if rank == 0:
                    fingerprints = dict(inputs_by_rank=hashes, initial=audit_digest(model.parameters()))
            loss = 0
            parts = [] if act else None
            for part in range(accum):
                sl = slice(part * micro, (part + 1) * micro)
                with net.no_sync() if part + 1 < accum else nullcontext():
                    part_loss = loss_for(net, act, [v[sl] for v in b], parts) / accum
                    part_loss.backward()
                    loss = loss + part_loss.detach().float()
            value, robot = totals(loss, nr, len(b[0]), step, args.ratio)
            if act:
                components = loss.new_tensor(parts).mean(0)
                dist.all_reduce(components)
                components.div_(world)
                if diagnostics.enabled:
                    maxima = diagnostics.peaks(accum)
                    dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
                    norms = act_starvla.decoder_norms(model)
                    if not torch.isfinite(maxima).all() or not (norms > 0).all():
                        raise RuntimeError(f"Invalid ACT features or decoder gradients at update {step+1}")
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), limit,
                error_if_nonfinite=True
            )
            if norm == 0:
                raise RuntimeError("zero gradient")
            if audit and rank == 0:
                fingerprints["gradients"] = audit_digest(p.grad for p in model.parameters())
            opt.step()
            if ema:
                ema.step(model)
            if audit:
                if rank == 0:
                    fingerprints["updated"] = audit_digest(model.parameters())
                    if ema:
                        fingerprints["ema"] = audit_digest(ema.averaged_model.parameters())
                    atomic(out / "first_update.json", json.dumps(fingerprints, indent=2))
                dist.barrier()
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
                    micro_per_gpu=micro,
                    accumulate=accum,
                    robot=robot,
                    human=256 - robot,
                    lr=opt.param_groups[0]["lr"],
                    wall_time=time.time(),
                    seconds=round(seconds, 4),
                    wait=round(stall, 4),
                    peak_gb=round(peak, 2),
                )
                if act:
                    record.update(l1=float(components[0]), kl=float(components[1]),
                                  lr_backbone=opt.param_groups[1]["lr"], grad_clipped=float(norm) > limit)
                    if diagnostics.enabled:
                        record.update(projected_abs_max=float(maxima[0]), attention_input_abs_max=float(maxima[1]),
                                      decoder_grad_norms=norms.tolist())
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
                        norm_stats={k: torch.as_tensor(v) for k,v in stats.items()} if act else stats,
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
    data.close()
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
        torch.backends.cuda.matmul.allow_tf32 = args.model != "act"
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
    p.add_argument("--max-grad-norm", type=float)
    p.add_argument("--audit-update", action="store_true")
    p.add_argument("--benchmark-steps", type=int)
    p.add_argument("--architecture", choices=("unet", "transformer"), default="unet")
    p.add_argument("--micro-batch", type=int, choices=(16, 32))
    p.add_argument("--accumulate", type=int, choices=(1, 2))
    p.add_argument("--input-pipeline", choices=("baseline", "prefetch"))
    p.add_argument("--workers", "--decode-workers", dest="decode_workers", type=int, default=6)
    p.add_argument("--prefetch-groups", type=int, default=6)
    p.add_argument("--check-ddp", action="store_true")
    p.add_argument("--benchmark", action="store_true", help="Only write benchmark metrics and metadata")
    p.add_argument("--local-rank", "--local_rank", type=int)
    main(p.parse_args())
