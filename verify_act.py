"""Offline ACT regression check. No GPU, pretrained weights, bucket access or dataset needed."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ace_training import act_starvla as act
from ace_training.l0_small import loss_for, make_act


def sample():
    rng = np.random.default_rng(77)
    stats = {}
    for key in ("action", "qpos"):
        stats[key + "_mean"] = rng.normal(0, 0.1, 16).astype("float32")
        stats[key + "_std"] = rng.uniform(0.01, 0.7, 16).astype("float32")
    raw = {
        "image": rng.integers(0, 256, (2, 1, 3, 240, 320, 3), dtype=np.uint8),
        "state": rng.normal(0, 0.2, (2, 16)).astype("float32"),
        "action": rng.normal(0, 0.2, (2, 30, 16)).astype("float32"),
        "pad": np.zeros((2, 30), dtype=bool),
    }
    raw["pad"][1, -5:] = True
    batch = act.to_device(act.prepare(raw, stats), "cpu")
    assert torch.equal(batch["action_is_pad"], torch.from_numpy(raw["pad"]))
    for i, k in enumerate(act.KEYS):
        image = torch.from_numpy(raw["image"][:, 0, i]).permute(0, 3, 1, 2).float() / 255
        torch.testing.assert_close(batch[k], image, rtol=0, atol=0)
        assert batch[k].is_contiguous()
    for key, name, prefix in [(act.ACTION, "action", "action"), (act.OBS_STATE, "state", "qpos")]:
        np.testing.assert_allclose(
            batch[key].numpy() * stats[prefix + "_std"] + stats[prefix + "_mean"], raw[name], atol=2e-7
        )
    return raw, stats


def step(policy, opt, raw, stats, number):
    policy.train()
    opt.zero_grad(set_to_none=True)
    torch.manual_seed(42 + 8 * (number - 1))
    act.set_lr(opt, number)
    state, action = act.normalize(raw, stats)
    tensors = [torch.from_numpy(x) for x in (raw["image"], state, state[:, None], action, raw["pad"])]
    components = []
    loss = loss_for(policy, True, tensors, components)
    loss.backward()
    norms = act.decoder_norms(policy)
    assert len(norms) == 7 and torch.isfinite(norms).all() and (norms > 0).all()
    assert all(p.grad is not None for p in policy.parameters() if p.requires_grad)
    before = torch.nn.utils.clip_grad_norm_(
        policy.parameters(), act.H["max_grad_norm"], error_if_nonfinite=True
    )
    after = torch.nn.utils.clip_grad_norm_(policy.parameters(), float("inf"), error_if_nonfinite=True)
    assert 0 < after <= act.H["max_grad_norm"] + 1e-5
    l1, kl = components[0]
    np.testing.assert_allclose(float(loss.detach()), l1 + act.H["kl_weight"] * kl, rtol=1e-5)
    opt.step()
    return float(loss.detach()), float(before), norms.tolist()


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    raw, stats = sample()
    policy, opt, ema, config = make_act("cpu", pretrained=False)
    assert ema is None and config["model"] == "act_starvla_v1"
    for n, expected in [
        (act.H["warmup"], [act.H["lr"], act.H["lr_backbone"]]),
        (act.TOTAL, [act.H["min_lr"]] * 2),
    ]:
        act.set_lr(opt, n)
        assert [g["lr"] for g in opt.param_groups] == expected
    check = act.Diagnostics(policy)
    check.begin(1)
    first = step(policy, opt, raw, stats, 1)
    assert torch.isfinite(check.peaks(1)).all()
    print("ACT step 1, loss, gradient norm and decoder gradients", first)
    check.begin(2)
    with tempfile.TemporaryDirectory() as scratch:
        ckpt = Path(scratch) / "step.pt"
        torch.save(
            dict(
                policy=policy.state_dict(),
                optimizer=opt.state_dict(),
                step=1,
                norm_stats={k: torch.as_tensor(v) for k, v in stats.items()},
            ),
            ckpt,
        )
        expected = step(policy, opt, raw, stats, 2)
        pred = act.predict(policy, raw, stats)
        assert pred.shape == (2, 30, 16) and torch.isfinite(pred).all() and policy.training
        del policy, opt, check
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        policy, opt, _, _ = make_act("cpu", pretrained=False)
        policy.load_state_dict(state["policy"], strict=True)
        opt.load_state_dict(state["optimizer"])
        saved = {k: t.numpy() for k, t in state["norm_stats"].items()}
        del state
        assert step(policy, opt, raw, saved, 2) == expected
        torch.testing.assert_close(act.predict(policy, raw, saved), pred, rtol=0, atol=0)
    # Amplify only the image projection; the first self-attention must see normalized tokens.
    hook = policy.model.encoder_img_feat_input_proj.register_forward_hook(lambda m, i, y: y * 3000)
    check = act.Diagnostics(policy)
    check.begin(1)
    try:
        assert torch.isfinite(act.predict(policy, raw, saved)).all()
        projection, attention = check.peaks(1)
        assert projection > 100 and attention < 30
    finally:
        hook.remove()
    print("PASS ACT normalization, 7 decoder layers, clipping, BF16 resume, inference and Pre-LN")


if __name__ == "__main__":
    main()
