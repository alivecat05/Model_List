"""Three-view StarVLA-style ACT with external normalization and a LeRobot policy."""

import math

import lerobot
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import ACTION, OBS_STATE

from .l0_settings import settings
from .l0_stream import CAMS
from .preprocessing import image_to_float

cfg = settings()
H = cfg["models"]["act"]
if (
    H.get("model") != "act_starvla_v1"
    or H.get("pre_norm") is not True
    or H.get("schedule") != "cosine_with_min_lr"
    or H.get("normalization")
    != {"rgb": "uint8/255", "state": "zscore", "action": "zscore", "std_floor": 0.01}
):
    raise ValueError("Use the Model_List experiment.json with act_starvla_v1 and pre_norm enabled")
KEYS = ["observation.images." + cam for cam in CAMS]
TOTAL = cfg["optimizer_steps"]


def make_policy(device, pretrained=True):
    if lerobot.__version__ != H["lerobot"]:
        raise RuntimeError("ACT requires lerobot==" + H["lerobot"])
    inputs = {k: PolicyFeature(FeatureType.VISUAL, (3, *H["image_hw"])) for k in KEYS}
    inputs[OBS_STATE] = PolicyFeature(FeatureType.STATE, (16,))
    config = ACTConfig(
        device=torch.device(device).type,
        push_to_hub=False,
        input_features=inputs,
        output_features={ACTION: PolicyFeature(FeatureType.ACTION, (16,))},
        n_obs_steps=1,
        chunk_size=H["horizon"],
        n_action_steps=H["horizon"],
        vision_backbone=H["backbone"],
        pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1" if pretrained else None,
        pre_norm=H["pre_norm"],
        n_heads=H["nheads"],
        dim_model=H["hidden_dim"],
        dim_feedforward=H["dim_feedforward"],
        n_encoder_layers=H["enc_layers"],
        n_vae_encoder_layers=H["enc_layers"],
        n_decoder_layers=H["dec_layers"],
        kl_weight=H["kl_weight"],
        optimizer_lr=H["lr"],
        optimizer_lr_backbone=H["lr_backbone"],
        optimizer_weight_decay=H["weight_decay"],
    )
    policy = ACTPolicy(config)
    # 0.4.4 moves normalization outside the policy. Require one owner for each transform.
    if any(hasattr(policy, key) for key in ("normalize_inputs", "normalize_targets", "unnormalize_outputs")):
        raise RuntimeError("Unexpected second normalizer")
    if list(policy.config.image_features) != KEYS:
        raise ValueError("Camera order changed")
    # Keep sampling and the KL exponential in FP32 under autocast.
    policy.model.vae_encoder_latent_output_proj.register_forward_hook(lambda mod, args, y: y.float())
    return policy.to(device)


def optimizer(policy):
    groups = policy.get_optim_params()
    opt = torch.optim.AdamW(
        groups, lr=H["lr"], weight_decay=H["weight_decay"], betas=tuple(H["betas"]), eps=H["eps"]
    )
    if {id(p) for p in opt.param_groups[1]["params"]} != {
        id(p) for p in policy.model.backbone.parameters() if p.requires_grad
    }:
        raise RuntimeError("Unexpected backbone parameter group")
    return opt


def set_lr(opt, update):
    if not 1 <= update <= TOTAL:
        raise ValueError(update)
    w = H["warmup"]
    for peak, group in zip((H["lr"], H["lr_backbone"]), opt.param_groups, strict=True):
        if update <= w:
            group["lr"] = peak * update / w
        else:
            decay = (1 + math.cos(math.pi * (update - w) / (TOTAL - w))) / 2
            group["lr"] = H["min_lr"] + (peak - H["min_lr"]) * decay


def normalize(raw, stats):
    state = (raw["state"] - stats["qpos_mean"]) / stats["qpos_std"]
    if "action" not in raw:
        return state, None
    action = (raw["action"] - stats["action_mean"]) / stats["action_std"]
    return state, action


def prepare(raw, stats, pin=False):
    # Input images are uint8, shaped [B, 1, camera, H, W, 3]. Keep valid segment masks.
    state, action = normalize(raw, stats)
    items = [raw["image"][:, 0], state]
    if action is not None:
        items.extend([action, raw["pad"]])
    xs = [torch.from_numpy(x) for x in items]
    return [t.pin_memory() for t in xs] if pin else xs


def to_device(items, device):
    rgb, state, *targets = (x.to(device, non_blocking=True) for x in items)
    if tuple(rgb.shape[1:]) != (len(KEYS), *H["image_hw"], 3) or state.shape != (len(rgb), 16):
        raise ValueError("Invalid L0 images or state")
    # The backbone processes each camera separately. Pack each NCHW batch contiguously.
    images = image_to_float(rgb.permute(1, 0, 4, 2, 3).contiguous())
    batch = {k: images[i] for i, k in enumerate(KEYS)}
    batch[OBS_STATE] = state
    if targets:
        action, pad = targets
        if (
            action.shape != (len(rgb), H["horizon"], 16)
            or pad.shape != action.shape[:2]
            or pad.dtype != torch.bool
        ):
            raise ValueError("Invalid L0 action chunk or padding mask")
        batch.update({ACTION: action, "action_is_pad": pad})
    return batch


@torch.inference_mode()
def predict(policy, raw, stats):
    device = next(policy.parameters()).device
    batch = to_device(prepare({"image": raw["image"], "state": raw["state"]}, stats), device)
    training = policy.training
    try:
        z = policy.predict_action_chunk(batch).float()
        return z * z.new_tensor(stats["action_std"]) + z.new_tensor(stats["action_mean"])
    finally:
        policy.train(training)


def decoder_norms(policy):
    return torch.stack(
        [
            torch.linalg.vector_norm(
                torch.stack([p.grad.detach().norm() for p in layer.parameters() if p.grad is not None])
            )
            for layer in policy.model.decoder.layers
        ]
    )


class Diagnostics:
    """Collect feature peaks over every camera and microbatch on selected updates."""

    def __init__(self, policy):
        self.enabled = False
        self.projected = []
        self.attention = []
        policy.model.encoder_img_feat_input_proj.register_forward_hook(self._projection)
        policy.model.encoder.layers[0].self_attn.register_forward_pre_hook(self._attention)

    def begin(self, update):
        self.enabled = update == 1 or update % 100 == 0
        self.projected.clear()
        self.attention.clear()

    def _projection(self, module, args, output):
        if self.enabled:
            self.projected.append(output.detach().abs().amax().float())

    def _attention(self, module, args):
        if self.enabled:
            self.attention.append(args[0].detach().abs().amax().float())

    def peaks(self, accumulation):
        if len(self.projected) != len(KEYS) * accumulation or len(self.attention) != accumulation:
            raise RuntimeError("Missing ACT camera or attention inputs")
        return torch.stack([torch.stack(values).max() for values in (self.projected, self.attention)])
