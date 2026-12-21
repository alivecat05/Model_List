"""AE-only mode selection and optimizer isolation for shared-weight training."""

import hashlib
import math


def validate_ae_only_fraction(value):
    fraction = float(value)
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("training.ae_only_fraction must be in [0, 1]")
    return fraction


def sample_ae_only(fraction, seed, micro_step):
    """Rank-independent Bernoulli draw, reproducible without advancing any RNG.

    Call for every microbatch. Ranks use the same mode at a given step, while
    modes may differ within one gradient-accumulation window.
    """
    key = f"ae-only:{seed}:{micro_step}".encode()
    draw = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")
    return draw / 2**64 < fraction


def build_ae_only_parameter_groups(architecture, *, action_lr=None, video_lr=None):
    """Keep AE core, AE context, VE and other parameters in separate groups.

    ZeRO flattens parameters inside each group. An inactive whole group can
    therefore be skipped without inspecting slices of a flattened tensor.
    """
    groups = []
    for owner, module in architecture.get_trainable_modules().items():
        active, inactive = [], []
        for name, param in module.named_parameters():
            if not param.requires_grad:
                continue
            is_core = owner == "action_backbone" and not (
                name.startswith("text_embedding.")
                or ".cross_attn." in name
                or ".context_attn_norm." in name
            )
            (active if is_core else inactive).append(param)
        lr = action_lr if owner == "action_backbone" else video_lr if owner == "video_backbone" else None
        for params, participates in ((active, True), (inactive, False)):
            if not params:
                continue
            group = {"params": params, "ae_only_active": participates}
            if lr is not None:
                group["lr"] = lr
            groups.append(group)
    if not any(g["ae_only_active"] for g in groups):
        raise ValueError("AE-only training requires trainable action expert parameters")
    return groups


class AEOnlyOptimizerGate:
    """Skip inactive AdamW groups, including weight decay and momentum updates.

    Plain PyTorch ignores grad=None, but ZeRO-1/2 materializes zero gradients
    for unused groups. Attach hooks to the ORIGINAL torch optimizer, which
    ZeRO still invokes separately for each flattened group. Preserve group
    structure/LRs and restore the gradient buffers after each step. In a mixed
    accumulation window, keep all Joint gradients even if the final microbatch
    is AE-only. Only an entirely AE-only window skips inactive groups.
    """

    def __init__(self, optimizer):
        self.ae_only = False
        self._saved_grads = []
        self._pre_handle = optimizer.register_step_pre_hook(self._before_step)
        self._post_handle = optimizer.register_step_post_hook(self._after_step)

    def record_microbatch(self, ae_only, *, new_window):
        """Record participation BEFORE backward (DeepSpeed steps inside it)."""
        if new_window:
            self.ae_only = True
        self.ae_only = self.ae_only and bool(ae_only)

    def _before_step(self, optimizer, args, kwargs):
        if not self.ae_only:
            return
        for group in optimizer.param_groups:
            if not group["ae_only_active"]:
                for param in group["params"]:
                    self._saved_grads.append((param, param.grad))
                    param.grad = None

    def _after_step(self, optimizer, args, kwargs):
        for param, grad in self._saved_grads:
            param.grad = grad
        self._saved_grads.clear()
