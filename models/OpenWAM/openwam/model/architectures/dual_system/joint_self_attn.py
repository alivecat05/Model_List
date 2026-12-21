# Modified for the ACE training integration. See SOURCES.json in the repository root.
"""DualSystem joint self-attention architecture.

True joint attention (MMDiT / FastWAM MoT style): at every transformer
layer, the video and action backbones each compute Q/K/V independently
through ``pre_attn_at_layer``; :class:`DualSystemMoTDriver` concatenates the
two modalities, runs a single mixed self-attention, splits the result,
and feeds each slice back through ``post_attn_at_layer``.

The driver lives on ``self._mot_driver`` as a plain Python object with
no parameters; ``forward`` delegates the per-layer loop to it.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional, Tuple

import torch
from torch import Tensor

from openwam.model.action_backbone.separate_action_dit import ActionDiT
from openwam.model.architectures.base import BaseWAMArchitecture, _combine_cfg_mode
from openwam.model.architectures.dual_system.mot_driver import DualSystemMoTDriver
from openwam.model.architectures.registry import register_architecture
from openwam.model.architectures.utils.common import resolve_bridge_layers
from openwam.model.architectures.utils.mask_modes import ACTION_SEES_VIDEO
from openwam.model.compile_options import (
    compile_enabled,
    section_enabled,
    self_attn_compile_cfg,
    torch_compile_kwargs,
)

logger = logging.getLogger(__name__)


@register_architecture(
    "dual_system_self_attn",
    status="supported",
    note="DualSystem joint self-attention: MoT-style mixed attention at every layer.",
    framework="dual_system",
    variant="joint_self_attn",
)
class DualSystemSelfAttnArchitecture(BaseWAMArchitecture):
    """DualSystem with true joint self-attention (FastWAM MoT pattern)."""

    def __init__(self, cfg=None):
        super().__init__(cfg)
        self._mot_driver: DualSystemMoTDriver | None = None
        self._mot_driver_kwargs: dict = {}
        self._compiled_mot_run_joint_loop: Optional[Callable[..., Tuple[object, object]]] = None
        if cfg is None:
            return
        if self.video_backbone is not None:
            cfg = dict(cfg) if isinstance(cfg, dict) else {k: v for k, v in cfg.items()}
            cfg.setdefault("num_dit_layers", self.video_backbone.num_layers)
            cfg.setdefault("video_dim", self.video_backbone.dim)
            cfg.setdefault("num_heads", self.video_backbone.num_heads)
            cfg.setdefault("attn_head_dim", self.video_backbone.head_dim)
        bl = resolve_bridge_layers(cfg)
        video_dim = self._resolve_video_dim(cfg)
        # Default the action-side raw context width to the loaded backbone's
        # text_dim (Wan T5-XXL=4096, Cosmos-Predict2.5=1024); explicit cfg/CLI
        # still wins. Falls back to 4096 when the backbone doesn't expose it.
        _vb_text_dim = getattr(self.video_backbone, "text_dim", None)
        text_dim = int(self._cfg_get(cfg, "text_dim", _vb_text_dim or 4096))
        self._init_proprio_context(cfg, text_dim=text_dim)

        # FastWAM-Joint compat: action residual hidden_dim may differ from
        # video_dim. The MoT driver only requires num_heads / attn_head_dim
        # parity (validated at DualSystemMoTDriver.__init__).
        action_dim_hidden = int(cfg.get("dim", 1024))
        num_heads = int(cfg.get("num_heads", 24))
        attn_head_dim = int(cfg.get("attn_head_dim", video_dim // num_heads))

        self.action_backbone = ActionDiT(
            action_dim=int(cfg.get("action_dim", 20)),
            dim=action_dim_hidden,
            ffn_dim=int(cfg.get("ffn_dim", 4 * action_dim_hidden)),
            num_heads=num_heads,
            num_layers=len(bl),
            video_dim=video_dim,
            bridge_layers=bl,
            variant="joint_self_attn",
            attn_head_dim=attn_head_dim,
            text_dim=text_dim,
            shift_action=cfg.get("shift_action"),
        )

        # MoT driver is built once both backbones are available. The video
        # backbone is normally constructed in ``BaseWAMArchitecture._init_video_backbone``
        # (already done by ``super().__init__``), so we can build the driver
        # right here. Tests that swap in a mock video backbone after init call
        # :meth:`build_mot_driver` directly.
        self._mot_driver_kwargs = {
            "mot_checkpoint_mixed_attn": bool(cfg.get("mot_checkpoint_mixed_attn", True)),
            "attention_mask_mode": str(cfg.get("attention_mask_mode", ACTION_SEES_VIDEO)),
            "video_attention_mask_mode": str(cfg.get("video_attention_mask_mode", "first_frame_causal")),
        }
        if self.video_backbone is not None:
            self.build_mot_driver()

    def build_mot_driver(self) -> DualSystemMoTDriver:
        """Construct the :class:`DualSystemMoTDriver` from the current backbones.

        Re-callable; raises if either backbone is missing. Tests that swap in
        a mock video backbone after ``__init__`` should call this method to
        wire up the driver afterwards.
        """
        if self.video_backbone is None:
            raise RuntimeError(
                "DualSystemSelfAttnArchitecture.build_mot_driver: video_backbone is not "
                "set. Construct the architecture with a video_backbone config or attach "
                "one before calling this method."
            )
        if self.action_backbone is None:
            raise RuntimeError(
                "DualSystemSelfAttnArchitecture.build_mot_driver: action_backbone is not "
                "set. Architecture must be built from a non-None cfg."
            )

        self._mot_driver = DualSystemMoTDriver(
            self.video_backbone,
            self.action_backbone,
            **self._mot_driver_kwargs,
        )
        return self._mot_driver

    @property
    def mot_driver(self) -> DualSystemMoTDriver | None:
        """The MoT joint-attention driver (None if the architecture wasn't fully built)."""
        return self._mot_driver

    def apply_compile_optimizations(self, compile_cfg) -> None:
        """Compile the eval-time MoT joint loop when requested."""

        super().apply_compile_optimizations(compile_cfg)
        self._compiled_mot_run_joint_loop = None
        if not compile_enabled(compile_cfg, default=False, strict=True):
            return

        section = self_attn_compile_cfg(compile_cfg)
        if not section_enabled(section, default=True):
            logger.info("dual self-attn MoT compile disabled by config; running eager.")
            return
        if self.video_backbone is None or self.action_backbone is None:
            logger.warning("dual self-attn MoT compile requested before backbones are ready; running eager.")
            return

        driver = self._mot_driver or self.build_mot_driver()

        def _run_joint_loop(vstate, astate):
            return driver.run_joint_loop(
                vstate,
                astate,
                use_gradient_checkpointing=False,
                use_gradient_checkpointing_offload=False,
            )

        kwargs = torch_compile_kwargs(section, default_mode="reduce-overhead")
        try:
            self._compiled_mot_run_joint_loop = torch.compile(_run_joint_loop, **kwargs)
        except Exception as exc:  # pragma: no cover - defensive setup fallback
            self._compiled_mot_run_joint_loop = None
            logger.warning("dual self-attn MoT torch.compile setup failed; running eager: %s", exc)
            return
        logger.info("Enabled dual self-attn MoT compile with torch.compile kwargs=%s", kwargs)

    @torch.no_grad()
    def prepare_inputs(self, batch):
        """Keep only state conditioning while retaining the full joint task."""
        samples = [batch] if isinstance(batch, dict) else batch
        normalized = []
        for sample in samples:
            if sample.get("state_only", False):
                if not self._use_proprioception_context:
                    raise ValueError("state_only requires use_proprioception=True")
                if sample.get("proprio") is None or sample.get("action") is None:
                    raise ValueError("state_only requires state and action targets")
                if sample.get("proprio_mask") is not None and not torch.as_tensor(sample["proprio_mask"]).any():
                    raise ValueError("state_only requires a valid state token")
                # Code 3 uses empty text + zero encoded image conditions and
                # preserves state, video/action targets, and both loss terms.
                sample = {**sample, "state_only": False, "condition_dropout_code": 3}
            normalized.append(sample)
        return super().prepare_inputs(normalized)

    def forward(
        self,
        noisy_actions: Optional[Tensor],
        action_timestep: Optional[Tensor],
        *,
        proprio: Optional[Tensor] = None,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
        ae_only: bool = False,
        **pipeline_inputs,
    ) -> Tuple[Optional[Tensor], Optional[Tensor]]:
        if ae_only:
            if proprio is not None or pipeline_inputs:
                raise ValueError("AE-only forward accepts only noisy actions and action timestep")
            return None, self.forward_action_only(
                noisy_actions, action_timestep,
                use_gradient_checkpointing=use_gradient_checkpointing,
                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            )
        vb = self.video_backbone
        ab = self.action_backbone
        if vb is None:
            raise RuntimeError(
                "video_backbone is None — pass pipe= to build_architecture or "
                "architecture.__init__ to enable forward()."
            )

        pipeline_inputs = self._append_proprio_context_token(dict(pipeline_inputs), proprio)
        action_context = pipeline_inputs.get("context")
        action_context_mask = pipeline_inputs.get("context_mask")
        if action_context is not None and action_context_mask is None and pipeline_inputs.get("seq_lens") is not None:
            seq_lens = pipeline_inputs["seq_lens"].to(device=action_context.device)
            positions = torch.arange(action_context.shape[1], device=action_context.device)
            action_context_mask = positions.unsqueeze(0) < seq_lens.unsqueeze(1)
        # Opt every Wan backbone into 4D + clean-prefix-aligned t_mod (mirrors
        # TI2V's native ``seperated_timestep + fuse_vae_embedding_in_latents``
        # path; TI2V itself fires that path first so these kwargs are inert for
        # it). VACE and I2V do NOT emit ``first_frame_latents`` (VACE routes
        # its first-frame condition through ``vace_context``; I2V uses the
        # ``y`` channel), so for them ``zero_clean_prefix_t_mod`` is
        # structurally inert — kept on only so the joint MoT driver gets the
        # 4D ``t_mod`` it needs. ``setdefault`` so explicit callers can still
        # pass False.
        pipeline_inputs.setdefault("force_per_token_t_mod", True)
        pipeline_inputs.setdefault("zero_clean_prefix_t_mod", True)
        vstate = vb.prepare(
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            **pipeline_inputs,
        )

        if noisy_actions is None or ab is None:
            for block_id in range(vb.num_layers):
                vstate = vb.run_block(block_id, vstate)
            return vb.finalize(vstate), None

        driver = self._mot_driver
        if driver is None:
            driver = self.build_mot_driver()

        astate = ab.prepare_state(
            noisy_actions,
            action_timestep,
            context=action_context,
            context_mask=action_context_mask,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        )
        compiled_loop = getattr(self, "_compiled_mot_run_joint_loop", None)
        if compiled_loop is not None and not use_gradient_checkpointing and not use_gradient_checkpointing_offload:
            try:
                vstate, astate = compiled_loop(vstate, astate)
            except Exception as exc:
                self._compiled_mot_run_joint_loop = None
                logger.warning("dual self-attn compiled MoT loop failed; falling back to eager: %s", exc)
                vstate, astate = driver.run_joint_loop(
                    vstate,
                    astate,
                    use_gradient_checkpointing=use_gradient_checkpointing,
                    use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                )
        else:
            vstate, astate = driver.run_joint_loop(
                vstate,
                astate,
                use_gradient_checkpointing=use_gradient_checkpointing,
                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            )
        return vb.finalize(vstate), ab.extract_prediction(astate)

    def forward_action_only(self, noisy_actions, action_timestep, **kwargs):
        """Bypass VE entirely, reusing the joint action expert's parameters."""
        return self.action_backbone.forward_action_only(noisy_actions, action_timestep, **kwargs)

    def _forward_with_ae_only_cfg(
        self, *, action_latents, a_timestep, inputs_shared, v_timestep,
        cfg_scale, cfg_zero_star=False, zero_init_steps=0, use_zero_init=False,
        step_index=0, active_action_mask=None,
    ):
        """One joint forward + shared AE-only forward; guide only the actions."""
        torch.compiler.cudagraph_mark_step_begin()
        video, action = self.forward(action_latents, a_timestep, **inputs_shared, timestep=v_timestep)
        # Preserve compiled joint outputs before the next graph invocation.
        video, action = video.clone(), action.clone()
        torch.compiler.cudagraph_mark_step_begin()
        uncond_action = self.forward_action_only(action_latents, a_timestep)
        return video, _combine_cfg_mode(
            uncond_action, action, cfg_scale,
            cfg_zero_star=cfg_zero_star,
            zero_init=use_zero_init and step_index < zero_init_steps,
            projection_mask=active_action_mask,
        )

    def compute_action_only_loss(self, batch, *, forward_fn=None):
        """Action FM loss without preprocessing or reading any conditions/video.

        Dataset actions are already normalized/unified. Preserve the joint
        path's action scheduler, timestep sampling, weighting and padding mask.
        """
        samples = [batch] if isinstance(batch, dict) else batch
        if not samples or any(s.get("action") is None for s in samples):
            raise ValueError("AE-only training requires action targets")
        actions = torch.stack([
            torch.as_tensor(s["action"], device=self.device, dtype=self.dtype) for s in samples
        ])
        if actions.ndim != 3 or actions.shape[-1] != self.action_dim:
            raise ValueError("AE-only actions must have shape [B, T, action_dim]")
        masks = [s.get("action_mask") for s in samples]
        inputs = {}
        if any(m is not None for m in masks):
            if not all(m is not None for m in masks):
                raise ValueError("AE-only batch must consistently provide action_mask")
            inputs["action_is_pad"] = ~torch.stack([
                torch.as_tensor(m, device=self.device, dtype=torch.bool) for m in masks
            ])
        scheduler = self.action_scheduler
        ids = torch.randint(0, len(scheduler.timesteps), (actions.shape[0],))
        timesteps = scheduler.timesteps[ids].to(device=self.device, dtype=self.dtype)
        sigmas = scheduler.sigmas[ids].to(device=self.device, dtype=self.dtype).view(-1, 1, 1)
        noise = torch.randn_like(actions)
        noisy_actions = scheduler.add_noise(actions, noise, sigmas)
        target = scheduler.training_target(actions, noise)
        _, prediction = (forward_fn or self)(
            noisy_actions, timesteps, ae_only=True,
            use_gradient_checkpointing=self._use_gradient_checkpointing,
            use_gradient_checkpointing_offload=self._use_gradient_checkpointing_offload,
        )
        loss = self._compute_action_loss(prediction, target, ids, scheduler, inputs, self.device)
        return {"loss": loss, "loss_video": loss.detach().new_zeros(()), "loss_action": loss.detach()}


__all__ = ["DualSystemSelfAttnArchitecture"]
