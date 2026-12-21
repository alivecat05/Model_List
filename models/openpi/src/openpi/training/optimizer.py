# Modified for the ACE training integration. See SOURCES.json in the repository root.
import dataclasses
from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import optax

import openpi.shared.array_typing as at


@runtime_checkable
class LRScheduleConfig(Protocol):
    def create(self) -> optax.Schedule: ...


@dataclasses.dataclass(frozen=True)
class CosineDecaySchedule(LRScheduleConfig):
    """Cosine decay schedule with warmup."""

    warmup_steps: int = 1_000
    peak_lr: float = 2.5e-5
    decay_steps: int = 30_000
    decay_lr: float = 2.5e-6

    def create(self) -> optax.Schedule:
        return optax.warmup_cosine_decay_schedule(
            init_value=self.peak_lr / (self.warmup_steps + 1),
            peak_value=self.peak_lr,
            warmup_steps=self.warmup_steps,
            decay_steps=self.decay_steps,
            end_value=self.decay_lr,
        )


@dataclasses.dataclass(frozen=True)
class RsqrtDecaySchedule(LRScheduleConfig):
    """Inverse square root decay schedule with warmup."""

    warmup_steps: int = 1_000
    peak_lr: float = 5e-5
    timescale: float = 10_000

    def create(self) -> optax.Schedule:
        return optax.join_schedules(
            [
                optax.linear_schedule(
                    init_value=self.peak_lr / (self.warmup_steps + 1),
                    end_value=self.peak_lr,
                    transition_steps=self.warmup_steps,
                ),
                lambda step: self.peak_lr / jnp.sqrt((self.timescale + step) / self.timescale),
            ],
            [self.warmup_steps],
        )


@runtime_checkable
class OptimizerConfig(Protocol):
    def create(
        self,
        lr: optax.ScalarOrSchedule,
        weight_decay_mask: at.PyTree | None = None,
    ) -> optax.GradientTransformation: ...


@dataclasses.dataclass(frozen=True)
class AdamW(OptimizerConfig):
    """AdamW optimizer."""

    b1: float = 0.9
    b2: float = 0.95
    eps: float = 1e-8
    # Changing this to 0 can cause out-of-memory errors for some reason, so we set it to a negligible value.
    weight_decay: float = 1e-10
    clip_gradient_norm: float = 1.0

    def create(
        self,
        lr: optax.ScalarOrSchedule,
        weight_decay_mask: at.PyTree | None = None,
    ) -> optax.GradientTransformation:
        tx = optax.adamw(
            lr, b1=self.b1, b2=self.b2, eps=self.eps, weight_decay=self.weight_decay, mask=weight_decay_mask
        )

        return optax.chain(optax.clip_by_global_norm(self.clip_gradient_norm), tx)


@dataclasses.dataclass(frozen=True)
class SGD(OptimizerConfig):
    """SGD optimizer."""

    lr: float = 5e-5
    momentum: float = 0.9
    nesterov: bool = False

    def create(
        self,
        lr: optax.ScalarOrSchedule,
        weight_decay_mask: at.PyTree | None = None,
    ) -> optax.GradientTransformation:
        assert weight_decay_mask is None, "Weight decay is not supported for SGD"
        return optax.sgd(lr, momentum=self.momentum, nesterov=self.nesterov)


def create_optimizer(
    optimizer: OptimizerConfig, lr_schedule: LRScheduleConfig, weight_decay_mask: at.PyTree | None = None
) -> optax.GradientTransformation:
    lr = lr_schedule.create()
    return optimizer.create(lr, weight_decay_mask=weight_decay_mask)


def accumulate_gradients(optimizer: optax.GradientTransformation, steps: int) -> optax.GradientTransformation:
    """Average microbatch gradients; execute the optimizer only at an update boundary.

    Keep Optax's MultiStepsState layout and running mean so existing accumulation
    checkpoints can be restored, including a partially accumulated window.
    """
    if steps < 1:
        raise ValueError("Accumulation steps must be positive")
    if steps == 1:
        return optimizer

    init = optax.MultiSteps(optimizer, every_k_schedule=steps).init

    def update(grads, state, params=None):
        mean_grads = jax.tree.map(
            lambda g, acc: acc + (g - acc) / (state.mini_step + 1),
            grads,
            state.acc_grads,
        )

        def apply_update(_):
            updates, inner_state = optimizer.update(mean_grads, state.inner_opt_state, params)
            return updates, state._replace(
                mini_step=jnp.zeros_like(state.mini_step),
                gradient_step=optax.safe_int32_increment(state.gradient_step),
                inner_opt_state=inner_state,
                acc_grads=jax.tree.map(jnp.zeros_like, mean_grads),
            )

        def accumulate_only(_):
            return jax.tree.map(jnp.zeros_like, grads), state._replace(
                mini_step=state.mini_step + 1, acc_grads=mean_grads
            )

        return jax.lax.cond(state.mini_step == steps - 1, apply_update, accumulate_only, operand=None)

    return optax.GradientTransformation(init, update)
