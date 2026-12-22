import dataclasses
import functools
from types import SimpleNamespace

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils
from openpi.training import checkpoints
from openpi.training import config as _config
from openpi.training import optimizer
from openpi.training import sharding

from . import train


class _Regressor(_model.BaseModel):
    def __init__(self):
        super().__init__(action_dim=1, action_horizon=1, max_token_len=1)
        self.kernel = nnx.Param(jnp.array([[0.5], [-0.25]], dtype=jnp.float32))
        self.bias = nnx.Param(jnp.array([0.1], dtype=jnp.float32))

    def compute_loss(self, rng, observation, actions, *, train=False):
        del rng, train
        return (observation.state @ self.kernel.value + self.bias.value - actions[:, 0, :]) ** 2

    def sample_actions(self, rng, observation, **kwargs):
        del rng, kwargs
        return (observation.state @ self.kernel.value + self.bias.value)[:, None, :]


@dataclasses.dataclass(frozen=True)
class _RegressorConfig(_model.BaseModelConfig):
    action_dim: int = 1
    action_horizon: int = 1
    max_token_len: int = 1

    @property
    def model_type(self):
        return _model.ModelType.PI0

    def create(self, rng):
        del rng
        return _Regressor()

    def inputs_spec(self, *, batch_size=1):
        with at.disable_typechecking():
            return (
                _model.Observation(
                    images={"base_0_rgb": jax.ShapeDtypeStruct((batch_size, 1, 1, 3), jnp.float32)},
                    image_masks={"base_0_rgb": jax.ShapeDtypeStruct((batch_size,), jnp.bool_)},
                    state=jax.ShapeDtypeStruct((batch_size, 2), jnp.float32),
                ),
                jax.ShapeDtypeStruct((batch_size, 1, 1), jnp.float32),
            )


def _assert_trees_close(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(
            np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), rtol=2e-5, atol=1e-7
        )


@pytest.mark.parametrize("freeze_param", [None, "bias", "kernel"])
@pytest.mark.parametrize("accum", [4, 8])
def test_microbatches_match_large_batch(freeze_param, accum):
    micro_size = 16 // accum
    config = _config.TrainConfig(
        name="accum_test",
        model=_RegressorConfig(),
        batch_size=micro_size,
        gradient_accumulation_steps=accum,
        ema_decay=0.9,
        freeze_filter=nnx_utils.PathRegex(freeze_param) if freeze_param else nnx.Nothing,
    )
    full_config = dataclasses.replace(config, batch_size=16, gradient_accumulation_steps=1)
    rng = jax.random.key(0)
    mesh = sharding.make_mesh(1)
    state, _ = train.init_train_state(config, rng, mesh, resume=False)
    full_state, _ = train.init_train_state(full_config, rng, mesh, resume=False)
    step = jax.jit(functools.partial(train.train_step, config))
    full_step = jax.jit(functools.partial(train.train_step, full_config))

    for update in range(2):
        x = jnp.linspace(-2 + update, 3 + update, 32).reshape(16, 2)
        actions = jnp.sin(3 * x[:, :1])[:, None, :]
        observation = _model.Observation(images={}, image_masks={}, state=x)
        full_state, full_info = full_step(rng, full_state, (observation, actions))
        previous = state
        losses = []
        for micro in range(accum):
            batch = jax.tree.map(lambda a, i=micro: a[i * micro_size : (i + 1) * micro_size], (observation, actions))
            state, info = step(rng, state, batch)
            losses.append(info["loss"])
            if micro + 1 < accum:
                assert int(state.step) == update
                _assert_trees_close(state.params, previous.params)
                _assert_trees_close(state.ema_params, previous.ema_params)
        assert int(state.step) == update + 1
        assert int(state.opt_state.mini_step) == 0
        _assert_trees_close(state.params, full_state.params)
        _assert_trees_close(state.ema_params, full_state.ema_params)
        _assert_trees_close(state.opt_state.inner_opt_state, full_state.opt_state)
        np.testing.assert_allclose(np.mean(losses), full_info["loss"], rtol=2e-5)
        np.testing.assert_allclose(info["grad_norm"], full_info["grad_norm"], rtol=2e-5)


def test_main_counts_updates_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENPI_NUM_PROCESSES", "1")
    progress_bars = []
    metrics = []

    class Progress:
        def __init__(self, *, initial, total, **kwargs):
            self.initial = self.n = initial
            self.total = total
            self.messages = []
            self.closed = False
            progress_bars.append(self)

        def update(self, n):
            self.n += n

        def write(self, message):
            self.messages.append(message)

        def close(self):
            self.closed = True

    monkeypatch.setattr(train.tqdm, "tqdm", Progress)
    # wandb.init replaces the module's log function, including a monkeypatched one.
    monkeypatch.setattr(train, "init_wandb", lambda *args, **kwargs: None)
    monkeypatch.setattr(train.wandb, "log", lambda data, **kwargs: metrics.append(data))
    config = _config.TrainConfig(
        name="accum_test",
        exp_name="test",
        model=_RegressorConfig(),
        batch_size=2,
        gradient_accumulation_steps=8,
        num_workers=0,
        num_train_steps=2,
        log_interval=1,
        checkpoint_base_dir=str(tmp_path),
        ema_decay=0.9,
        wandb_enabled=False,
    )
    train.main(config)
    config = dataclasses.replace(config, resume=True, num_train_steps=3)
    train.main(config)
    assert [(p.initial, p.n, p.total, p.closed) for p in progress_bars] == [
        (0, 16, 16, True),
        (16, 24, 24, True),
    ]
    assert progress_bars[-1].messages[-1].startswith("Microstep 24 | Update 3:")
    assert len(metrics) == 3
    assert all(m["samples_per_sec"] > 0 and m["input_wait_sec_per_microstep"] >= 0 for m in metrics)
    mesh = sharding.make_mesh(1)
    state_shape, _ = train.init_train_state(config, jax.random.key(0), mesh, resume=True)
    manager, resuming = checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir, keep_period=None, overwrite=False, resume=True
    )
    assert resuming
    state = checkpoints.restore_state(manager, state_shape, None)
    assert int(state.step) == 3
    assert int(state.opt_state.gradient_step) == 3
    assert int(state.opt_state.mini_step) == 0
    manager.close()


@pytest.mark.parametrize("ema_decay", [None, 0.9])
def test_restore_legacy_checkpoint_mid_accumulation(tmp_path, ema_decay):
    config = _config.TrainConfig(
        name="legacy_accum",
        model=_RegressorConfig(),
        batch_size=2,
        gradient_accumulation_steps=8,
        ema_decay=ema_decay,
    )
    rng = jax.random.key(0)
    mesh = sharding.make_mesh(1)
    initial, _ = train.init_train_state(config, rng, mesh, resume=False)
    old_tx = optax.MultiSteps(
        optimizer.create_optimizer(config.optimizer, config.lr_schedule), every_k_schedule=8
    ).gradient_transformation()
    legacy = dataclasses.replace(initial, tx=old_tx)
    step = jax.jit(functools.partial(train.train_step, config))
    observation = _model.Observation(images={}, image_masks={}, state=jnp.array([[1.0, -1.0], [2.0, 0.5]]))
    batch = (observation, jnp.array([[[0.1]], [[0.3]]]))
    for _ in range(11):
        legacy, _ = step(rng, legacy, batch)
    assert int(legacy.step) == 1
    assert int(legacy.opt_state.mini_step) == 3
    manager, _ = checkpoints.initialize_checkpoint_dir(
        tmp_path / "legacy", keep_period=None, overwrite=False, resume=False
    )
    loader = SimpleNamespace(data_config=lambda: _config.DataConfig())
    checkpoints.save_state(manager, legacy, loader, 1)
    manager.wait_until_finished()
    shape, _ = train.init_train_state(config, rng, mesh, resume=True)
    restored = checkpoints.restore_state(manager, shape, loader)
    assert restored.tx is shape.tx
    _assert_trees_close(restored.opt_state, legacy.opt_state)
    for _ in range(5):
        legacy, _ = step(rng, legacy, batch)
        restored, _ = step(rng, restored, batch)
    assert int(restored.step) == 2
    assert int(restored.opt_state.mini_step) == 0
    _assert_trees_close(restored.params, legacy.params)
    _assert_trees_close(restored.ema_params, legacy.ema_params)
    _assert_trees_close(restored.opt_state, legacy.opt_state)
    manager.close()


@pytest.mark.parametrize("accum", [4, 8])
def test_pi05_accumulation_traces(accum):
    # Trace the real model and its NNX/Linen state without allocating model weights
    # or occupying GPUs used by an ongoing training job.
    config = _config.TrainConfig(
        name="pi05_l0_trace",
        model=pi0_config.Pi0Config(pi05=True, action_dim=32, action_horizon=50),
        batch_size=256 // accum,
        gradient_accumulation_steps=accum,
    )
    rng = jax.random.key(0)
    mesh = sharding.make_mesh(1)
    state, _ = train.init_train_state(config, rng, mesh, resume=True)
    with sharding.set_mesh(mesh):
        result, info = jax.eval_shape(
            functools.partial(train.train_step, config), rng, state, config.model.inputs_spec(batch_size=config.batch_size)
        )
    assert jax.tree.structure(result) == jax.tree.structure(state)
    assert info["grad_norm"].shape == ()
