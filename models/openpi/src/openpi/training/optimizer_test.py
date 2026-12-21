import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from openpi.training import optimizer


def test_accumulation_executes_optimizer_only_at_boundary():
    calls = []
    inner = optax.adamw(0.01)

    def counted_update(grads, state, params=None):
        # A Python counter during tracing would not verify runtime execution.
        jax.debug.callback(lambda _: calls.append(1), jnp.array(0), ordered=True)
        return inner.update(grads, state, params)

    tx = optimizer.accumulate_gradients(optax.GradientTransformation(inner.init, counted_update), 8)
    params = jnp.array([1.0, -1.0])
    state = tx.init(params)

    @jax.jit
    def step(params, state):
        updates, state = tx.update(jnp.array([0.2, -0.3]), state, params)
        return optax.apply_updates(params, updates), state

    for micro in range(16):
        previous = params
        params, state = step(params, state)
        jax.block_until_ready((params, state))
        jax.effects_barrier()
        assert len(calls) == (micro + 1) // 8
        if (micro + 1) % 8:
            np.testing.assert_array_equal(params, previous)
    assert int(state.gradient_step) == 2


def test_accumulation_matches_multisteps():
    inner = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adamw(optax.linear_schedule(0.01, 0.001, 10), weight_decay=0.1),
    )
    tx = optimizer.accumulate_gradients(inner, 8)
    old_tx = optax.MultiSteps(inner, every_k_schedule=8).gradient_transformation()
    params = old_params = {"w": jnp.array([1.0, -1.0])}
    state, old_state = tx.init(params), old_tx.init(old_params)
    update, old_update = jax.jit(tx.update), jax.jit(old_tx.update)
    for micro in range(24):
        grads = {"w": jnp.array([micro - 7.0, 2.0 - micro])}
        updates, state = update(grads, state, params)
        old_updates, old_state = old_update(grads, old_state, old_params)
        params = optax.apply_updates(params, updates)
        old_params = optax.apply_updates(old_params, old_updates)
        assert jax.tree.structure(state) == jax.tree.structure(old_state)
        for actual, expected in zip(
            jax.tree.leaves((params, state)), jax.tree.leaves((old_params, old_state)), strict=True
        ):
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-7)


def test_accumulation_step_validation():
    inner = optax.sgd(0.1)
    assert optimizer.accumulate_gradients(inner, 1) is inner
    with pytest.raises(ValueError, match="positive"):
        optimizer.accumulate_gradients(inner, 0)
