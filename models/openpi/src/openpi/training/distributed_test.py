"""Environment checks and a two-controller CPU test, without using training GPUs."""

import os
from pathlib import Path
import socket
import subprocess
import sys
from unittest import mock

import pytest

from openpi.training import distributed


@pytest.mark.parametrize("source", ["openpi", "sensecore"])
def test_initialize(source):
    env = {"CUDA_VISIBLE_DEVICES": "2,4", "MASTER_ADDR": "train-0", "MASTER_PORT": "12345"}
    if source == "openpi":
        env.update(OPENPI_NUM_PROCESSES="2", OPENPI_PROCESS_ID="1")
    else:
        env.update(SENSECORE_PYTORCH_NNODES="2", SENSECORE_PYTORCH_NODE_RANK="1")
    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch.object(distributed.jax.distributed, "is_initialized", return_value=False),
        mock.patch.object(distributed.jax.distributed, "initialize") as initialize,
    ):
        assert distributed.initialize_from_environment()
        initialize.assert_called_once_with(
            coordinator_address="train-0:12345",
            num_processes=2,
            process_id=1,
            local_device_ids=[0, 1],
            initialization_timeout=300,
        )


def test_single_node_needs_no_coordinator():
    with (
        mock.patch.dict(os.environ, {}, clear=True),
        mock.patch.object(distributed.jax.distributed, "initialize") as initialize,
    ):
        assert not distributed.initialize_from_environment()
        initialize.assert_not_called()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"OPENPI_NUM_PROCESSES": "0"}, "must be positive"),
        ({"OPENPI_PROCESS_ID": "2"}, "Set OPENPI_PROCESS_ID"),
        ({"LOCAL_WORLD_SIZE": "8"}, "one Python process per node"),
        ({"OPENPI_COORDINATOR_ADDRESS": ""}, "requires MASTER_ADDR"),
    ],
)
def test_invalid_topology(overrides, message):
    env = {"OPENPI_NUM_PROCESSES": "2", "OPENPI_PROCESS_ID": "0", "OPENPI_COORDINATOR_ADDRESS": "localhost:12345"}
    env.update(overrides)
    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch.object(distributed.jax.distributed, "is_initialized", return_value=False),
        pytest.raises(ValueError, match=message),
    ):
        distributed.initialize_from_environment()


def test_two_controllers(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if not k.lower().endswith("_proxy")}
    for key in ("CUDA_VISIBLE_DEVICES", "LOCAL_WORLD_SIZE"):
        env.pop(key, None)
    env.update(
        JAX_PLATFORMS="cpu",
        XLA_FLAGS="--xla_force_host_platform_device_count=2",
        OPENPI_NUM_PROCESSES="2",
        OPENPI_COORDINATOR_ADDRESS=f"127.0.0.1:{port}",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    processes = []
    logs = []
    try:
        for rank in range(2):
            log = (tmp_path / f"rank-{rank}.log").open("w")
            logs.append(log)
            processes.append(
                subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), str(tmp_path / "checkpoint")],
                    env=dict(env, OPENPI_PROCESS_ID=str(rank)),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            )
        returncodes = [process.wait(timeout=120) for process in processes]
        output = "\n".join((tmp_path / f"rank-{rank}.log").read_text() for rank in range(2))
        assert returncodes == [0, 0], output
        assert output.count("MULTIHOST_OK") == 2, output
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.wait()
        for log in logs:
            log.close()


def _run_controller(checkpoint_dir):
    import jax
    from jax.experimental import multihost_utils
    import jax.numpy as jnp
    import numpy as np
    import optax

    from openpi.training import checkpoints
    from openpi.training import data_loader
    from openpi.training import optimizer
    from openpi.training import sharding

    distributed.initialize_from_environment()
    assert (jax.process_count(), jax.local_device_count(), jax.device_count()) == (2, 2, 4)
    mesh = sharding.make_mesh(2)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    loader = data_loader.TorchDataLoader(
        np.arange(16, dtype=np.float32).reshape(16, 1),
        local_batch_size=4,
        sharding=data_sharding,
        num_batches=3,
    )
    batches = list(loader)
    # Both hosts must supply distinct data, and the loader must repeat at epoch boundaries.
    for batch, expected in zip(batches, (np.arange(8), np.arange(8, 16), np.arange(8)), strict=True):
        actual = multihost_utils.process_allgather(batch, tiled=True)
        np.testing.assert_array_equal(np.sort(actual.reshape(-1)), expected)

    # Match the replicated host inputs and global data reduction used by train.py.
    weight = jax.jit(lambda x: x, out_shardings=replicated)(np.array(0.0, np.float32))
    tx = optimizer.accumulate_gradients(optax.chain(optax.clip_by_global_norm(10), optax.sgd(0.1)), 8)
    opt_state = jax.jit(tx.init, out_shardings=replicated)(weight)

    def train_step(w, state, x):
        grads = jax.grad(lambda p: jnp.mean((p - x) ** 2))(w)
        updates, new_state = tx.update(grads, state, w)
        w = jax.lax.cond(
            new_state.gradient_step > state.gradient_step,
            lambda: optax.apply_updates(w, updates),
            lambda: w,
        )
        return w, new_state

    step = jax.jit(
        train_step,
        in_shardings=(replicated, replicated, data_sharding),
        out_shardings=(replicated, replicated),
    )
    for micro in range(8):
        weight, opt_state = step(weight, opt_state, batches[0])
        if micro < 7:
            np.testing.assert_array_equal(np.asarray(weight), 0.0)
    np.testing.assert_allclose(np.asarray(weight), 0.7, rtol=1e-6)

    manager, resuming = checkpoints.initialize_checkpoint_dir(
        checkpoint_dir, keep_period=None, overwrite=False, resume=False
    )
    assert not resuming
    state = {"w": weight, "opt": opt_state}
    manager.save(1, {"assets": lambda _: None, "train_state": state, "params": {"batch": batches[0]}})
    manager.wait_until_finished()
    manager.close()
    manager, resuming = checkpoints.initialize_checkpoint_dir(
        checkpoint_dir, keep_period=None, overwrite=False, resume=True
    )
    assert resuming
    restored = manager.restore(1, items={"train_state": state, "params": {"batch": batches[0]}})
    np.testing.assert_allclose(np.asarray(restored["train_state"]["w"]), 0.7, rtol=1e-6)
    assert int(restored["train_state"]["opt"].gradient_step) == 1
    assert int(restored["train_state"]["opt"].mini_step) == 0
    actual = multihost_utils.process_allgather(restored["params"]["batch"], tiled=True)
    np.testing.assert_array_equal(np.sort(actual.reshape(-1)), np.arange(8))
    manager.close()
    # A directory conflict must reach both controllers rather than leave a peer hanging.
    try:
        checkpoints.initialize_checkpoint_dir(checkpoint_dir, keep_period=None, overwrite=False, resume=False)
    except FileExistsError:
        pass
    else:
        raise AssertionError("Expected a directory conflict")
    print("MULTIHOST_OK", flush=True)
    jax.distributed.shutdown()


if __name__ == "__main__":
    _run_controller(sys.argv[1])
