# Modified for the ACE training integration. See SOURCES.json in the repository root.
import dataclasses
import functools
import logging
import platform
import time
from typing import Any

import etils.epath as epath
import flax.nnx as nnx
from flax.training import common_utils
import flax.traverse_util as traverse_util
import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np
import optax
import tqdm_loggable.auto as tqdm
import wandb

import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.distributed as _distributed
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders


def init_logging():
    """Custom logging format for better readability."""
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers[0].setFormatter(formatter)


def init_wandb(config: _config.TrainConfig, *, resuming: bool, log_code: bool = False, enabled: bool = True):
    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")
    if resuming:
        run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, resume="must", project=config.project_name)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
        )
        (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)

    if log_code:
        wandb.run.log_code(epath.Path(__file__).parent.parent)


def _load_weights_and_validate(loader: _weight_loaders.WeightLoader, params_shape: at.Params) -> at.Params:
    """Loads and validates the weights. Returns a loaded subset of the weights."""
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(expected=params_shape, got=loaded_params, check_shapes=True, check_dtypes=True)

    # Remove jax.ShapeDtypeStruct from the loaded params. This makes sure that only the loaded params are returned.
    return traverse_util.unflatten_dict(
        {k: v for k, v in traverse_util.flatten_dict(loaded_params).items() if not isinstance(v, jax.ShapeDtypeStruct)}
    )


@at.typecheck
def init_train_state(
    config: _config.TrainConfig, init_rng: at.KeyArrayLike, mesh: jax.sharding.Mesh, *, resume: bool
) -> tuple[training_utils.TrainState, Any]:
    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)
    if config.gradient_accumulation_steps > 1:
        tx = _optimizer.accumulate_gradients(tx, config.gradient_accumulation_steps)

    def init(rng: at.KeyArrayLike, partial_params: at.Params | None = None) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        # initialize the model (and its parameters).
        model = config.model.create(model_rng)

        # Merge the partial params into the model.
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            # This will produce an error if the partial params are not a subset of the state.
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)

        params = nnx.state(model)
        # Convert frozen params to bfloat16.
        params = nnx_utils.state_map(params, config.freeze_filter, lambda p: p.replace(p.value.astype(jnp.bfloat16)))

        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            opt_state=tx.init(params.filter(config.trainable_filter)),
            ema_decay=config.ema_decay,
            ema_params=None if config.ema_decay is None else params,
        )

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=True)

    if resume:
        return train_state_shape, state_sharding

    partial_params = _load_weights_and_validate(config.weight_loader, train_state_shape.params.to_pure_dict())
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    # Initialize the train state and mix in the partial params.
    train_state = jax.jit(
        init,
        donate_argnums=(1,),  # donate the partial params buffer.
        in_shardings=replicated_sharding,
        out_shardings=state_sharding,
    )(init_rng, partial_params)

    return train_state, state_sharding


@at.typecheck
def train_step(
    config: _config.TrainConfig,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: tuple[_model.Observation, _model.Actions],
) -> tuple[training_utils.TrainState, dict[str, at.Array]]:
    model = nnx.merge(state.model_def, state.params)
    model.train()

    @at.typecheck
    def loss_fn(
        model: _model.BaseModel, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions
    ):
        chunked_loss = model.compute_loss(rng, observation, actions, train=True)
        return jnp.mean(chunked_loss)

    train_rng = jax.random.fold_in(rng, state.step)
    accumulating = config.gradient_accumulation_steps > 1
    if accumulating:
        train_rng = jax.random.fold_in(train_rng, state.opt_state.mini_step)
    observation, actions = batch

    # Filter out frozen params.
    diff_state = nnx.DiffState(0, config.trainable_filter)
    loss, grads = nnx.value_and_grad(loss_fn, argnums=diff_state)(model, train_rng, observation, actions)
    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    next_step = new_opt_state.gradient_step if accumulating else state.step + 1

    def apply_update(_):
        # Merge into a fresh model inside the branch to avoid mutating outer NNX state.
        updated_model = nnx.merge(state.model_def, state.params)
        nnx.update(updated_model, optax.apply_updates(params, updates))
        new_params = nnx.state(updated_model)
        ema_params = state.ema_params
        if state.ema_decay is not None:
            ema_params = jax.tree.map(
                lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new,
                state.ema_params,
                new_params,
            )
        metric_grads = grads
        if accumulating:
            metric_grads = jax.tree.map(
                lambda g, acc: acc + (g - acc) / (state.opt_state.mini_step + 1),
                grads,
                state.opt_state.acc_grads,
            )
        kernel_params = nnx.state(
            updated_model,
            nnx.All(
                nnx.Param,
                nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")),
                lambda _, x: x.value.ndim > 1,
            ),
        )
        return (
            new_params,
            ema_params,
            optax.global_norm(metric_grads).astype(jnp.float32),
            optax.global_norm(kernel_params).astype(jnp.float32),
        )

    def accumulate_only(_):
        # No parameter/EMA writes or full-model norm reductions during intermediate microsteps.
        zero = jnp.zeros((), dtype=jnp.float32)
        return state.params, state.ema_params, zero, zero

    if accumulating:
        new_params, ema_params, grad_norm, param_norm = jax.lax.cond(
            next_step > state.step, apply_update, accumulate_only, operand=None
        )
    else:
        new_params, ema_params, grad_norm, param_norm = apply_update(None)
    new_state = dataclasses.replace(
        state, step=next_step, params=new_params, opt_state=new_opt_state, ema_params=ema_params
    )
    info = {"loss": loss, "grad_norm": grad_norm, "param_norm": param_norm}
    return new_state, info


def main(config: _config.TrainConfig):
    init_logging()
    _distributed.initialize_from_environment()
    logging.info(f"Running on: {platform.node()}")
    logging.info(
        "JAX topology: node %d/%d, local devices=%d, global devices=%d",
        jax.process_index(),
        jax.process_count(),
        jax.local_device_count(),
        jax.device_count(),
    )
    is_primary = jax.process_index() == 0
    logging.info(
        "Global microbatch=%d, gradient accumulation=%d, effective batch=%d; "
        "progress counts microsteps, training/LR/checkpoint schedules count optimizer updates",
        config.batch_size,
        config.gradient_accumulation_steps,
        config.batch_size * config.gradient_accumulation_steps,
    )
    logging.info("DataLoader workers per node=%d", config.num_workers)

    if config.batch_size % jax.device_count() != 0:
        raise ValueError(
            f"Batch size {config.batch_size} must be divisible by the number of devices {jax.device_count()}."
        )

    jax.config.update("jax_compilation_cache_dir", str(epath.Path("~/.cache/jax").expanduser()))

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)

    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir,
        keep_period=config.keep_period,
        overwrite=config.overwrite,
        resume=config.resume,
    )
    init_wandb(config, resuming=resuming, enabled=config.wandb_enabled and is_primary)

    data_loader = _data_loader.create_data_loader(
        config,
        sharding=data_sharding,
        shuffle=True,
    )
    data_iter = iter(data_loader)
    batch = next(data_iter)
    logging.info(f"Initialized data loader:\n{training_utils.array_tree_to_info(batch)}")

    # A global batch spans hosts; only read an addressable shard for image logging.
    if config.wandb_enabled and is_primary:
        local_images = [np.asarray(img.addressable_shards[0].data) for img in batch[0].images.values()]
        images_to_log = [
            wandb.Image(np.concatenate([img[i] for img in local_images], axis=1))
            for i in range(min(5, len(local_images[0])))
        ]
        wandb.log({"camera_views": images_to_log}, step=0)

    train_state, train_state_sharding = init_train_state(config, init_rng, mesh, resume=resuming)
    jax.block_until_ready(train_state)
    logging.info(f"Initialized train state:\n{training_utils.array_tree_to_info(train_state.params)}")

    if resuming:
        train_state = _checkpoints.restore_state(checkpoint_manager, train_state, data_loader)

    ptrain_step = jax.jit(
        functools.partial(train_step, config),
        in_shardings=(replicated_sharding, train_state_sharding, data_sharding),
        out_shardings=(train_state_sharding, replicated_sharding),
        donate_argnums=(1,),
    )

    start_step = int(train_state.step)
    accum_steps = config.gradient_accumulation_steps
    start_mini = int(train_state.opt_state.mini_step) if accum_steps > 1 else 0
    micro_step = start_step * accum_steps + start_mini
    pbar = tqdm.tqdm(
        initial=micro_step,
        total=config.num_train_steps * accum_steps,
        desc="Training",
        unit="microstep",
        dynamic_ncols=True,
        disable=not is_primary,
    )

    infos = []
    interval_start = time.perf_counter()
    interval_microsteps = 0
    input_wait = 0.0
    first_batch = True
    for step in range(start_step, config.num_train_steps):
        micro_losses = []
        for _ in range(start_mini if step == start_step else 0, accum_steps):
            if not first_batch:
                wait_start = time.perf_counter()
                batch = next(data_iter)
                # Host time spent obtaining inputs, including any transfer backpressure.
                input_wait += time.perf_counter() - wait_start
            first_batch = False
            with sharding.set_mesh(mesh):
                train_state, info = ptrain_step(train_rng, train_state, batch)
            micro_losses.append(info["loss"])
            micro_step += 1
            interval_microsteps += 1
            pbar.update(1)
        info["loss"] = jnp.mean(jnp.stack(micro_losses))
        infos.append(info)
        if step % config.log_interval == 0 or step == config.num_train_steps - 1:
            stacked_infos = common_utils.stack_forest(infos)
            # This existing metrics synchronization also makes interval throughput meaningful.
            reduced_info = jax.device_get(jax.tree.map(jnp.mean, stacked_infos))
            elapsed = time.perf_counter() - interval_start
            reduced_info["samples_per_sec"] = config.batch_size * interval_microsteps / max(elapsed, 1e-9)
            reduced_info["input_wait_sec_per_microstep"] = input_wait / interval_microsteps
            info_str = ", ".join(f"{k}={v:.4f}" for k, v in reduced_info.items())
            if is_primary:
                pbar.write(f"Microstep {micro_step} | Update {step + 1}: {info_str}")
                wandb.log(reduced_info, step=step)
            infos = []
            interval_microsteps = 0
            input_wait = 0.0
            interval_start = time.perf_counter()
        if (step % config.save_interval == 0 and step > start_step) or step == config.num_train_steps - 1:
            _checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)

    pbar.close()
    logging.info("Waiting for checkpoint manager to finish")
    checkpoint_manager.wait_until_finished()


if __name__ == "__main__":
    main(_config.cli())
