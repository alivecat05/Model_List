"""One JAX controller per node, using all locally visible GPUs."""

import logging
import os

import jax


def initialize_from_environment() -> bool:
    """Initialize before device access; leave single-node training unchanged."""
    count = int(os.environ.get("OPENPI_NUM_PROCESSES", os.environ.get("SENSECORE_PYTORCH_NNODES", "1")))
    if count < 1:
        raise ValueError("OPENPI_NUM_PROCESSES must be positive")
    if count == 1 or jax.distributed.is_initialized():
        return False
    if int(os.environ.get("LOCAL_WORLD_SIZE", "1")) > 1:
        raise ValueError("Launch one Python process per node for JAX, not torchrun processes per GPU")
    rank_text = os.environ.get("OPENPI_PROCESS_ID", os.environ.get("SENSECORE_PYTORCH_NODE_RANK"))
    if rank_text is None or not 0 <= int(rank_text) < count:
        raise ValueError("Set OPENPI_PROCESS_ID or SENSECORE_PYTORCH_NODE_RANK to an index in [0, node count)")
    address = os.environ.get("OPENPI_COORDINATOR_ADDRESS")
    if not address:
        host, port = os.environ.get("MASTER_ADDR"), os.environ.get("MASTER_PORT")
        if not host or not port:
            raise ValueError("Multi-node JAX requires MASTER_ADDR/MASTER_PORT or OPENPI_COORDINATOR_ADDRESS")
        address = f"{host}:{port}"
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    local_ids = list(range(len(visible.split(",")))) if visible else None
    logging.info("Initializing JAX node %s/%d, coordinator=%s", rank_text, count, address)
    jax.distributed.initialize(
        coordinator_address=address,
        num_processes=count,
        process_id=int(rank_text),
        local_device_ids=local_ids,
        initialization_timeout=300,
    )
    return True
