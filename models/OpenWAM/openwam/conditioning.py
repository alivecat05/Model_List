"""Condition dropout contracts for the RoboTwin Wan CFG experiment.

Bits denote dropped conditions: text=1, image=2, state=4; 0 keeps all.
The diffusion states, timesteps and supervision targets are never dropped.
"""

import numpy as np


def validate_dropout_code(code, *, field_name: str = "cfg_dropout_code") -> int:
    """Validate and normalize one of the seven condition-dropout bitmasks."""
    if isinstance(code, bool):
        raise ValueError(f"{field_name} must be an integer in [1, 7]; got {code!r}.")
    try:
        parsed = int(code)
        is_integer = float(code) == parsed
    except (TypeError, ValueError, OverflowError):
        is_integer = False
        parsed = -1
    if not is_integer or not 1 <= parsed <= 7:
        raise ValueError(f"{field_name} must be an integer in [1, 7]; got {code!r}.")
    return parsed


def make_dropout_plan(size: int, fraction: float, seed: int, mode: str = "subsets") -> np.ndarray:
    """Select floor(N*fraction) windows for joint condition dropout.

    State-only drops text/image; noise-only additionally drops state. Both
    retain the joint video/action task and all attention modules.
    Fixed across ranks, workers and epochs for the same ordered dataset and
    seed. Subsets mode requires at least seven selected windows.
    """
    if mode not in {"subsets", "state_only", "noise_only"}:
        raise ValueError("condition_dropout_mode must be subsets, state_only or noise_only")
    if not 0 <= fraction <= 1:
        raise ValueError("condition_dropout_fraction must be in [0, 1]")
    plan = np.zeros(size, dtype=np.uint8)
    if fraction == 0:
        return plan
    count = int(size * fraction)
    if mode in {"state_only", "noise_only"}:
        indices = np.random.default_rng(seed).choice(size, size=count, replace=False)
        plan[indices] = 3 if mode == "state_only" else 7
        return plan
    if count < 7:
        raise ValueError("Condition dropout requires at least 7 selected windows to cover all combinations")
    rng = np.random.default_rng(seed)
    indices = rng.choice(size, size=count, replace=False)
    codes = np.resize(rng.permutation(np.arange(1, 8, dtype=np.uint8)), count)
    rng.shuffle(codes)
    plan[indices] = codes
    return plan
