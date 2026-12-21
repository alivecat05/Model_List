"""Fixed-anchor local targets with native xyz / rotation-vector / gripper IO.

Both arms have seven channels. Rotvec units are radians, positions are metres.
Every target in a chunk uses the SAME observed anchor. Grippers stay absolute
commands; measured tendon coordinates and actuator commands have different units.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def native14(value):
    value = np.asarray(value, dtype=np.float32)
    if value.shape[-1:] != (14,) or not np.isfinite(value).all():
        raise ValueError("Expected finite native14 xyz/rotvec/gripper values")
    return value


def _matrices(rotvec):
    return Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_matrix().reshape(*rotvec.shape[:-1], 3, 3)


def _vectors(matrix):
    return Rotation.from_matrix(matrix.reshape(-1, 3, 3)).as_rotvec().reshape(*matrix.shape[:-2], 3)


def relative_native14(anchor, targets):
    """Return R0.T@(pi-p0) and Log(R0.T@Ri), with absolute gripper commands.

    Leading dimensions broadcast; use [N,1,14] and [N,H,14] for N windows.
    Log is the principal rotation vector, consistent with XR-1 axis-angle.
    """
    anchor, targets = native14(anchor).astype(float), native14(targets).astype(float)
    result = np.empty(np.broadcast_shapes(anchor.shape, targets.shape), dtype=np.float64)
    for offset in (0, 7):
        inverse = _matrices(anchor[..., offset+3:offset+6]).swapaxes(-1, -2)
        difference = targets[..., offset:offset+3] - anchor[..., offset:offset+3]
        result[..., offset:offset+3] = (inverse @ difference[..., None])[..., 0]
        result[..., offset+3:offset+6] = _vectors(inverse @ _matrices(targets[..., offset+3:offset+6]))
        result[..., offset+6] = targets[..., offset+6]
    return result.astype(np.float32)


def absolute_native14(anchor, relative_targets):
    """Recover pi=p0+R0@dpi and Ri=R0@Exp(dri), independently for every row."""
    anchor, relative_targets = native14(anchor).astype(float), native14(relative_targets).astype(float)
    result = np.empty(np.broadcast_shapes(anchor.shape, relative_targets.shape), dtype=np.float64)
    for offset in (0, 7):
        basis = _matrices(anchor[..., offset+3:offset+6])
        result[..., offset:offset+3] = anchor[..., offset:offset+3] + (basis @ relative_targets[..., offset:offset+3, None])[..., 0]
        result[..., offset+3:offset+6] = _vectors(basis @ _matrices(relative_targets[..., offset+3:offset+6]))
        result[..., offset+6] = relative_targets[..., offset+6]
    return result.astype(np.float32)
