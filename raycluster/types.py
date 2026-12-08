"""Shared NumPy array type aliases and shape-coercion helpers."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Float64Array = NDArray[np.float64]
Float32Array = NDArray[np.float32]
Int64Array = NDArray[np.int64]
Int32Array = NDArray[np.int32]
BoolMask = NDArray[np.bool_]
UInt8Image = NDArray[np.uint8]
Points2D = NDArray[np.float64]
Points3D = NDArray[np.float64]
Mat3 = NDArray[np.float64]
Vec3 = NDArray[np.float64]


def as_points2d(values: object) -> Points2D:
    """Coerce ``values`` into a contiguous ``(N, 2)`` float64 array."""
    arr = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    if arr.ndim == 1 and arr.size == 2:
        arr = arr.reshape(1, 2)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"expected (N, 2) points, got shape {arr.shape}")
    return arr


def as_points3d(values: object) -> Points3D:
    """Coerce ``values`` into a contiguous ``(N, 3)`` float64 array."""
    arr = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    if arr.ndim == 1 and arr.size == 3:
        arr = arr.reshape(1, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"expected (N, 3) points, got shape {arr.shape}")
    return arr
