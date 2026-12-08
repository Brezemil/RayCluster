# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Open3D adapter: centered Float32 Embree raycasting scene."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d  # type: ignore[import-untyped]

from raycluster.types import (
    BoolMask,
    Float64Array,
    Int64Array,
    Points3D,
    Vec3,
    as_points3d,
)


class MeshScene:
    """Raycasting scene wrapping an Open3D triangle mesh with float64 midpoint centering."""

    def __init__(self, mesh_or_path: Path | str | tuple[Points3D, Int64Array]) -> None:
        if isinstance(mesh_or_path, (Path, str)):
            p = Path(mesh_or_path)
            if not p.exists():
                raise FileNotFoundError(f"Mesh file not found: {p}")
            tmesh_raw: Any = o3d.t.io.read_triangle_mesh(p)  # type: ignore[arg-type]
            v_arr = tmesh_raw.vertex.positions.numpy()
            t_arr = tmesh_raw.triangle.indices.numpy()
            self._vertices: Points3D = np.ascontiguousarray(v_arr.astype(np.float64))
            self._triangles: Int64Array = np.ascontiguousarray(t_arr.astype(np.int64))
        else:
            verts, tris = mesh_or_path
            self._vertices = as_points3d(verts)
            self._triangles = np.ascontiguousarray(np.asarray(tris, dtype=np.int64))

        if len(self._vertices) > 0:
            self._origin_shift: Vec3 = np.ascontiguousarray(
                0.5 * (np.min(self._vertices, axis=0) + np.max(self._vertices, axis=0))
            )
        else:
            self._origin_shift = np.zeros(3, dtype=np.float64)

        centered_v = np.ascontiguousarray(
            (self._vertices - self._origin_shift[None, :]).astype(np.float32)
        )
        v_tensor: Any = o3d.core.Tensor.from_numpy(centered_v)
        t_tensor: Any = o3d.core.Tensor.from_numpy(self._triangles)
        tmesh: Any = o3d.t.geometry.TriangleMesh(v_tensor, t_tensor)
        self._scene: Any = o3d.t.geometry.RaycastingScene()
        self._scene.add_triangles(tmesh)

    @property
    def vertices(self) -> Points3D:
        return self._vertices

    @property
    def triangles(self) -> Int64Array:
        return self._triangles

    @property
    def bounds(self) -> tuple[Vec3, Vec3]:
        if len(self._vertices) == 0:
            z: Vec3 = np.zeros(3, dtype=np.float64)
            return z, z
        return (
            np.ascontiguousarray(np.min(self._vertices, axis=0)),
            np.ascontiguousarray(np.max(self._vertices, axis=0)),
        )

    @property
    def diagonal(self) -> float:
        mn, mx = self.bounds
        return float(np.linalg.norm(mx - mn))

    def cast_rays(self, origins: Points3D, directions: Points3D) -> Float64Array:
        """Cast world rays against the centered Embree BVH scene and return hit distances."""
        orig = as_points3d(origins)
        dirs = as_points3d(directions)
        if len(orig) != len(dirs):
            raise ValueError(f"Origins ({len(orig)}) and directions ({len(dirs)}) must match")
        n = len(orig)
        t_hit: Float64Array = np.full(n, np.inf, dtype=np.float64)
        if n == 0:
            return t_hit

        dir_norms = np.linalg.norm(dirs, axis=1)
        valid_mask: BoolMask = (
            np.isfinite(orig).all(axis=1) & np.isfinite(dirs).all(axis=1) & (dir_norms > 1e-12)
        )
        if not bool(valid_mask.any()):
            return t_hit

        orig_shifted = (orig[valid_mask] - self._origin_shift[None, :]).astype(np.float32)
        dirs_unit = (dirs[valid_mask] / dir_norms[valid_mask, None]).astype(np.float32)
        rays = np.ascontiguousarray(np.column_stack([orig_shifted, dirs_unit]))
        ans: dict[str, Any] = self._scene.cast_rays(o3d.core.Tensor.from_numpy(rays))
        t_hit[valid_mask] = ans["t_hit"].numpy().astype(np.float64)
        return t_hit


def save_mesh(path: Path, vertices: Points3D, triangles: Int64Array) -> Path:
    """Save vertices and triangle indices to a ``.ply`` or ``.obj`` mesh file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    v_tensor: Any = o3d.core.Tensor.from_numpy(as_points3d(vertices).astype(np.float32))
    t_tensor: Any = o3d.core.Tensor.from_numpy(
        np.ascontiguousarray(np.asarray(triangles, dtype=np.int64))
    )
    tmesh: Any = o3d.t.geometry.TriangleMesh(v_tensor, t_tensor)
    o3d.t.io.write_triangle_mesh(path, tmesh)  # type: ignore[arg-type]
    return path
