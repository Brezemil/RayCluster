"""Camera views, distortion models, damped undistortion, and 3D ray generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from raycluster.types import (
    BoolMask,
    Float64Array,
    Mat3,
    Points2D,
    Points3D,
    Vec3,
    as_points2d,
    as_points3d,
)


class Intrinsics(Protocol):
    """Lens model protocol mapping between pixel coordinates and normalized rays."""

    @property
    def width(self) -> int: ...

    @property
    def height(self) -> int: ...

    def cam_from_img(self, uv: Points2D) -> Points2D | tuple[Points2D, BoolMask]: ...

    def img_from_cam(self, xy: Points2D) -> Points2D | tuple[Points2D, BoolMask]: ...


def _monotonic_radial_limit(
    k1: float,
    k2: float = 0.0,
    k3: float = 0.0,
    k4: float = 0.0,
    max_r: float = 10.0,
) -> float:
    """Smallest positive radius before radial distortion folds over non-monotonically."""
    coeffs = [9.0 * k4, 7.0 * k3, 5.0 * k2, 3.0 * k1, 1.0]
    if all(abs(c) < 1e-15 for c in coeffs[:-1]):
        return max_r
    roots = np.asarray(np.roots(coeffs), dtype=np.complex128)
    mask = (np.abs(np.imag(roots)) < 1e-10) & (np.real(roots) > 0.0)
    if not bool(np.any(mask)):
        return max_r
    r_root = float(np.sqrt(np.min(np.real(roots[mask]))))
    return min(max_r, 0.98 * r_root)


def _monotonic_fisheye_theta_limit(k1: float, k2: float = 0.0) -> float:
    """Maximum incidence angle theta (rad) before fisheye polynomial folds over."""
    coeffs = [5.0 * k2, 3.0 * k1, 1.0]
    if abs(coeffs[0]) < 1e-15 and abs(coeffs[1]) < 1e-15:
        return 1.55
    roots = np.asarray(np.roots(coeffs), dtype=np.complex128)
    mask = (np.abs(np.imag(roots)) < 1e-10) & (np.real(roots) > 0.0)
    if not bool(np.any(mask)):
        return 1.55
    theta_root = float(np.sqrt(np.min(np.real(roots[mask]))))
    return min(1.55, 0.98 * theta_root)


def _effective_max_radius(intr: Intrinsics, max_radius: float) -> float:
    if isinstance(intr, SimpleRadialIntrinsics):
        return min(max_radius, _monotonic_radial_limit(intr.k1))
    if isinstance(intr, OpenCVIntrinsics):
        return min(max_radius, _monotonic_radial_limit(intr.k1, intr.k2, intr.k3, intr.k4))
    if isinstance(intr, FisheyeIntrinsics):
        return min(max_radius, float(np.tan(_monotonic_fisheye_theta_limit(intr.k1, intr.k2))))
    return max_radius


def _corner_radius(intr: Intrinsics) -> float:
    w, h = float(intr.width), float(intr.height)
    border = np.array(
        [
            [0.0, 0.0],
            [w, 0.0],
            [w, h],
            [0.0, h],
            [w / 2.0, 0.0],
            [w, h / 2.0],
            [w / 2.0, h],
            [0.0, h / 2.0],
        ],
        dtype=np.float64,
    )
    res = intr.cam_from_img(border)
    xy = res[0] if isinstance(res, tuple) else res
    norms = np.linalg.norm(xy, axis=1)
    finite_norms = norms[np.isfinite(norms)]
    if len(finite_norms) == 0:
        return _effective_max_radius(intr, 10.0)
    return float(np.max(finite_norms))


def _solve_radial_newton(
    target: Float64Array,
    k1: float,
    k2: float,
    limit: float,
) -> tuple[Float64Array, BoolMask]:
    """Solve x * (1 + k1*x^2 + k2*x^4) = target via damped Newton-Raphson."""
    finite_in = np.isfinite(target)
    target_safe = np.where(finite_in, target, 0.0)
    x = target_safe.copy()
    max_step = 0.5
    tol = 1e-11

    for _ in range(25):
        x2 = x * x
        x4 = x2 * x2
        f = x * (1.0 + k1 * x2 + k2 * x4) - target_safe
        res_norm = np.abs(f)
        active = finite_in & (res_norm > tol)
        if not bool(np.any(active)):
            break
        df = 1.0 + 3.0 * k1 * x2 + 5.0 * k2 * x4
        good_df = active & (np.abs(df) > 1e-12)
        step = np.zeros_like(x)
        step[good_df] = f[good_df] / df[good_df]
        step = np.clip(step, -max_step, max_step)

        x_next = x - step
        for _ in range(4):
            xn2 = x_next * x_next
            xn4 = xn2 * xn2
            f_next = x_next * (1.0 + k1 * xn2 + k2 * xn4) - target_safe
            worse = good_df & (~np.isfinite(f_next) | (np.abs(f_next) > res_norm))
            if not bool(np.any(worse)):
                break
            step = np.where(worse, 0.5 * step, step)
            x_next = x - step

        xn2 = x_next * x_next
        xn4 = xn2 * xn2
        f_try = x_next * (1.0 + k1 * xn2 + k2 * xn4) - target_safe
        accept = good_df & np.isfinite(f_try) & (np.abs(f_try) <= res_norm)
        x = np.where(accept, x_next, x)

    x2_end = x * x
    x4_end = x2_end * x2_end
    res_end = np.abs(x * (1.0 + k1 * x2_end + k2 * x4_end) - target_safe)
    valid: BoolMask = (
        finite_in & np.isfinite(x) & (res_end <= 1e-4) & (np.abs(x) <= limit) & (x >= 0.0)
    )
    return x, np.ascontiguousarray(valid, dtype=np.bool_)


@dataclass(slots=True)
class Pose:
    """Rigid 3D camera pose (world-to-camera rotation ``R`` and translation ``t``)."""

    R: Mat3
    t: Vec3

    @property
    def center(self) -> Vec3:
        """Camera optical center in world coordinates."""
        return np.ascontiguousarray(-(self.R.T @ self.t))

    def cam_from_world(self, pts_world: Points3D) -> Points3D:
        pts = as_points3d(pts_world)
        return np.ascontiguousarray(pts @ self.R.T + self.t)

    def world_from_cam(self, pts_cam: Points3D) -> Points3D:
        pts = as_points3d(pts_cam)
        return np.ascontiguousarray((pts - self.t) @ self.R)


@dataclass(slots=True)
class View:
    """Registered camera view pairing filename, 3D pose, and lens intrinsics."""

    name: str
    R: Mat3
    t: Vec3
    intrinsics: Intrinsics
    image_id: int = -1
    domain_scale: float = 1.25
    _max_radius: float = field(default=-1.0, init=False, repr=False)

    @property
    def pose(self) -> Pose:
        return Pose(R=self.R, t=self.t)

    @property
    def width(self) -> int:
        return self.intrinsics.width

    @property
    def height(self) -> int:
        return self.intrinsics.height

    @property
    def center(self) -> Vec3:
        return self.pose.center

    @property
    def max_radius(self) -> float:
        if self._max_radius < 0.0:
            self._max_radius = _corner_radius(self.intrinsics) * self.domain_scale
        return self._max_radius

    def pixel_rays(self, uv: Points2D) -> tuple[Points3D, Points3D]:
        """Compute world-space ray origins and unit directions through continuous pixels ``uv``."""
        pts = as_points2d(uv)
        if len(pts) == 0:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
        res = self.intrinsics.cam_from_img(pts)
        if isinstance(res, tuple):
            xy, valid_mask = res
            xy = xy.copy()
            if not bool(valid_mask.all()):
                xy[~valid_mask] = np.nan
        else:
            xy = res
        d_cam = np.column_stack([xy, np.ones(len(xy), dtype=np.float64)])
        norms = np.linalg.norm(d_cam, axis=1, keepdims=True)
        ok = np.isfinite(norms[:, 0]) & (norms[:, 0] > 1e-12)
        d_cam_norm = np.full_like(d_cam, np.nan)
        if bool(np.any(ok)):
            d_cam_norm[ok] = d_cam[ok] / norms[ok]
        d_world = d_cam_norm @ self.R
        origins = np.broadcast_to(self.center, d_world.shape).copy()
        return origins, np.ascontiguousarray(d_world)

    def project(
        self, points: Points3D, *, enforce_fov_domain: bool = True
    ) -> tuple[Points2D, BoolMask]:
        """Project 3D world points into pixels with cheirality and monotonic radial checks."""
        cam = self.pose.cam_from_world(points)
        z = cam[:, 2]
        valid: BoolMask = np.asarray(z > 1e-9, dtype=np.bool_)
        xy = np.full((len(cam), 2), np.nan, dtype=np.float64)
        xy[valid] = cam[valid, :2] / z[valid, None]
        r = np.linalg.norm(np.nan_to_num(xy, nan=np.inf), axis=1)
        limit = _effective_max_radius(
            self.intrinsics, self.max_radius if enforce_fov_domain else 10.0
        )
        valid &= r <= limit
        uv = np.full((len(cam), 2), np.nan, dtype=np.float64)
        if bool(valid.any()):
            res = self.intrinsics.img_from_cam(xy[valid])
            if isinstance(res, tuple):
                uv[valid] = res[0]
                valid[valid] &= res[1]
            else:
                uv[valid] = res
        valid &= np.isfinite(uv).all(axis=1)
        return uv, valid


@dataclass(frozen=True, slots=True)
class PinholeIntrinsics:
    """Distortion-free pinhole intrinsics."""

    fx: float
    fy: float
    cx: float
    cy: float
    w: int
    h: int

    @property
    def width(self) -> int:
        return self.w

    @property
    def height(self) -> int:
        return self.h

    def cam_from_img(self, uv: Points2D) -> Points2D:
        pts = as_points2d(uv)
        return np.column_stack([(pts[:, 0] - self.cx) / self.fx, (pts[:, 1] - self.cy) / self.fy])

    def img_from_cam(self, xy: Points2D) -> Points2D:
        pts = as_points2d(xy)
        return np.column_stack([pts[:, 0] * self.fx + self.cx, pts[:, 1] * self.fy + self.cy])


@dataclass(frozen=True, slots=True)
class SimpleRadialIntrinsics:
    """Single-focal radial distortion model (k1)."""

    focal: float
    cx: float
    cy: float
    k1: float
    width: int
    height: int

    @property
    def fx(self) -> float:
        return self.focal

    @property
    def fy(self) -> float:
        return self.focal

    def cam_from_img(self, uv: Points2D) -> Points2D:
        pts = as_points2d(uv)
        if len(pts) == 0:
            return np.zeros((0, 2), dtype=np.float64)
        xd = (pts[:, 0] - self.cx) / self.focal
        yd = (pts[:, 1] - self.cy) / self.focal
        rd = np.hypot(xd, yd)
        r_limit = _monotonic_radial_limit(self.k1)
        r, valid = _solve_radial_newton(rd, self.k1, 0.0, r_limit)
        scale = np.where(rd > 1e-8, r / np.where(rd > 1e-8, rd, 1.0), 1.0)
        xy = as_points2d(np.column_stack([xd * scale, yd * scale]))
        if not bool(valid.all()):
            xy[~valid] = np.nan
        return xy

    def img_from_cam(self, xy: Points2D) -> Points2D:
        pts = as_points2d(xy)
        if len(pts) == 0:
            return np.zeros((0, 2), dtype=np.float64)
        xn, yn = pts[:, 0], pts[:, 1]
        radial = 1.0 + self.k1 * (xn * xn + yn * yn)
        return as_points2d(
            np.column_stack(
                [self.focal * (xn * radial) + self.cx, self.focal * (yn * radial) + self.cy]
            )
        )


@dataclass(frozen=True, slots=True)
class OpenCVIntrinsics:
    """Brown-Conrady / OpenCV perspective camera model (k1, k2, p1, p2, k3)."""

    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    k2: float
    p1: float
    p2: float
    width: int
    height: int
    k3: float = 0.0
    k4: float = 0.0
    b2: float = 0.0

    def _residual(
        self,
        xn: Float64Array,
        yn: Float64Array,
        xd: Float64Array,
        yd: Float64Array,
    ) -> tuple[Float64Array, Float64Array]:
        r2 = xn * xn + yn * yn
        r4 = r2 * r2
        r6 = r4 * r2
        r8 = r4 * r4
        radial = 1.0 + self.k1 * r2 + self.k2 * r4 + self.k3 * r6 + self.k4 * r8
        dx = 2.0 * self.p1 * xn * yn + self.p2 * (r2 + 2.0 * xn * xn)
        dy = self.p1 * (r2 + 2.0 * yn * yn) + 2.0 * self.p2 * xn * yn
        return xn * radial + dx - xd, yn * radial + dy - yd

    def cam_from_img(self, uv: Points2D) -> Points2D:
        pts = as_points2d(uv)
        if len(pts) == 0:
            return np.zeros((0, 2), dtype=np.float64)
        yd = (pts[:, 1] - self.cy) / self.fy
        xd = (pts[:, 0] - self.cx - self.b2 * yd) / self.fx
        finite_in = np.isfinite(xd) & np.isfinite(yd)
        xd_safe = np.where(finite_in, xd, 0.0)
        yd_safe = np.where(finite_in, yd, 0.0)
        xn = xd_safe.copy()
        yn = yd_safe.copy()
        r_limit = _monotonic_radial_limit(self.k1, self.k2, self.k3, self.k4)
        max_step = 0.5
        tol = 1e-11

        for _ in range(25):
            r2 = xn * xn + yn * yn
            r4 = r2 * r2
            r6 = r4 * r2
            r8 = r4 * r4
            radial = 1.0 + self.k1 * r2 + self.k2 * r4 + self.k3 * r6 + self.k4 * r8
            drad_dr2 = self.k1 + 2.0 * self.k2 * r2 + 3.0 * self.k3 * r4 + 4.0 * self.k4 * r6
            dx = 2.0 * self.p1 * xn * yn + self.p2 * (r2 + 2.0 * xn * xn)
            dy = self.p1 * (r2 + 2.0 * yn * yn) + 2.0 * self.p2 * xn * yn

            fx_val = xn * radial + dx - xd_safe
            fy_val = yn * radial + dy - yd_safe
            res_norm = np.hypot(fx_val, fy_val)
            active = finite_in & (res_norm > tol)
            if not bool(np.any(active)):
                break

            j00 = radial + 2.0 * xn * xn * drad_dr2 + 2.0 * self.p1 * yn + 6.0 * self.p2 * xn
            j01 = 2.0 * xn * yn * drad_dr2 + 2.0 * self.p1 * xn + 2.0 * self.p2 * yn
            j11 = radial + 2.0 * yn * yn * drad_dr2 + 6.0 * self.p1 * yn + 2.0 * self.p2 * xn

            det = j00 * j11 - j01 * j01
            good_det = active & (np.abs(det) > 1e-12)
            step_x = np.zeros_like(xn)
            step_y = np.zeros_like(yn)
            step_x[good_det] = (
                j11[good_det] * fx_val[good_det] - j01[good_det] * fy_val[good_det]
            ) / det[good_det]
            step_y[good_det] = (
                -j01[good_det] * fx_val[good_det] + j00[good_det] * fy_val[good_det]
            ) / det[good_det]

            step_norm = np.hypot(step_x, step_y)
            too_big = step_norm > max_step
            if bool(np.any(too_big)):
                cap = np.where(too_big, max_step / np.where(too_big, step_norm, 1.0), 1.0)
                step_x *= cap
                step_y *= cap

            xn_next = xn - step_x
            yn_next = yn - step_y
            for _ in range(4):
                fx_try, fy_try = self._residual(xn_next, yn_next, xd_safe, yd_safe)
                res_try = np.hypot(fx_try, fy_try)
                worse = good_det & (~np.isfinite(res_try) | (res_try > res_norm))
                if not bool(np.any(worse)):
                    break
                step_x = np.where(worse, 0.5 * step_x, step_x)
                step_y = np.where(worse, 0.5 * step_y, step_y)
                xn_next = xn - step_x
                yn_next = yn - step_y

            fx_try, fy_try = self._residual(xn_next, yn_next, xd_safe, yd_safe)
            res_try = np.hypot(fx_try, fy_try)
            accept = good_det & np.isfinite(res_try) & (res_try <= res_norm)
            xn = np.where(accept, xn_next, xn)
            yn = np.where(accept, yn_next, yn)

        fx_end, fy_end = self._residual(xn, yn, xd_safe, yd_safe)
        res_end = np.hypot(fx_end, fy_end)
        r_end = np.hypot(xn, yn)
        valid = finite_in & np.isfinite(r_end) & (res_end <= 1e-4) & (r_end <= r_limit)
        xy = as_points2d(np.column_stack([xn, yn]))
        if not bool(valid.all()):
            xy[~valid] = np.nan
        return xy

    def img_from_cam(self, xy: Points2D) -> Points2D:
        pts = as_points2d(xy)
        if len(pts) == 0:
            return np.zeros((0, 2), dtype=np.float64)
        xn, yn = pts[:, 0], pts[:, 1]
        r2 = xn * xn + yn * yn
        r4 = r2 * r2
        r6 = r4 * r2
        r8 = r4 * r4
        radial = 1.0 + self.k1 * r2 + self.k2 * r4 + self.k3 * r6 + self.k4 * r8
        dx = 2.0 * self.p1 * xn * yn + self.p2 * (r2 + 2.0 * xn * xn)
        dy = self.p1 * (r2 + 2.0 * yn * yn) + 2.0 * self.p2 * xn * yn
        return as_points2d(
            np.column_stack(
                [
                    self.fx * (xn * radial + dx) + self.b2 * (yn * radial + dy) + self.cx,
                    self.fy * (yn * radial + dy) + self.cy,
                ]
            )
        )


@dataclass(frozen=True, slots=True)
class FisheyeIntrinsics:
    """Equidistant fisheye lens model (k1, k2)."""

    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    k2: float
    width: int
    height: int

    def img_from_cam(self, xy: Points2D | Points3D) -> tuple[Points2D, BoolMask] | Points2D:
        pts = np.asarray(xy, dtype=np.float64)
        if len(pts) == 0:
            uv_empty = np.zeros((0, 2), dtype=np.float64)
            return (uv_empty, np.zeros(0, dtype=np.bool_)) if pts.shape[1] == 3 else uv_empty
        is_3d = pts.shape[1] == 3
        if is_3d:
            valid = pts[:, 2] > 1e-6
            z_safe = np.where(valid, pts[:, 2], 1.0)
            xn, yn = pts[:, 0] / z_safe, pts[:, 1] / z_safe
        else:
            valid = np.ones(len(pts), dtype=np.bool_)
            xn, yn = pts[:, 0], pts[:, 1]
        r = np.hypot(xn, yn)
        theta = np.arctan(r)
        valid &= np.isfinite(theta) & (theta <= _monotonic_fisheye_theta_limit(self.k1, self.k2))
        theta2 = theta * theta
        theta_d = theta * (1.0 + self.k1 * theta2 + self.k2 * theta2 * theta2)
        scale = np.where(r > 1e-8, theta_d / np.where(r > 1e-8, r, 1.0), 1.0)
        uv = as_points2d(
            np.column_stack([self.fx * (xn * scale) + self.cx, self.fy * (yn * scale) + self.cy])
        )
        if not bool(valid.all()):
            uv[~valid] = np.nan
        return (uv, valid) if is_3d else uv

    def cam_from_img(self, uv: Points2D) -> tuple[Points2D, BoolMask]:
        pts = as_points2d(uv)
        if len(pts) == 0:
            return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.bool_)
        xd = (pts[:, 0] - self.cx) / self.fx
        yd = (pts[:, 1] - self.cy) / self.fy
        theta_d = np.hypot(xd, yd)
        theta_limit = _monotonic_fisheye_theta_limit(self.k1, self.k2)
        theta, valid = _solve_radial_newton(theta_d, self.k1, self.k2, theta_limit)
        r = np.tan(np.clip(theta, -theta_limit, theta_limit))
        scale = np.where(theta_d > 1e-8, r / np.where(theta_d > 1e-8, theta_d, 1.0), 1.0)
        xy = as_points2d(np.column_stack([xd * scale, yd * scale]))
        if not bool(valid.all()):
            xy[~valid] = np.nan
        return xy, valid


def rodrigues_to_rotmat(rvec: Float64Array) -> Mat3:
    """Convert 3-vector Rodrigues rotation to a 3x3 orthonormal rotation matrix."""
    r = np.asarray(rvec, dtype=np.float64).ravel()
    theta = float(np.linalg.norm(r))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = r / theta
    kx, ky, kz = float(k[0]), float(k[1]), float(k[2])
    k_cross = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    mat = (
        np.eye(3, dtype=np.float64)
        + np.sin(theta) * k_cross
        + (1.0 - np.cos(theta)) * (k_cross @ k_cross)
    )
    return np.ascontiguousarray(mat, dtype=np.float64)


def rotmat_to_rodrigues(R: Mat3) -> Vec3:
    """Convert 3x3 orthonormal rotation matrix to 3-element Rodrigues vector."""
    mat = np.asarray(R, dtype=np.float64)
    tr = float(mat[0, 0] + mat[1, 1] + mat[2, 2])
    theta = float(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))
    if theta < 1e-12:
        return np.zeros(3, dtype=np.float64)
    if theta > np.pi - 1e-6:
        diag = np.array([mat[0, 0], mat[1, 1], mat[2, 2]], dtype=np.float64)
        best = int(np.argmax(diag))
        if best == 0:
            kx = float(np.sqrt(max(0.0, (mat[0, 0] + 1.0) / 2.0)))
            ky = float((mat[0, 1] + mat[1, 0]) / (4.0 * max(kx, 1e-12)))
            kz = float((mat[0, 2] + mat[2, 0]) / (4.0 * max(kx, 1e-12)))
        elif best == 1:
            ky = float(np.sqrt(max(0.0, (mat[1, 1] + 1.0) / 2.0)))
            kx = float((mat[0, 1] + mat[1, 0]) / (4.0 * max(ky, 1e-12)))
            kz = float((mat[1, 2] + mat[2, 1]) / (4.0 * max(ky, 1e-12)))
        else:
            kz = float(np.sqrt(max(0.0, (mat[2, 2] + 1.0) / 2.0)))
            kx = float((mat[0, 2] + mat[2, 0]) / (4.0 * max(kz, 1e-12)))
            ky = float((mat[1, 2] + mat[2, 1]) / (4.0 * max(kz, 1e-12)))
        k = np.array([kx, ky, kz], dtype=np.float64)
        kn = float(np.linalg.norm(k))
        if kn > 1e-12:
            k /= kn
        return np.ascontiguousarray(theta * k, dtype=np.float64)
    s2 = 2.0 * float(np.sin(theta))
    k = np.array(
        [(mat[2, 1] - mat[1, 2]) / s2, (mat[0, 2] - mat[2, 0]) / s2, (mat[1, 0] - mat[0, 1]) / s2],
        dtype=np.float64,
    )
    return np.ascontiguousarray(theta * k, dtype=np.float64)


def look_at(center: Vec3, target: Vec3, up: Vec3) -> tuple[Mat3, Vec3]:
    """Construct COLMAP camera-from-world (R, t) looking from ``center`` towards ``target``."""
    c = np.asarray(center, dtype=np.float64)
    z = np.asarray(target, dtype=np.float64) - c
    z = z / float(np.linalg.norm(z))
    x = np.cross(z, np.asarray(up, dtype=np.float64))
    if float(np.linalg.norm(x)) < 1e-9:
        alt_up = (
            np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(float(z[1])) > 0.9
            else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )
        x = np.cross(z, alt_up)
    x = x / float(np.linalg.norm(x))
    y = np.cross(z, x)
    mat_r = np.stack([x, y, z])
    vec_t = -mat_r @ c
    return np.ascontiguousarray(mat_r), np.ascontiguousarray(vec_t)
