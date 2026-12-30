"""Vectorized NumPy version of the C++ ``cartesian_to_frenet`` projection (task M1.1).

The arithmetic follows ``frenet_planner.cpp`` operation by operation (segment
headings from ``atan2``, tangents from ``cos``/``sin`` of the heading, the first
segment extended backwards and the last forwards, the first segment winning
ties, ``d`` positive to the left), so ``s`` and ``d`` agree with the C++ module to
rounding error. ``tests/test_frenet_np.py`` checks this against the compiled module.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Reference:
    """Precomputed segment data of a reference polyline (``[N, 2]``, N >= 2)."""

    points: np.ndarray  # [N, 2]
    length: np.ndarray  # [N-1]
    start_s: np.ndarray  # [N-1]
    heading: np.ndarray  # [N-1]
    tangent: np.ndarray  # [N-1, 2] = (cos heading, sin heading)
    curvature: np.ndarray  # [N] per vertex, as in the C++ Reference

    @classmethod
    def from_points(cls, points) -> Reference:
        points = np.ascontiguousarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
            raise ValueError("reference must have shape (N, 2) with N >= 2")
        if not np.isfinite(points).all():
            raise ValueError("reference must be finite")
        delta = np.diff(points, axis=0)
        length = np.hypot(delta[:, 0], delta[:, 1])
        if (length <= 1e-9).any():
            raise ValueError("reference has repeated consecutive points")
        heading = np.arctan2(delta[:, 1], delta[:, 0])
        start_s = np.concatenate([[0.0], np.cumsum(length)[:-1]])
        curvature = np.zeros(len(points))
        if len(points) > 2:
            turn = np.remainder(np.diff(heading) + np.pi, 2 * np.pi) - np.pi
            curvature[1:-1] = turn / (0.5 * (length[1:] + length[:-1]))
            curvature[0], curvature[-1] = curvature[1], curvature[-2]
        tangent = np.stack([np.cos(heading), np.sin(heading)], axis=1)
        return cls(points, length, start_s, heading, tangent, curvature)

    def curvature_at(self, segment: np.ndarray, s: np.ndarray) -> np.ndarray:
        t = np.clip((s - self.start_s[segment]) / self.length[segment], 0.0, 1.0)
        return (1.0 - t) * self.curvature[segment] + t * self.curvature[segment + 1]


@dataclass(frozen=True)
class Projection:
    s: np.ndarray
    d: np.ndarray
    segment: np.ndarray  # int64, index of the closest segment
    tangent: np.ndarray  # [..., 2] unit tangent of that segment
    kappa: np.ndarray  # reference curvature at s

    @property
    def normal(self) -> np.ndarray:
        """Left normal of the tangent."""
        return np.stack([-self.tangent[..., 1], self.tangent[..., 0]], axis=-1)


def project(points, reference: Reference | np.ndarray, chunk: int = 1 << 16) -> Projection:
    """Project ``[..., 2]`` points onto the reference; same semantics as the C++ module."""
    ref = reference if isinstance(reference, Reference) else Reference.from_points(reference)
    points = np.asarray(points, dtype=np.float64)
    shape = points.shape[:-1]
    flat = points.reshape(-1, 2)
    num_segments = len(ref.length)
    s = np.empty(len(flat))
    d = np.empty(len(flat))
    segment = np.empty(len(flat), dtype=np.int64)
    low = np.where(np.arange(num_segments) > 0, 0.0, -np.inf)
    high = np.where(np.arange(num_segments) + 1 < num_segments, ref.length, np.inf)
    tx, ty = ref.tangent[:, 0], ref.tangent[:, 1]
    for begin in range(0, len(flat), chunk):
        p = flat[begin : begin + chunk]
        rx = p[:, None, 0] - ref.points[None, :-1, 0]
        ry = p[:, None, 1] - ref.points[None, :-1, 1]
        along = np.minimum(np.maximum(rx * tx + ry * ty, low), high)
        distance = np.hypot(rx - along * tx, ry - along * ty)
        best = np.argmin(distance, axis=1)  # first minimum, like the strict < in C++
        rows = np.arange(len(p))
        dist = distance[rows, best]
        cross = tx[best] * ry[rows, best] - ty[best] * rx[rows, best]
        s[begin : begin + chunk] = ref.start_s[best] + along[rows, best]
        d[begin : begin + chunk] = np.where(cross >= 0.0, dist, -dist)
        segment[begin : begin + chunk] = best
    kappa = ref.curvature_at(segment, s)
    return Projection(
        s.reshape(shape),
        d.reshape(shape),
        segment.reshape(shape),
        ref.tangent[segment].reshape(*shape, 2),
        kappa.reshape(shape),
    )


def straight_reference(ego_state, behind_m: float = 50.0, ahead_m: float = 400.0) -> np.ndarray:
    """The M0–M4 ego reference: a straight line along the AV heading (``evaluate_planner``)."""
    x, y, yaw = (float(value) for value in np.asarray(ego_state, dtype=np.float64)[:3])
    direction = np.array([np.cos(yaw), np.sin(yaw)])
    return np.array([x, y]) + np.outer([-behind_m, ahead_m], direction)
