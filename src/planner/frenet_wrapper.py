"""Python front end for the C++ ``_frenet_planner`` module.

All Cartesian inputs (ego state, reference line, predicted trajectories) must be
in one frame. HiVT-Lite predicts in the focal agent's frame at ``t = 49``.

Each ``ObstacleBox`` is active only in its time window on the planner timeline,
where t = 0 is the ego state given to ``plan``. Predictions must start from the
same instant. Nothing is assumed about an agent after its last predicted step.
"""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from types import ModuleType

import numpy as np

from src.uncertainty.cp_variants import extend_to_now, window_bounds
from src.uncertainty.frenet_np import Reference, project

MODULE_NAME = "_frenet_planner"
BUILD_DIR = Path(__file__).resolve().parents[2] / "cpp" / "planner" / "build"
# Must match kMaxLateralOffset in frenet_planner.cpp.
MAX_LATERAL_OFFSET_M = 3.5


def load_planner(build_dir: Path = BUILD_DIR) -> ModuleType:
    """Import ``_frenet_planner`` from ``sys.path`` or the CMake build directory."""
    try:
        return importlib.import_module(MODULE_NAME)
    except ModuleNotFoundError as error:
        if error.name != MODULE_NAME:
            raise

    # Visual Studio generators put the module in a per-configuration folder.
    for folder in (build_dir, build_dir / "Release", build_dir / "RelWithDebInfo"):
        # Only extensions built for this interpreter count.
        if any(folder.glob(MODULE_NAME + suffix) for suffix in EXTENSION_SUFFIXES):
            sys.path.insert(0, str(folder))
            importlib.invalidate_caches()
            return importlib.import_module(MODULE_NAME)

    raise ModuleNotFoundError(
        f"{MODULE_NAME} for this Python was not found in {build_dir}. Build it with:\n"
        "  cmake -S cpp/planner -B cpp/planner/build\n"
        "  cmake --build cpp/planner/build --config Release",
        name=MODULE_NAME,
    )


def _distance_to_reference(points: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Distance from [N, 2] points to the polyline, end segments extended."""
    start = reference[:-1]
    segment = reference[1:] - start
    offset = points[:, None] - start
    fraction = (offset * segment).sum(axis=-1) / (segment**2).sum(axis=-1)
    low = np.zeros(len(segment))
    high = np.ones(len(segment))
    low[0], high[-1] = -np.inf, np.inf
    fraction = np.clip(fraction, low, high)
    return np.linalg.norm(offset - fraction[..., None] * segment, axis=-1).min(axis=1)


@dataclass
class PlanOutput:
    trajectory: np.ndarray  # [N, 4] of (x, y, yaw, v), one row per dt from t = 0
    frenet: np.ndarray  # [N, 2] of (s, d)
    feasible: bool  # check this before following the trajectory
    slack_violation: float  # deepest obstacle penetration, meters
    cost: float


class FrenetPlannerWrapper:
    """Plan along one reference line.

    Args:
        reference: [N, 2] polyline, N >= 2, no repeated consecutive points.
        module: the planner module; loaded with :func:`load_planner` if omitted.
    """

    def __init__(self, reference, module: ModuleType | None = None) -> None:
        self.reference = np.ascontiguousarray(reference, dtype=np.float64)
        if self.reference.ndim != 2 or self.reference.shape[1] != 2 or len(self.reference) < 2:
            raise ValueError("reference must have shape (N, 2) with N >= 2")
        if not np.isfinite(self.reference).all():
            raise ValueError("reference must be finite")
        if (np.linalg.norm(np.diff(self.reference, axis=0), axis=1) <= 1e-9).any():
            raise ValueError("reference has repeated consecutive points")
        self.module = load_planner() if module is None else module
        self._reference_np = Reference.from_points(self.reference)

    def obstacles_from_prediction(
        self,
        loc,
        radii,
        *,
        half_length: float = 4.7,
        half_width: float = 2.0,
        window: int = 5,
        dt: float = 0.1,
    ) -> list:
        """Turn one agent's predicted modes into time-windowed ``ObstacleBox`` objects.

        Args:
            loc: [K, T, 2] predicted positions; step i is at time ``(i + 1) * dt``.
            radii: [K, T] calibrated radii for the same points.
            half_length, half_width: half the ego size plus half the agent size,
                since the planner treats the ego as a point. The defaults fit two
                cars of 4.7 m x 2.0 m aligned with the reference; use
                ``half_length`` for both if the agent may cross the road.
            window: steps covered by one box. 1 gives a box per step; larger values
                give fewer, more conservative boxes.
            dt: seconds between predicted steps.

        Consecutive boxes share their boundary step, so the motion between steps
        is covered. The interval before the first step is covered by extending
        the first two steps back to t = 0 at constant velocity.

        Every mode is kept: dropping one would void the coverage guarantee.
        Points too far from the reference to reach the ego are skipped.
        """
        loc = np.asarray(loc, dtype=np.float64)
        radii = np.asarray(radii, dtype=np.float64)
        if loc.ndim != 3 or loc.shape[2] != 2 or radii.shape != loc.shape[:2]:
            raise ValueError("expected loc [K, T, 2] and radii [K, T]")
        if not (np.isfinite(loc).all() and np.isfinite(radii).all()):
            raise ValueError("loc and radii must be finite")
        if window < 1:
            raise ValueError("window must be at least 1")
        if not dt > 0:
            raise ValueError("dt must be positive")
        if loc.shape[1] == 0:
            return []

        # Prepend the state at t = 0, so that index i is at time i * dt.
        first = 2 * loc[:, :1] - loc[:, 1:2] if loc.shape[1] > 1 else loc[:, :1]
        loc = np.concatenate([first, loc], axis=1)
        radii = np.concatenate([radii[:, :1], radii], axis=1)

        boxes = []
        for mode, mode_radii in zip(loc, radii):
            for begin in range(0, len(mode) - 1, window):
                end = min(begin + window, len(mode) - 1)  # inclusive
                points = mode[begin : end + 1]
                radius = float(mode_radii[begin : end + 1].max())
                reach = MAX_LATERAL_OFFSET_M + radius + np.hypot(half_length, half_width)
                points = points[_distance_to_reference(points, self.reference) <= reach]
                if len(points):
                    times = (begin * dt, end * dt)
                    boxes.append(self._box(points, half_length, half_width, radius, times))
        return boxes

    def _box(
        self,
        points: np.ndarray,
        half_length: float,
        half_width: float,
        radius: float,
        times: tuple[float, float],
    ):
        s_low, s_high, d_low, d_high = [], [], [], []
        for x, y in points:
            state = self.module.State2D(float(x), float(y), 0.0, 0.0)
            point = self.module.cartesian_to_frenet(state, self.reference)
            # On the inside of a curve a given length spans more arc length.
            inner_d = point.d + np.copysign(half_width + radius, point.kappa)
            stretch = 1.0 / max(1.0 - point.kappa * inner_d, 0.2)
            extra = (half_length + radius) * max(stretch - 1.0, 0.0)
            s_low.append(point.s - extra)
            s_high.append(point.s + extra)
            d_low.append(point.d)
            d_high.append(point.d)
        return self.module.ObstacleBox(
            0.5 * (min(s_low) + max(s_high)),
            0.5 * (min(d_low) + max(d_high)),
            0.5 * (max(s_high) - min(s_low)) + half_length,
            0.5 * (max(d_high) - min(d_low)) + half_width,
            radius,
            *times,
        )

    def _stretch(self, s: float, d: float, half_d: float) -> float:
        """The curvature stretch of ``_box``: arc-length factor on the inside of a curve."""
        ref = self._reference_np
        segment = max(int(np.searchsorted(ref.start_s, s, side="right")) - 1, 0)
        kappa = float(ref.curvature_at(np.array([segment]), np.array([s]))[0])
        inner_d = d + np.copysign(half_d, kappa)
        return max(1.0 / max(1.0 - kappa * inner_d, 0.2), 1.0)

    def obstacles_from_frenet_boxes(
        self, boxes, *, half_length: float = 4.7, half_width: float = 2.0
    ) -> list:
        """``ObstacleBox`` objects from planner-frame core boxes (design.md §3.7).

        Args:
            boxes: [..., 6] of (s, d, half_s, half_d, t_start, t_end) in this wrapper's
                reference frame, from ``PlannerFrameCalibrator.boxes``. Rows with NaN
                are skipped.
            half_length, half_width: summed ego and agent half sizes, as in
                :meth:`obstacles_from_prediction`. ``half_length`` gets the same
                curvature stretch as there.

        A box is dropped only if its footprint-inflated lateral extent lies entirely
        outside ``|d| <= MAX_LATERAL_OFFSET_M``, where the ego cannot be.
        """
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 6)
        out = []
        for s, d, half_s, half_d, t_start, t_end in boxes:
            if not np.isfinite([s, d, half_s, half_d, t_start, t_end]).all():
                continue
            if half_s < 0 or half_d < 0 or t_end < t_start:
                raise ValueError("boxes need non-negative half sizes and t_start <= t_end")
            total_d = half_d + half_width
            if abs(d) - total_d > MAX_LATERAL_OFFSET_M:
                continue
            total_s = half_s + half_length * self._stretch(s, d, total_d)
            out.append(self.module.ObstacleBox(s, d, total_s, total_d, 0.0, t_start, t_end))
        return out

    def obstacles_from_rectangles(
        self,
        loc,
        half_extents,
        axes,
        *,
        half_length: float = 4.7,
        half_width: float = 2.0,
        window: int = 5,
        dt: float = 0.1,
    ) -> list:
        """``ObstacleBox`` objects covering oriented rectangles, one per (mode, window).

        Args:
            loc: [K, T, 2] rectangle centers; step i is at time ``(i + 1) * dt``.
            half_extents: [K, T, 2] half sizes along ``axes`` and its left normal.
            axes: [K, T, 2] first rectangle axis (need not be normalized).

        The window layout and the t = 0 extrapolation are those of
        :meth:`obstacles_from_prediction`. Each window's box is the (s, d) bounding
        box of the projected corners of all its rectangles, plus the footprint as in
        :meth:`obstacles_from_frenet_boxes`. Exact on a straight reference; on a
        curved one, corner projection approximates the rectangle's extent.
        """
        loc = np.asarray(loc, dtype=np.float64)
        half = np.asarray(half_extents, dtype=np.float64)
        axes = np.asarray(axes, dtype=np.float64)
        if loc.ndim != 3 or loc.shape[2] != 2 or half.shape != loc.shape or axes.shape != loc.shape:
            raise ValueError("expected loc, half_extents and axes of shape [K, T, 2]")
        if not (np.isfinite(loc).all() and np.isfinite(half).all() and np.isfinite(axes).all()):
            raise ValueError("loc, half_extents and axes must be finite")
        if loc.shape[1] == 0:
            return []
        loc, half, axes = extend_to_now(loc, half, axes)
        e1 = axes / np.maximum(np.linalg.norm(axes, axis=-1, keepdims=True), 1e-12)
        e2 = np.stack([-e1[..., 1], e1[..., 0]], axis=-1)
        signs = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=np.float64)
        corners = (
            loc[:, :, None]
            + signs[None, None, :, :1] * half[:, :, None, :1] * e1[:, :, None]
            + signs[None, None, :, 1:] * half[:, :, None, 1:] * e2[:, :, None]
        )  # [K, T + 1, 4, 2]
        projection = project(corners, self.reference)
        boxes = []
        for mode in range(loc.shape[0]):
            for begin, end in window_bounds(loc.shape[1] - 1, window):
                s = projection.s[mode, begin : end + 1]
                d = projection.d[mode, begin : end + 1]
                boxes.append(
                    [
                        0.5 * (s.max() + s.min()),
                        0.5 * (d.max() + d.min()),
                        0.5 * (s.max() - s.min()),
                        0.5 * (d.max() - d.min()),
                        begin * dt,
                        end * dt,
                    ]
                )
        return self.obstacles_from_frenet_boxes(
            np.array(boxes), half_length=half_length, half_width=half_width
        )

    def to_frenet(self, state):
        """Convert a ``State2D`` or an ``(x, y, yaw, v)`` sequence to a ``FrenetPoint``."""
        if not hasattr(state, "x"):
            state = self.module.State2D(*(float(value) for value in state))
        return self.module.cartesian_to_frenet(state, self.reference)

    def to_cartesian(self, point):
        """Convert a ``FrenetPoint`` to a ``State2D``."""
        return self.module.frenet_to_cartesian(point, self.reference)

    def plan(self, ego, obstacles: list, config=None) -> PlanOutput:
        """Plan from ``ego`` (see :meth:`to_frenet`) around ``obstacles``.

        Raises ValueError for invalid inputs, such as an ego heading against the
        reference direction or starting more than 3.5 m from the reference.
        """
        start = self.to_frenet(ego)
        # obstacles_from_prediction drops points the ego cannot reach from within
        # this offset, so a start outside it could miss obstacles.
        if abs(start.d) > MAX_LATERAL_OFFSET_M:
            raise ValueError(f"ego is {abs(start.d):.1f} m from the reference; too far to plan")
        if config is None:
            config = self.module.PlannerConfig()
        result = self.module.plan_slack_aware_sa(start, obstacles, config)

        states = [self.to_cartesian(point) for point in result.best_trajectory]
        return PlanOutput(
            trajectory=np.array([[s.x, s.y, s.yaw, s.v] for s in states], dtype=np.float64),
            frenet=np.array([[p.s, p.d] for p in result.best_trajectory], dtype=np.float64),
            feasible=bool(result.feasible),
            slack_violation=float(result.slack_violation),
            cost=float(result.cost),
        )
