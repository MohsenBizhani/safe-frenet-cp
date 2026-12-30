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
