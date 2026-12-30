import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.planner.frenet_wrapper import MAX_LATERAL_OFFSET_M, FrenetPlannerWrapper, load_planner

try:
    MODULE = load_planner()
except ModuleNotFoundError:
    MODULE = None

pytestmark = pytest.mark.skipif(MODULE is None, reason="_frenet_planner is not built")
K, T = 2, 60


@pytest.fixture
def wrapper():
    return FrenetPlannerWrapper([[-10.0, 0.0], [300.0, 0.0]], module=MODULE)


def _fields(box):
    return (box.s, box.d, box.half_s, box.half_d, box.radius, box.t_start, box.t_end)


def test_frenet_boxes_add_footprint_and_skip_nan(wrapper):
    boxes = np.array([[50.0, 1.0, 3.0, 0.5, 0.0, 0.5], [np.nan] * 6])
    (box,) = wrapper.obstacles_from_frenet_boxes(boxes, half_length=4.7, half_width=2.0)
    assert _fields(box) == pytest.approx((50.0, 1.0, 7.7, 2.5, 0.0, 0.0, 0.5))


def test_frenet_box_reach_filter_uses_the_whole_extent(wrapper):
    # |d| - (half_d + half_width) = 10 - 4.5 = 5.5 > 3.5: unreachable, dropped.
    far = [[50.0, 10.0, 1.0, 2.5, 0.0, 1.0]]
    assert wrapper.obstacles_from_frenet_boxes(far) == []
    # A long lateral extent keeps a box whose center is far away.
    wide = [[50.0, 10.0, 1.0, 10.0 - MAX_LATERAL_OFFSET_M - 2.0 + 0.1, 0.0, 1.0]]
    assert len(wrapper.obstacles_from_frenet_boxes(wide)) == 1
    with pytest.raises(ValueError):
        wrapper.obstacles_from_frenet_boxes([[50.0, 0.0, -1.0, 1.0, 0.0, 1.0]])


def test_rectangles_match_prediction_window_layout(wrapper):
    loc = np.zeros((K, T, 2))
    loc[..., 0] = 40.0 + (np.arange(T) + 1) * 1.0
    half = np.ones((K, T, 2)) * [0.5, 0.2]
    axes = np.tile([1.0, 0.0], (K, T, 1))
    rect = wrapper.obstacles_from_rectangles(loc, half, axes, half_length=4.7, half_width=2.0)
    disc = wrapper.obstacles_from_prediction(loc, np.zeros((K, T)), half_length=4.7, half_width=2.0)
    assert len(rect) == len(disc) == K * 12
    for r, p in zip(rect, disc, strict=True):
        assert (r.t_start, r.t_end) == pytest.approx((p.t_start, p.t_end))
        assert r.s == pytest.approx(p.s) and r.d == pytest.approx(p.d, abs=1e-9)
        # Same centers; the rectangle adds 0.5 m in s and 0.2 m in d.
        assert r.half_s == pytest.approx(p.half_s + 0.5)
        assert r.half_d == pytest.approx(p.half_d + 0.2)
    assert rect[0].t_start == 0.0 and rect[0].s == pytest.approx(
        10.0 + 40.0 + 2.5
    )  # s = x + 10; t = 0 extended


def test_rotated_rectangle_corners_are_contained_exactly(wrapper):
    rng = np.random.default_rng(0)
    loc = np.cumsum(rng.normal(size=(K, T, 2)) * 0.3, axis=1) + [60.0, 0.0]
    half = rng.uniform(0.1, 2.0, size=(K, T, 2))
    angle = rng.uniform(-np.pi, np.pi, size=(K, T))
    axes = np.stack([np.cos(angle), np.sin(angle)], -1)
    boxes = wrapper.obstacles_from_rectangles(loc, half, axes, half_length=0.0, half_width=0.0)
    e1, e2 = axes, np.stack([-axes[..., 1], axes[..., 0]], -1)
    assert len(boxes) == K * 12  # nothing is far enough to be filtered

    def contained(point, time, box):
        # The reference is the x axis: s = x + 10, d = y.
        return (
            box.t_start - 1e-9 <= time <= box.t_end + 1e-9
            and abs(point[0] + 10.0 - box.s) <= box.half_s + 1e-9
            and abs(point[1] - box.d) <= box.half_d + 1e-9
        )

    for k in range(K):
        mode_boxes = boxes[k * 12 : (k + 1) * 12]
        for i in range(T):
            for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                corner = loc[k, i] + a * half[k, i, 0] * e1[k, i] + b * half[k, i, 1] * e2[k, i]
                assert any(contained(corner, (i + 1) * 0.1, box) for box in mode_boxes)


def test_curved_reference_stretches_the_footprint():
    angle = np.linspace(0, 1.2, 80)
    arc = np.stack([50 * np.sin(angle), 50 * (1 - np.cos(angle))], axis=1)  # left turn, R=50
    wrapper = FrenetPlannerWrapper(arc, module=MODULE)
    (inside,) = wrapper.obstacles_from_frenet_boxes([[20.0, 1.0, 0.0, 0.5, 0.0, 1.0]])
    assert inside.half_s > 4.7  # inside of a left curve: longer in s
    (outside,) = wrapper.obstacles_from_frenet_boxes([[20.0, -5.0, 0.0, 0.5, 0.0, 1.0]])
    assert outside.half_s == pytest.approx(4.7)


def test_planner_accepts_the_boxes(wrapper):
    loc = np.zeros((K, T, 2))
    loc[..., 0] = 40.0
    half = np.full((K, T, 2), 0.3)
    axes = np.tile([1.0, 0.0], (K, T, 1))
    boxes = wrapper.obstacles_from_rectangles(loc, half, axes)
    out = wrapper.plan((0.0, 0.0, 0.0, 10.0), boxes)
    assert out.feasible
