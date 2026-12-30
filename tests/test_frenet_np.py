import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.uncertainty.frenet_np import Reference, project, straight_reference

try:
    from src.planner.frenet_wrapper import load_planner

    planner = load_planner()
except ModuleNotFoundError:  # the C++ module is not built
    planner = None

needs_planner = pytest.mark.skipif(planner is None, reason="_frenet_planner is not built")


def _references(rng):
    yield np.array([[0.0, 0.0], [10.0, 0.0]])
    yield straight_reference([3.0, -2.0, 2.4, 10.0])
    angle = np.linspace(0, 1.5, 40)
    yield np.stack([40 * np.sin(angle), 40 * (1 - np.cos(angle))], axis=1)  # left arc
    yield np.cumsum(rng.normal(size=(15, 2)) * 5.0 + [4.0, 0.0], axis=0)  # wiggly


@needs_planner
def test_matches_cpp_cartesian_to_frenet():
    rng = np.random.default_rng(0)
    worst = 0.0
    for points in _references(rng):
        polyline = np.ascontiguousarray(points, dtype=np.float64)
        queries = points.mean(axis=0) + rng.normal(size=(400, 2)) * 30.0
        result = project(queries, points)
        for i, (x, y) in enumerate(queries):
            state = planner.State2D(float(x), float(y), 0.0, 0.0)
            try:
                expected = planner.cartesian_to_frenet(state, polyline)
            except ValueError:
                continue  # beyond the center of curvature; the C++ side refuses it
            worst = max(worst, abs(expected.s - result.s[i]), abs(expected.d - result.d[i]))
            assert expected.kappa == pytest.approx(result.kappa[i], abs=1e-12)
    assert worst < 1e-9


def test_straight_reference_closed_form_and_shapes():
    ref = straight_reference([10.0, 5.0, np.pi / 2, 3.0])
    np.testing.assert_allclose(ref, [[10, -45], [10, 405]], atol=1e-12)
    points = np.array([[[12.0, 5.0], [8.0, 0.0]], [[10.0, -60.0], [10.0, 500.0]]])
    result = project(points, ref)
    assert result.s.shape == (2, 2) and result.tangent.shape == (2, 2, 2)
    np.testing.assert_allclose(result.s, [[50, 45], [-15, 545]], atol=1e-9)  # ends extend
    np.testing.assert_allclose(result.d, [[-2, 2], [0, 0]], atol=1e-9)  # left is positive
    np.testing.assert_allclose(result.normal[0, 0], [-1, 0], atol=1e-12)
    assert (result.kappa == 0).all()


def test_reference_validation_and_curvature():
    with pytest.raises(ValueError):
        Reference.from_points([[0, 0]])
    with pytest.raises(ValueError):
        Reference.from_points([[0, 0], [0, 0]])
    angle = np.linspace(0, 1.0, 50)
    arc = Reference.from_points(np.stack([20 * np.sin(angle), 20 * (1 - np.cos(angle))], 1))
    np.testing.assert_allclose(arc.curvature, 1 / 20, rtol=1e-3)
