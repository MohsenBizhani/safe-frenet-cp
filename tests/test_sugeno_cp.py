import itertools
import sys
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.planner.frenet_wrapper import FrenetPlannerWrapper, load_planner
from src.uncertainty.sugeno_cp import (
    SugenoConformalCalibrator,
    SugenoWeighting,
    conformal_quantile,
    context_features,
    list_scenario_ids,
    main,
    split_train_scenarios,
)

MODES, STEPS = 6, 60


def _history(gap: float, neighbor_speed: float, batch: int = 1):
    """Focal at the origin doing 10 m/s along +x, one neighbor `gap` m ahead."""
    hist = np.zeros((batch, 2, 50, 6))
    time = (np.arange(50) - 49) * 0.1
    for slot, (x0, speed) in enumerate([(0.0, 10.0), (gap, neighbor_speed)]):
        hist[:, slot, :, 0] = x0 + speed * time
        hist[:, slot, :, 2] = speed
        hist[:, slot, :, 4] = 1.0
    return hist, np.ones((batch, 2, 50), dtype=bool)


def _samples(rng, count: int, noise: float = 1.0):
    """Exchangeable scenarios: one random mode plus Laplace noise is the truth."""
    hist, mask = _history(20.0, 0.0, count)
    hist[:, 1, :, 0] += rng.uniform(-10.0, 40.0, (count, 1))
    loc = rng.normal(0.0, 5.0, (count, MODES, 1, 2)) * np.linspace(0, 1, STEPS)[:, None]
    scale = rng.uniform(0.2, 1.0, (count, 1, 1, 1)) * np.linspace(0.5, 2.0, STEPS)[:, None]
    scale = np.broadcast_to(scale, loc.shape)
    chosen = rng.integers(MODES, size=count)
    index = np.arange(count)
    truth = loc[index, chosen] + noise * rng.laplace(0.0, scale[index, chosen])
    batch = {
        "agent_hist": hist,
        "agent_hist_mask": mask,
        "focal_fut": truth,
        "focal_fut_mask": np.ones((count, STEPS), dtype=bool),
    }
    return {"loc": loc, "scale": scale}, batch


def test_conformal_quantile_rank():
    scores = np.arange(1.0, 10.0)[::-1]  # 9 scores
    assert conformal_quantile(scores, alpha=0.1) == 9.0
    assert conformal_quantile(scores, alpha=0.5) == 5.0
    assert conformal_quantile(np.append(scores, np.nan), alpha=0.5) == 5.0
    with pytest.raises(ValueError, match="too few"):
        conformal_quantile(scores, alpha=0.05)


@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.3])
def test_empirical_coverage(alpha):
    rng = np.random.default_rng(0)
    calibrator = SugenoConformalCalibrator(alpha=alpha)
    pred, batch = _samples(rng, 5000)
    calibrator.calibrate(calibrator.scores(pred, **batch))

    pred, batch = _samples(rng, 10_000)
    radii = calibrator.radii(pred, batch["agent_hist"], batch["agent_hist_mask"])
    distance = np.linalg.norm(pred["loc"] - batch["focal_fut"][:, None], axis=-1)
    covered = (distance <= radii + 1e-9).all(axis=-1).any(axis=-1)
    assert covered.mean() == pytest.approx(1.0 - alpha, abs=0.025)


def test_scores_skip_invalid_steps():
    calibrator = SugenoConformalCalibrator()
    pred, batch = _samples(np.random.default_rng(1), 3)
    batch["focal_fut_mask"][0, 30:] = False
    batch["focal_fut"][0, 30:] = np.nan
    batch["focal_fut_mask"][1] = False
    scores = calibrator.scores(pred, **batch)
    assert np.isfinite(scores[[0, 2]]).all() and np.isnan(scores[1])


def test_noisier_errors_give_larger_radii():
    quantiles = []
    for noise in (1.0, 2.0):
        calibrator = SugenoConformalCalibrator()
        pred, batch = _samples(np.random.default_rng(2), 500, noise=noise)
        quantiles.append(calibrator.calibrate(calibrator.scores(pred, **batch)))
    assert quantiles[1] > 1.5 * quantiles[0]


def test_radius_scales_with_model_uncertainty_and_context_risk():
    calibrator = SugenoConformalCalibrator()
    calibrator.quantile = 2.0
    pred, _ = _samples(np.random.default_rng(3), 1)
    calm = _history(40.0, 10.0)  # same speed: nobody is closing in
    risky = _history(10.0, 0.0)  # stopped car 10 m ahead

    base = calibrator.radii(pred, *calm)
    wider = calibrator.radii({"scale": 2.0 * pred["scale"]}, *calm)
    np.testing.assert_allclose(wider, 2.0 * base)
    assert (calibrator.radii(pred, *risky) > base).all()


def test_context_features():
    ttc, closing, curvature = context_features(*_history(20.0, 0.0))[0]
    assert (ttc, closing, curvature) == pytest.approx((2.0, 10.0, 0.0))

    hist, mask = _history(20.0, 0.0)
    mask[:, 1] = False
    heading = np.linspace(-0.49, 0.0, 50)  # 0.1 rad per second at 10 m/s
    hist[:, 0, :, 4], hist[:, 0, :, 5] = np.cos(heading), np.sin(heading)
    ttc, closing, curvature = context_features(hist, mask)[0]
    assert np.isinf(ttc) and closing == 0.0
    assert curvature == pytest.approx(0.01)


def test_sugeno_weight_is_monotone_in_every_cue():
    ttc = np.linspace(8.0, 0.5, 9)  # decreasing TTC is increasing risk
    closing = np.linspace(0.0, 12.0, 9)
    curvature = np.linspace(0.0, 0.15, 9)
    grid = np.stack(np.meshgrid(ttc, closing, curvature, indexing="ij"), axis=-1)
    weight = SugenoWeighting()(grid.reshape(-1, 3)).reshape(9, 9, 9)
    for axis in range(3):
        assert (np.diff(weight, axis=axis) >= -1e-12).all()
    assert weight.min() == pytest.approx(1.0) and weight.max() == pytest.approx(2.0)


Box = namedtuple("Box", "s d half_s half_d radius t_start t_end")


def _fake_module():
    """Stands in for the C++ module on a straight reference along +x from x = 0."""
    return SimpleNamespace(
        State2D=lambda x, y, yaw, v: SimpleNamespace(x=x, y=y, yaw=yaw, v=v),
        ObstacleBox=Box,
        cartesian_to_frenet=lambda state, ref: SimpleNamespace(s=state.x, d=state.y, kappa=0.0),
    )


def test_ego_too_far_from_reference_is_rejected():
    wrapper = FrenetPlannerWrapper([[0.0, 0.0], [100.0, 0.0]], module=_fake_module())
    with pytest.raises(ValueError, match="too far"):
        wrapper.plan((0.0, 5.0, 0.0, 10.0), [])


def test_plan_converts_states_and_passes_metadata_through():
    module = _fake_module()
    calls = {}

    def plan_slack_aware_sa(start, obstacles, config):
        calls.update(start=start, obstacles=obstacles, config=config)
        return SimpleNamespace(
            best_trajectory=[start], feasible=False, slack_violation=0.25, cost=7.0
        )

    module.PlannerConfig = lambda: "default config"
    module.plan_slack_aware_sa = plan_slack_aware_sa
    module.frenet_to_cartesian = lambda p, ref: SimpleNamespace(x=p.s, y=p.d, yaw=0.0, v=3.0)
    wrapper = FrenetPlannerWrapper(np.array([[0, 0], [100, 0]], dtype=np.int32), module=module)
    assert wrapper.reference.dtype == np.float64 and wrapper.reference.flags.c_contiguous

    boxes = [Box(1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 6.0)]
    for ego in ((4.0, 1.0, 0.0, 3.0), module.State2D(4.0, 1.0, 0.0, 3.0)):
        out = wrapper.plan(ego, boxes)
        assert calls["obstacles"] is boxes and calls["config"] == "default config"
        np.testing.assert_allclose(out.trajectory, [[4.0, 1.0, 0.0, 3.0]])
        np.testing.assert_allclose(out.frenet, [[4.0, 1.0]])
        assert (out.feasible, out.slack_violation, out.cost) == (False, 0.25, 7.0)


def test_prediction_to_boxes():
    wrapper = FrenetPlannerWrapper([[0.0, 0.0], [100.0, 0.0]], module=_fake_module())
    near = np.stack([np.arange(20.0, 30.0), np.zeros(10)], axis=1)
    far = near + [0.0, 50.0]  # cannot reach the ego's corridor
    radii = np.tile(np.linspace(0.1, 1.0, 10), (2, 1))

    boxes = wrapper.obstacles_from_prediction(np.stack([near, far]), radii, window=5)

    assert len(boxes) == 2
    # x = 19 at t = 0 (extrapolated); neighbors share the step at t = 0.5 s.
    assert boxes[0] == pytest.approx((21.5, 0.0, 2.5 + 4.7, 2.0, 0.5, 0.0, 0.5))
    assert boxes[1] == pytest.approx((26.5, 0.0, 2.5 + 4.7, 2.0, 1.0, 0.5, 1.0))


@pytest.mark.parametrize("window", [1, 5, 7, 100])
def test_box_windows_cover_the_timeline_without_gaps(window):
    wrapper = FrenetPlannerWrapper([[0.0, 0.0], [100.0, 0.0]], module=_fake_module())
    loc = np.stack([np.linspace(11.0, 70.0, STEPS), np.zeros(STEPS)], axis=1)[None]
    boxes = wrapper.obstacles_from_prediction(loc, np.ones((1, STEPS)), window=window)

    assert len(boxes) == -(-STEPS // window)
    assert boxes[0].t_start == 0.0 and boxes[-1].t_end == pytest.approx(6.0)
    for before, after in itertools.pairwise(boxes):
        assert before.t_end == pytest.approx(after.t_start)
    for step, x in enumerate(loc[0, :, 0]):
        time = (step + 1) * 0.1
        assert any(
            box.t_start - 1e-9 <= time <= box.t_end + 1e-9 and abs(x - box.s) <= box.half_s
            for box in boxes
        )


def test_train_split_is_disjoint_complete_and_stable():
    ids = [f"scenario-{i}" for i in range(2000)]
    fit, calibration = split_train_scenarios(ids, calibration_fraction=0.2)
    assert not set(fit) & set(calibration)
    assert sorted(fit + calibration) == sorted(ids)
    assert len(calibration) / len(ids) == pytest.approx(0.2, abs=0.04)
    assert split_train_scenarios(reversed(ids), 0.2) == (fit, calibration)
    # A subset keeps every id on the same side.
    sub_fit, sub_calibration = split_train_scenarios(ids[:500], 0.2)
    assert set(sub_fit) <= set(fit) and set(sub_calibration) <= set(calibration)


def test_split_cli_on_a_train_layout(tmp_path):
    ids = [f"id{i:03d}" for i in range(100)]
    for scenario_id in ids:
        folder = tmp_path / "train" / scenario_id
        folder.mkdir(parents=True)
        (folder / f"scenario_{scenario_id}.parquet").touch()  # only names are read
    assert list_scenario_ids(tmp_path / "train") == ids

    main([f"--train-dir={tmp_path / 'train'}", f"--out-dir={tmp_path / 'splits'}"])
    written = [
        (tmp_path / "splits" / name).read_text(encoding="utf-8").split()
        for name in ("train_fit.csv", "train_calibration.csv")
    ]
    assert all(lines[0] == "scenario_id" for lines in written)
    assert sorted(written[0][1:] + written[1][1:]) == ids
    assert not set(written[0][1:]) & set(written[1][1:])


@pytest.fixture
def planner_wrapper():
    try:
        module = load_planner()
    except ModuleNotFoundError as error:
        pytest.skip(str(error))
    return FrenetPlannerWrapper([[-10.0, 0.0], [200.0, 0.0]], module=module)


def _plan_around_parked_agent(wrapper, radius: float):
    loc = np.tile([40.0, 0.0], (MODES, STEPS, 1))
    boxes = wrapper.obstacles_from_prediction(loc, np.full((MODES, STEPS), radius))
    return wrapper.plan((0.0, 0.0, 0.0, 10.0), boxes)


def test_planner_free_road(planner_wrapper):
    out = planner_wrapper.plan((0.0, 0.0, 0.0, 10.0), [])
    assert out.feasible and out.slack_violation == 0.0
    assert out.trajectory.shape == (61, 4) and out.frenet.shape == (61, 2)
    np.testing.assert_allclose(out.trajectory[-1], [60.0, 0.0, 0.0, 10.0], atol=1e-6)


def test_planner_avoids_small_tube(planner_wrapper):
    out = _plan_around_parked_agent(planner_wrapper, radius=0.5)
    assert out.feasible and out.slack_violation == pytest.approx(0.0, abs=1e-9)


def test_planner_stops_when_tube_blocks_the_lane(planner_wrapper):
    # half_width + radius = 4 m exceeds the 3.5 m lateral limit, so no way past.
    out = _plan_around_parked_agent(planner_wrapper, radius=2.0)
    assert out.feasible
    assert out.trajectory[:, 0].max() < 35.0


def test_planner_reports_slack_for_oversized_tube(planner_wrapper):
    large = _plan_around_parked_agent(planner_wrapper, radius=60.0)
    larger = _plan_around_parked_agent(planner_wrapper, radius=80.0)
    assert not large.feasible and not larger.feasible
    assert 0.0 < large.slack_violation < larger.slack_violation


def _wall(wrapper, t_start: float, t_end: float):
    """A box across the whole road, 25 m ahead of an ego starting at x = 0."""
    s = wrapper.to_frenet((25.0, 0.0, 0.0, 0.0)).s
    return wrapper.module.ObstacleBox(s, 0.0, 1.0, 6.0, 1.0, t_start, t_end)


@pytest.mark.parametrize("window", [(0.0, 1.0), (7.0, 9.0)])
def test_non_overlapping_window_does_not_affect_the_plan(planner_wrapper, window):
    # At 10 m/s the ego is inside the box's reach from about t = 2.3 s to 2.7 s.
    out = planner_wrapper.plan((0.0, 0.0, 0.0, 10.0), [_wall(planner_wrapper, *window)])
    assert out.feasible and out.slack_violation == 0.0
    np.testing.assert_allclose(out.trajectory[-1, :2], [60.0, 0.0], atol=1e-6)


def test_overlapping_window_triggers_avoidance(planner_wrapper):
    out = planner_wrapper.plan((0.0, 0.0, 0.0, 10.0), [_wall(planner_wrapper, 0.0, 6.0)])
    assert out.feasible
    assert out.trajectory[:, 0].max() < 23.0


def test_active_window_around_the_ego_reports_slack(planner_wrapper):
    s = planner_wrapper.to_frenet((0.0, 0.0, 0.0, 0.0)).s
    box = planner_wrapper.module.ObstacleBox(s, 0.0, 1.0, 6.0, 0.5, 0.0, 0.5)
    out = planner_wrapper.plan((0.0, 0.0, 0.0, 10.0), [box])
    assert not out.feasible and out.slack_violation > 0.0
