import ast
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import audit_map
from test_predictor import FOCAL_ANCHOR, FOCAL_HEADING, _track, _write_scenario

from src.data.av2_map import (
    KIND_CROSSWALK,
    KIND_LANE,
    LANE_TYPE_NONE,
    MARK_DASHED,
    MARK_NONE,
    MARK_OTHER,
    MARK_SOLID,
    NUM_POINTS,
    distance_to_origin,
    element_anchors,
    from_local,
    map_path_for,
    mark_class,
    parse_map,
    read_map_json,
    resample_polyline,
    select_elements,
    to_local,
)
from src.data.scenario import FocalPose, read_focal_pose, to_focal_frame
from src.predictor.dataset import AV2MotionDataset


def _poly(points):
    return [{"x": float(x), "y": float(y), "z": 0.0} for x, y in points]


def _lane(lane_id, left, right, lane_type="VEHICLE", intersection=False, marks=("NONE", "NONE")):
    return {
        "id": lane_id,
        "is_intersection": intersection,
        "lane_type": lane_type,
        "left_lane_boundary": _poly(left),
        "right_lane_boundary": _poly(right),
        "left_lane_mark_type": marks[0],
        "right_lane_mark_type": marks[1],
        "left_neighbor_id": None,
        "right_neighbor_id": None,
        "predecessors": [],
        "successors": [],
    }


def _map_json(lanes, crossings=()):
    return {
        "drivable_areas": {},
        "lane_segments": {str(lane["id"]): lane for lane in lanes},
        "pedestrian_crossings": {str(c["id"]): c for c in crossings},
    }


def _straight_lane(lane_id, x0, x1, y, **kwargs):
    # Boundaries with different point counts, as in real maps.
    left = [(x0, y + 1.75), (0.5 * (x0 + x1), y + 1.75), (x1, y + 1.75)]
    right = [(x0, y - 1.75), (x1, y - 1.75)]
    return _lane(lane_id, left, right, **kwargs)


def test_resample_polyline_is_uniform_in_arc_length():
    out = resample_polyline([(0, 0), (1, 0), (1, 9)], num_points=11)  # length 10
    assert out.shape == (11, 2)
    np.testing.assert_allclose(np.linalg.norm(np.diff(out, axis=0), axis=1), 1.0)
    np.testing.assert_allclose(out[[0, -1]], [(0, 0), (1, 9)])
    np.testing.assert_allclose(resample_polyline([(2, 3)], 4), np.tile([2, 3], (4, 1)))
    np.testing.assert_allclose(resample_polyline([(2, 3), (2, 3)], 3), np.tile([2, 3], (3, 1)))
    with pytest.raises(ValueError):
        resample_polyline(np.zeros((0, 2)))


def test_mark_classes():
    assert mark_class("NONE") == MARK_NONE
    assert mark_class("DASHED_WHITE") == mark_class("DOUBLE_DASH_YELLOW") == MARK_DASHED
    assert mark_class("SOLID_YELLOW") == mark_class("SOLID_BLUE") == MARK_SOLID
    for other in ("DOUBLE_SOLID_WHITE", "DASH_SOLID_YELLOW", "SOLID_DASH_WHITE", "UNKNOWN", "NEW"):
        assert mark_class(other) == MARK_OTHER


def test_parse_lanes_and_crosswalks():
    lanes = [
        _straight_lane(
            7, 0, 30, 0, lane_type="BUS", intersection=True, marks=("SOLID_WHITE", "DASHED_YELLOW")
        ),
        _straight_lane(3, 0, 30, 3.5, lane_type="BIKE"),
    ]
    crossing = {
        "id": 11,
        "edge1": _poly([(10, -5), (10, 5)]),
        "edge2": _poly([(14, -5), (14, 5)]),
    }
    elements = parse_map(_map_json(lanes, [crossing]))

    assert len(elements) == 4
    assert elements.points.shape == (4, NUM_POINTS, 2)
    assert elements.source_id.tolist() == [3, 7, 11, 11]  # lanes by id, then crossings
    assert elements.kind.tolist() == [KIND_LANE, KIND_LANE, KIND_CROSSWALK, KIND_CROSSWALK]
    assert elements.lane_type.tolist() == [1, 2, LANE_TYPE_NONE, LANE_TYPE_NONE]
    assert elements.flags[1].tolist() == [1, MARK_SOLID, MARK_DASHED]
    assert elements.flags[0].tolist() == [0, MARK_NONE, MARK_NONE]

    bus = elements.points[1]
    np.testing.assert_allclose(bus[:, 1], 0.0, atol=1e-12)  # midpoint of the boundaries
    np.testing.assert_allclose(bus[:, 0], np.linspace(0, 30, NUM_POINTS))
    np.testing.assert_allclose(elements.width[1], 3.5)

    np.testing.assert_allclose(elements.points[2][:, 0], 10.0)
    np.testing.assert_allclose(elements.points[3][:, 0], 14.0)
    np.testing.assert_allclose(elements.width[2:], 4.0)


def test_empty_map():
    elements = parse_map({"lane_segments": {}, "pedestrian_crossings": {}})
    assert len(elements) == 0 and elements.points.shape == (0, NUM_POINTS, 2)
    selected = select_elements(elements, FocalPose("x", np.zeros(2), 0.0), max_elements=4)
    assert not selected.valid.any() and selected.within == {100.0: 0, 150.0: 0}


def test_distance_uses_segments_not_vertices():
    points = np.zeros((1, NUM_POINTS, 2))
    points[0, :, 0] = np.linspace(-500, 500, NUM_POINTS)  # vertices ~52 m apart
    points[0, :, 1] = 3.0
    assert distance_to_origin(points)[0] == pytest.approx(3.0)


def test_selection_radius_order_truncation_and_padding():
    # Focal at (1000, 2000) heading +y; each lane crosses its path 20 m wide.
    pose = FocalPose("x", np.array([1000.0, 2000.0]), math.pi / 2)
    offsets = {1: 60, 2: 20, 3: 120, 4: 400, 5: -20}  # lane 4 is beyond 150 m
    lanes = [_straight_lane(i, 990, 1010, 2000 + dy) for i, dy in offsets.items()]
    elements = parse_map(_map_json(lanes))
    selected = select_elements(elements, pose, max_elements=3)

    assert selected.within == {100.0: 3, 150.0: 4}
    assert selected.valid.tolist() == [True, True, True]
    np.testing.assert_allclose(selected.distance, [20.0, 20.0, 60.0])
    # Ties broken by AV2 id: lane 2 before lane 5.
    np.testing.assert_allclose(selected.points[0, 0], to_focal_frame(elements.points[1, 0], pose))
    np.testing.assert_allclose(selected.points[1, 0], to_focal_frame(elements.points[4, 0], pose))

    padded = select_elements(elements, pose, max_elements=6)
    assert padded.valid.tolist() == [True] * 4 + [False] * 2
    assert np.isinf(padded.distance[4:]).all() and (padded.points[4:] == 0).all()


def test_local_frame_round_trip_and_float16_precision():
    rng = np.random.default_rng(0)
    steps = rng.normal(size=(50, NUM_POINTS, 2)) * 3.0
    raw = np.cumsum(steps, axis=1) + rng.normal(size=(50, 1, 2)) * 100.0
    anchors = element_anchors(raw)
    np.testing.assert_allclose(np.linalg.norm(anchors[:, 2:], axis=1), 1.0)
    local = to_local(raw, anchors)
    np.testing.assert_allclose(from_local(local, anchors), raw, atol=1e-9)
    # Stored as float16: local extents stay small, so the error stays sub-centimeter.
    assert np.abs(local).max() < 128
    error = np.abs(from_local(local.astype(np.float16).astype(np.float64), anchors) - raw)
    assert error.max() < 0.05


def test_degenerate_anchor_falls_back():
    points = np.zeros((2, NUM_POINTS, 2))
    points[1, :, 1] = np.linspace(0, 1, NUM_POINTS)
    points[1, 9:11] = points[1, 9]  # zero-length middle segment
    anchors = element_anchors(points)
    np.testing.assert_allclose(anchors[0, 2:], [1.0, 0.0])
    np.testing.assert_allclose(anchors[1, 2:], [0.0, 1.0])


def test_focal_frame_matches_av2_motion_dataset(tmp_path):
    rows = [*_track("other", range(110), left_offset=3.0), *_track("focal", range(110))]
    _write_scenario(tmp_path, "s1", rows)
    parquet = tmp_path / "s1" / "scenario_s1.parquet"

    pose = read_focal_pose(parquet)
    np.testing.assert_allclose(pose.origin, FOCAL_ANCHOR)
    assert pose.theta == pytest.approx(FOCAL_HEADING)

    sample = AV2MotionDataset(tmp_path, max_agents=4)[0]
    table_rows = [r for r in rows if r["track_id"] == "other" and r["timestep"] < 50]
    city = np.array([[r["position_x"], r["position_y"]] for r in table_rows])
    expected = to_focal_frame(city, pose).astype(np.float32)
    np.testing.assert_array_equal(sample["agent_hist"][1, :, :2].numpy(), expected)


def test_map_path_and_reader(tmp_path):
    parquet = tmp_path / "abc" / "scenario_abc.parquet"
    assert map_path_for(parquet) == tmp_path / "abc" / "log_map_archive_abc.json"
    path = tmp_path / "m.json"
    path.write_text(json.dumps(_map_json([_straight_lane(1, 0, 10, 0)])), encoding="utf-8")
    assert len(parse_map(read_map_json(path))) == 1


def test_no_av2_import():
    files = [
        ROOT / "src" / "data" / "av2_map.py",
        ROOT / "src" / "data" / "scenario.py",
        ROOT / "scripts" / "audit_map.py",
    ]
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            assert not any(name == "av2" or name.startswith("av2.") for name in names), path


def test_choose_m_rule():
    assert audit_map.choose_m([10] * 100)[0] == 160
    six_percent_over_160 = [170] * 6 + [10] * 94
    assert audit_map.choose_m(six_percent_over_160) == (192, {"160": 0.06, "192": 0.0})
    assert audit_map.choose_m([200] * 6 + [10] * 94)[0] is None
    assert audit_map.choose_m([161] * 5 + [10] * 95)[0] == 160  # exactly 5% is allowed


def test_sample_ids_is_seeded_and_order_free():
    ids = [f"id{i:04d}" for i in range(100)]
    first = audit_map.sample_ids(ids, 10, seed=0)
    assert first == audit_map.sample_ids(list(reversed(ids)), 10, seed=0)
    assert first != audit_map.sample_ids(ids, 10, seed=1)
    assert audit_map.sample_ids(ids, 500, seed=0) == ids


@pytest.mark.parametrize("workers", [0, 2])
def test_audit_end_to_end(tmp_path, workers, capsys):
    train = tmp_path / "train"
    for scenario_id in ("a", "b", "c"):
        _write_scenario(train, scenario_id, _track("focal", range(110)))
    # Lanes around the focal anchor (city frame); "c" has no map file.
    x, y = FOCAL_ANCHOR
    lanes = [_straight_lane(i, x - 50, x + 50, y + 4.0 * i) for i in range(5)]
    for scenario_id in ("a", "b"):
        (train / scenario_id / f"log_map_archive_{scenario_id}.json").write_text(
            json.dumps(_map_json(lanes)), encoding="utf-8"
        )
    ids_csv = tmp_path / "ids.csv"
    ids_csv.write_text("scenario_id\na\nb\nc\n", encoding="utf-8")
    out_dir = tmp_path / "audit"

    audit_map.main(
        [
            f"--train-dir={train}",
            f"--ids={ids_csv}",
            "--num=10",
            f"--workers={workers}",
            f"--out-dir={out_dir}",
        ]
    )
    report = json.loads((out_dir / "audit.json").read_text(encoding="utf-8"))
    assert report["num_scenarios"] == 3
    assert report["missing_map_ids"] == ["c"]
    assert report["elements_within_100m"]["max"] == 5
    assert report["chosen_M"] == 160
    assert set(report["substage_seconds"]) == set(audit_map.SUBSTAGES)
    assert "chosen M = 160" in capsys.readouterr().out

    lines = [json.loads(line) for line in (out_dir / "timing.jsonl").read_text().splitlines()]
    assert {line["substage"] for line in lines} == set(audit_map.SUBSTAGES) | {"wall"}
    assert all(line["stage"] == "map_audit" for line in lines)
