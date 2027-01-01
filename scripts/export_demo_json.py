"""Export curated ``val_dev`` scenarios for the interactive demo in ``docs/demo/``.

Reads a finished ``val_dev`` planner study (``report.json`` and ``planner_chunks/``), its
exported predictions and the ``val_dev`` cache. Picks five scenarios by fixed rules,
replans each with the study's pipeline (``planner_study.arm_boxes`` and the C++ planner),
checks every flag and metric against the stored result, and writes ``demo_data.json``.
The data is also embedded into ``index.html`` (disable with ``--no-inline``), so the page
works when opened from disk.

Only ``val_dev`` is read: a study of any other split is refused before its results are
opened. Run from the repository root::

    python scripts/export_demo_json.py

``--rows`` picks the scenarios by hand (``val_dev`` cache rows). The scenario data comes
from the Argoverse 2 Motion Forecasting Dataset (CC BY-NC-SA 4.0).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.export_predictions import prediction_dir
from scripts.planner_cp_study import load_split
from src.data.av2_map import KIND_CROSSWALK, from_local
from src.data.cache_schema import OBJECT_TYPES
from src.data.cached_dataset import CachedSceneDataset
from src.planner.frenet_wrapper import MAX_LATERAL_OFFSET_M, FrenetPlannerWrapper, load_planner
from src.runtime.checkpoint import atomic_write_bytes
from src.runtime.timing import utc_timestamp
from src.uncertainty import planner_study as study
from src.uncertainty.cp_variants import scale_axes
from src.uncertainty.frenet_np import Reference, project, straight_reference

SPLIT = "val_dev"
ALPHA = 0.1
DT = 0.1
STEPS = 60  # 6 s of future
ARMS = ("ISO-P-sugeno", "PN-T-sugeno", "PN-T-none")
MOVING_MPS = 2.0
VEHICLES = ("vehicle", "bus", "motorcyclist")
DATA_TAG = '<script id="demo-data" type="application/json">'


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export the interactive demo's val_dev data.")
    parser.add_argument("--study-dir", type=Path, default=Path("runs/m3b_map_focal"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--pred-root", type=Path, default=Path("runs/predictions"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/demo"))
    parser.add_argument("--rows", type=int, nargs="+", help="val_dev rows picked by hand")
    parser.add_argument(
        "--no-inline", action="store_true", help="do not embed the data into index.html"
    )
    return parser.parse_args(argv)


# -- the study's results ------------------------------------------------------------------


def load_study(study_dir: Path) -> tuple[dict, list[str], np.ndarray, np.ndarray]:
    """The report, plan labels, eligible rows (sorted) and results of a val_dev study."""
    report = json.loads((study_dir / "report.json").read_text(encoding="utf-8"))
    # Refuse before opening any planner result: those are measurements on the split.
    if report["eval_split"] != SPLIT:
        raise ValueError(f"{study_dir} evaluated {report['eval_split']}; the demo reads {SPLIT}")
    chunk_dir = study_dir / "planner_chunks"
    labels = json.loads((chunk_dir / "config.json").read_text(encoding="utf-8"))["labels"]
    rows, results = [], []
    for path in sorted(chunk_dir.glob("chunk_*.npz")):
        with np.load(path) as chunk:
            rows.append(chunk["rows"])
            results.append(chunk["results"])
    rows, results = np.concatenate(rows), np.concatenate(results)
    if len(np.unique(rows)) != len(rows) or len(rows) != report["primary"]["n"]:
        raise ValueError(f"{chunk_dir} does not match report.json; rerun the study elsewhere")
    order = np.argsort(rows)
    return report, labels, rows[order], results[order]


def column(results: np.ndarray, labels: list[str], arm: str, name: str) -> np.ndarray:
    return results[:, labels.index(f"{arm}@{ALPHA}"), study.PLAN_FIELDS.index(name)]


def summarize_split(report: dict, results: np.ndarray, labels: list[str]) -> dict:
    """val_dev totals shown under the panels, so the curated cases are not read as typical."""
    feasible = {arm: column(results, labels, arm, "feasible") > 0 for arm in ARMS}
    iso, none = feasible["ISO-P-sugeno"], feasible["PN-T-none"]
    arms = {}
    for arm in ARMS:
        hits = feasible[arm] & (column(results, labels, arm, "overlap") > 0)
        arms[arm] = {
            "feasible_rate": float(feasible[arm].mean()),
            "coverage": report["arms"][f"{arm}@{ALPHA}"]["coverage"]["coverage"],
            "feasible_hits": int(hits.sum()),
        }
    return {
        "n": len(results),
        "only_none_feasible": int((none & ~iso).sum()),
        "only_iso_feasible": int((iso & ~none).sum()),
        "arms": arms,
    }


# -- choosing the scenarios ---------------------------------------------------------------


def maneuver(track: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
    """Heading change (degrees) and lateral offset (m) of a 6 s track; positive is left.

    ``track`` holds the positions at t = 0, 0.1, ..., 6 s. NaN unless every position is
    recorded and the agent moves at 2 m/s or more in the first and last second.
    """
    first, last = track[10] - track[0], track[-1] - track[-11]
    if not valid.all() or min(np.linalg.norm(first), np.linalg.norm(last)) < MOVING_MPS:
        return float("nan"), float("nan")

    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]

    turn = np.degrees(np.arctan2(cross(first, last), first @ last))
    return float(turn), float(cross(first / np.linalg.norm(first), track[-1] - track[0]))


def scenario_features(cache_dir: Path, rows: np.ndarray) -> dict[str, np.ndarray]:
    """Focal maneuver, type and speeds at t = 0 for each row."""
    dataset = CachedSceneDataset(
        cache_dir,
        SPLIT,
        fields=("agent_hist", "agent_type", "focal_fut", "focal_fut_mask", "ego_state"),
    )
    n = len(rows)
    out = {name: np.empty(n) for name in ("turn", "lateral", "ego_speed", "focal_speed")}
    out["vehicle"] = np.zeros(n, dtype=bool)
    vehicle_ids = [OBJECT_TYPES.index(name) for name in VEHICLES]
    for start in range(0, n, 2048):
        batch = dataset.__getitems__(rows[start : start + 2048].tolist())
        hist = batch["agent_hist"].numpy()
        future = batch["focal_fut"].numpy().astype(np.float64)
        mask = batch["focal_fut_mask"].numpy()
        stop = start + len(hist)
        out["ego_speed"][start:stop] = batch["ego_state"].numpy()[:, 3]
        out["focal_speed"][start:stop] = np.hypot(hist[:, 0, -1, 2], hist[:, 0, -1, 3])
        out["vehicle"][start:stop] = np.isin(batch["agent_type"].numpy()[:, 0], vehicle_ids)
        for i in range(len(hist)):
            track = np.concatenate([np.zeros((1, 2)), future[i]])
            valid = np.concatenate([[True], mask[i]])
            out["turn"][start + i], out["lateral"][start + i] = maneuver(track, valid)
    return out


def _ranked(mask: np.ndarray, key: np.ndarray, rows: np.ndarray) -> list[int]:
    """Indices where ``mask`` holds, ordered by ``key`` (ties by row)."""
    index = np.flatnonzero(mask)
    return index[np.lexsort((rows[index], key[index]))].tolist()


def curate(rows: np.ndarray, results: np.ndarray, labels: list[str], features: dict) -> dict:
    """Five scenarios by fixed rules, and the ranked candidates behind each rule."""
    turn, lateral = features["turn"], features["lateral"]
    feasible = {arm: column(results, labels, arm, "feasible") > 0 for arm in ARMS}
    clear = {arm: feasible[arm] & (column(results, labels, arm, "overlap") == 0) for arm in ARMS}
    moving = (features["ego_speed"] >= MOVING_MPS) & (features["focal_speed"] >= MOVING_MPS)
    known = features["vehicle"] & moving & np.isfinite(turn)
    flipped = known & ~feasible["ISO-P-sugeno"] & clear["PN-T-sugeno"] & clear["PN-T-none"]
    turns = _ranked(flipped & (np.abs(turn) >= 45) & (np.abs(turn) <= 135), -np.abs(turn), rows)
    changes = _ranked(
        flipped & (np.abs(turn) <= 15) & (np.abs(lateral) >= 2.5) & (np.abs(lateral) <= 6),
        -np.abs(lateral),
        rows,
    )
    others = _ranked(flipped, -np.abs(np.nan_to_num(lateral)), rows)
    where = (
        "val_dev scenarios where ISO-P is infeasible and both PN-T plans are feasible and "
        f"clear of the recorded track (vehicle focal agent, ego and focal at {MOVING_MPS:g} "
        "m/s or more)"
    )

    picks: list[dict] = []

    def take(index: int, category: str, rule: str) -> None:
        if all(pick["index"] != index for pick in picks):
            picks.append({"index": index, "category": category, "rule": rule})

    ordinal = ("sharpest", "second sharpest")
    for rank, index in enumerate(turns[:1]):
        take(index, "turn", f"{ordinal[rank]} focal turn of {len(turns):,} turning {where}")
    for index in changes[:1]:
        take(index, "lane_change", f"largest lane change of {len(changes):,} lane-changing {where}")
    for rank, index in enumerate(turns[1:2], start=1):
        take(index, "turn", f"{ordinal[rank]} focal turn of {len(turns):,} turning {where}")
    for index in others:
        if len(picks) >= 3:
            break
        take(index, "maneuver", f"next largest lateral movement among {len(others):,} {where}")

    failure_arm = "PN-T-none"
    if not (feasible[failure_arm] & ~clear[failure_arm]).any():
        failure_arm = "PN-T-sugeno"
    failures = _ranked(
        feasible[failure_arm] & ~clear[failure_arm], np.abs(np.nan_to_num(turn)), rows
    )
    if failures:
        take(
            failures[len(failures) // 2],
            "failure",
            f"median case, by focal heading change, of the {len(failures)} val_dev scenarios "
            f"where the {failure_arm} plan is feasible but hits the recorded track",
        )
    straight = known & (np.abs(turn) <= 5) & (np.abs(lateral) <= 1)
    for arm in ARMS:
        straight &= clear[arm]
    easy = _ranked(straight, features["focal_speed"], rows)
    if easy:
        take(
            easy[len(easy) // 2],
            "straight",
            f"median focal speed of {len(easy):,} straight val_dev scenarios where all three "
            "plans are feasible and clear of the recorded track",
        )
    ranked = {"turn": turns, "lane change": changes, "failure": failures, "straight": easy}
    return {"picks": picks, "candidates": ranked}


def scenario_tag(category: str, turn: float, lateral: float) -> str:
    side = "Left" if (turn if category == "turn" else lateral) > 0 else "Right"
    if category == "turn":
        return f"{side} turn · {abs(turn):.0f}°"
    if category == "lane_change":
        return f"Lane change {side.lower()}"
    if category == "failure":
        return "PN-T failure case"
    if category == "straight":
        return "Straight road"
    if abs(turn) >= 20:  # fill-ins and hand picks: say what the focal agent does
        return f"Curve · {abs(turn):.0f}°"
    if abs(lateral) >= 1:
        return f"Lateral shift · {abs(lateral):.1f} m"
    return "ISO-P blocked" if category == "maneuver" else "Hand-picked"


# -- one scenario -------------------------------------------------------------------------


def _round(values) -> list:
    return np.round(np.asarray(values, dtype=np.float64), 2).tolist()


def _finite(value: float) -> float | None:
    return None if not np.isfinite(value) else round(float(value), 2)


def penetration_by_step(frenet: np.ndarray, boxes, samples: int = 21) -> tuple[np.ndarray, list]:
    """Per plan step, the depth into any active box and which boxes (sampled, for display)."""
    depth = np.zeros(len(frenet))
    hit: list[list[int]] = [[] for _ in range(len(frenet))]
    for k in range(1, len(frenet)):
        t0, t1 = (k - 1) * DT, k * DT
        for i, box in enumerate(boxes):
            if t1 < box.t_start - 1e-9 or t0 > box.t_end + 1e-9:
                continue
            low = np.clip((box.t_start - t0) / DT, 0.0, 1.0)
            high = np.clip((box.t_end - t0) / DT, 0.0, 1.0)
            a = np.linspace(low, high, samples)[:, None]
            s, d = (frenet[k - 1] + a * (frenet[k] - frenet[k - 1])).T
            gap_s, gap_d = np.abs(s - box.s) - box.half_s, np.abs(d - box.d) - box.half_d
            signed = np.hypot(np.maximum(gap_s, 0), np.maximum(gap_d, 0)) + np.minimum(
                np.maximum(gap_s, gap_d), 0
            )
            into = box.radius - signed.min()
            if into > 1e-6:
                hit[k].append(i)
                depth[k] = max(depth[k], into)
    return depth, hit


def overlap_steps(wrapper, frenet: np.ndarray, future: np.ndarray, mask: np.ndarray) -> list:
    """The plan steps at which ``study.overlaps_truth`` counts a hit."""
    steps = []
    for step in np.flatnonzero(mask[: len(frenet) - 1]):
        agent = wrapper.to_frenet((future[step, 0], future[step, 1], 0.0, 0.0))
        s, d = frenet[step + 1]
        if abs(s - agent.s) < study.HALF_LENGTH_M and abs(d - agent.d) < study.HALF_WIDTH_M:
            steps.append(int(step) + 1)
    return steps


def _cropped(polylines: list, low: np.ndarray, high: np.ndarray) -> list:
    """The parts of each polyline inside the box, plus one point beyond each end."""
    out = []
    for line in polylines:
        inside = ((line >= low) & (line <= high)).all(axis=1)
        keep = inside.copy()
        keep[1:] |= inside[:-1]
        keep[:-1] |= inside[1:]
        index = np.flatnonzero(keep)
        for run in np.split(index, np.flatnonzero(np.diff(index) > 1) + 1):
            if len(run) > 1:
                out.append(_round(line[run]))
    return out


def export_scenario(
    module, args: argparse.Namespace, report: dict, row: int, stored: np.ndarray, labels: list
) -> dict:
    """Replan one row with the study's inputs and check it against the stored result.

    Coordinates are meters in the ego frame at t = 0: x to the right, y along the ego's
    straight reference. Tubes are the planner's obstacle boxes minus the ego's half
    footprint, so the drawn ego car touches a tube exactly when the planner sees a
    collision.
    """
    data = load_split(args, SPLIT, report["checkpoint_sha256"], rows=[row])
    item = study.ScenarioInput(
        data["pred"]["loc"][0].astype(np.float64),
        data["pred"]["scale"][0].astype(np.float64),
        scale_axes(data["pred"])[0],
        study.sugeno_weights(data["agent_hist"], data["agent_hist_mask"])[0],
        data["ego_state"][0].astype(np.float64),
        data["focal_fut"][0].astype(np.float64),
        data["focal_fut_mask"][0],
    )
    reference_points = straight_reference(item.ego)
    wrapper = FrenetPlannerWrapper(reference_points, module=module)
    reference = Reference.from_points(reference_points)
    s0 = float(project(item.ego[None, :2], reference).s[0])

    def view(points) -> np.ndarray:
        projected = project(points, reference)
        return np.stack([-projected.d, projected.s - s0], axis=-1)

    ego = tuple(float(v) for v in item.ego)
    arms, paths = {}, []
    for arm in ARMS:
        boxes = study.arm_boxes(wrapper, item, arm, report["arms"][f"{arm}@{ALPHA}"]["q"])
        out = wrapper.plan(ego, boxes)
        overlap = study.overlaps_truth(wrapper, out.frenet, item.future, item.mask)
        area, half_d_w6, half_d_w11 = study.box_statistics(boxes)
        got = {
            "feasible": out.feasible,
            "overlap": overlap,
            "boxes": len(boxes),
            "slack": out.slack_violation,
            "area": area,
            "half_d_w6": half_d_w6,
            "half_d_w11": half_d_w11,
        }
        saved = stored[labels.index(f"{arm}@{ALPHA}")]
        expected = [saved[study.PLAN_FIELDS.index(name)] for name in got]
        values = np.array([float(v) for v in got.values()])
        if not np.allclose(values, expected, rtol=0, atol=1e-6, equal_nan=True):
            raise RuntimeError(
                f"row {row}, {arm}: replanning gave {got}, the study stored "
                f"{dict(zip(got, expected, strict=True))}. The planner binary or the "
                "predictions have changed."
            )
        depth, hit = penetration_by_step(out.frenet, boxes)
        if abs(depth.max() - out.slack_violation) > 0.1:
            raise RuntimeError(f"row {row}, {arm}: penetration replay disagrees with the planner")
        hits = overlap_steps(wrapper, out.frenet, item.future, item.mask)
        assert bool(hits) == overlap
        path = np.stack([-out.frenet[:, 1], out.frenet[:, 0] - s0], axis=1)
        paths.append(path)
        arms[arm] = {
            "feasible": bool(out.feasible),
            "overlap": bool(overlap),
            "slack": round(float(out.slack_violation), 2),
            "half_d_w11": _finite(half_d_w11),
            "area": _finite(area),
            "path": _round(path),
            # [t_start, t_end, x, y, half width, half length, corner radius]
            "boxes": [
                _round(
                    [
                        box.t_start,
                        box.t_end,
                        -box.d,
                        box.s - s0,
                        box.half_d - study.HALF_WIDTH_M / 2,
                        box.half_s - study.HALF_LENGTH_M / 2,
                        box.radius,
                    ]
                )
                for box in boxes
            ],
            "penetration": _round(depth),
            "penetrated": {str(k): h for k, h in enumerate(hit) if h},
            "hits": hits,
        }

    hist, hist_mask = data["agent_hist"][0, 0], data["agent_hist_mask"][0, 0]
    history = view(hist[hist_mask, :2].astype(np.float64))
    history_heading = view(hist[hist_mask, :2] + hist[hist_mask, 4:6]) - history
    times = (np.flatnonzero(hist_mask) - (len(hist_mask) - 1)) * DT
    track = np.zeros((STEPS + 1, 2))
    for step in range(STEPS):  # hold the last recorded position over gaps
        track[step + 1] = item.future[step] if item.mask[step] else track[step]
    future = view(track)
    modes = np.stack([view(np.concatenate([np.zeros((1, 2)), mode])) for mode in item.loc])
    logits = data["pred"]["pi_logits"][0].astype(np.float64)
    probability = np.exp(logits - logits.max())

    framed = np.concatenate([*paths, future, history[times >= -2.0]])
    low, high = framed.min(axis=0) - 6.0, framed.max(axis=0) + 6.0
    grow = np.maximum(np.array([24.0, 36.0]) - (high - low), 0.0) / 2
    low, high = low - grow, high + grow

    maps = CachedSceneDataset(
        args.cache_dir,
        SPLIT,
        fields=("lane_local", "lane_anchor", "lane_width", "lane_valid", "lane_kind"),
    ).__getitems__([row])
    points = from_local(
        maps["lane_local"][0].numpy().astype(np.float64),
        maps["lane_anchor"][0].numpy().astype(np.float64),
    )
    width = maps["lane_width"][0].numpy().astype(np.float64)
    lanes, crosswalks, roads = [], [], []
    for m in np.flatnonzero(maps["lane_valid"][0].numpy()):
        if maps["lane_kind"][0, m] == KIND_CROSSWALK:
            crosswalks.append(view(points[m]))
            continue
        tangent = np.gradient(points[m], axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        offset = 0.5 * width[m][:, None] * np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
        left, right = view(points[m] + offset), view(points[m] - offset)
        lanes += [left, right]
        surface = np.concatenate([left, right[::-1]])
        if ((surface >= low - 30.0) & (surface <= high + 30.0)).all(axis=1).any():
            roads.append(_round(surface))

    return {
        "row": int(row),
        "scenario_id": data["scenario_id"][0],
        "focal_type": OBJECT_TYPES[int(data["agent_type"][0, 0])],
        "view": _round([*low, *high]),
        "roads": roads,
        "lanes": _cropped(lanes, low - 30.0, high + 30.0),
        "crosswalks": _cropped(crosswalks, low - 30.0, high + 30.0),
        # [t, x, y, heading in radians]
        "history": _round(
            np.column_stack(
                [times, history, np.arctan2(history_heading[:, 1], history_heading[:, 0])]
            )
        ),
        "future": _round(future),
        "modes": _round(modes),
        "probability": _round(probability / probability.sum()),
        "arms": arms,
    }


# -- writing ------------------------------------------------------------------------------


def embed(html_path: Path, payload: str) -> None:
    """Replace the data block of ``index.html`` with ``payload`` (JSON)."""
    html = html_path.read_text(encoding="utf-8")
    start = html.index(DATA_TAG) + len(DATA_TAG)
    end = html.index("</script>", start)
    # "</" inside a JSON string would close the script element early.
    block = payload.replace("</", "<\\/")
    atomic_write_bytes(html_path, (html[:start] + block + html[end:]).encode("utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report, labels, rows, results = load_study(args.study_dir)
    features = scenario_features(args.cache_dir, rows)
    if args.rows:
        missing = sorted(set(args.rows) - set(rows.tolist()))
        if missing:
            raise SystemExit(f"rows {missing} are not among the study's eligible rows")
        picks = [
            {
                "index": int(np.searchsorted(rows, row)),
                "category": "manual",
                "rule": "picked by hand",
            }
            for row in args.rows
        ]
    else:
        curated = curate(rows, results, labels, features)
        picks = curated["picks"]
        for name, ranked in curated["candidates"].items():
            print(f"{name}: {len(ranked):,} candidates; first 5 (row, turn°, lateral m):")
            for i in ranked[:5]:
                print(
                    f"    {rows[i]:6d}  {features['turn'][i]:7.1f}  {features['lateral'][i]:6.2f}"
                )
        if not picks:
            raise SystemExit("no scenario meets the rules; pick rows with --rows")

    module = load_planner()
    scenarios = []
    for pick in picks:
        i, category = pick["index"], pick["category"]
        scenario = export_scenario(module, args, report, int(rows[i]), results[i], labels)
        turn, lateral = features["turn"][i], features["lateral"][i]
        scenario.update(
            category=category,
            tag=scenario_tag(category, turn, lateral),
            rule=pick["rule"],
            turn_deg=_finite(turn),
            lateral_m=_finite(lateral),
        )
        scenarios.append(scenario)
        flags = ", ".join(
            f"{arm} {'feasible' if a['feasible'] else 'INFEASIBLE'}"
            for arm, a in scenario["arms"].items()
        )
        print(f"row {scenario['row']:6d}  {scenario['tag']}: {flags}")

    manifest = prediction_dir(args.pred_root, report["checkpoint_sha256"], SPLIT) / "manifest.json"
    model = json.loads(manifest.read_text(encoding="utf-8")).get("model_name", "hivt_lite")
    data = {
        "meta": {
            "split": SPLIT,
            "model": {"hivt_lite_map": "HiVT-Lite-Map", "hivt_lite": "HiVT-Lite"}[model],
            "checkpoint_sha256": report["checkpoint_sha256"][:16],
            "alpha": ALPHA,
            "dt": DT,
            "generated": utc_timestamp(),
            # Each car; the planner adds both halves to every box (4.7 m x 2.0 m in all).
            "car_length": study.HALF_LENGTH_M,
            "car_width": study.HALF_WIDTH_M,
            "corridor": MAX_LATERAL_OFFSET_M,
            "data_license": "Argoverse 2 Motion Forecasting Dataset, CC BY-NC-SA 4.0",
        },
        "summary": summarize_split(report, results, labels),
        "scenarios": scenarios,
    }
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "demo_data.json"
    atomic_write_bytes(out, payload.encode("utf-8"))
    written = [out.as_posix()]
    html = args.out_dir / "index.html"
    if not args.no_inline and html.is_file():
        embed(html, payload)
        written.append(html.as_posix())
    summary = data["summary"]
    print(
        f"val_dev, n = {summary['n']:,}: PN-T-none feasible where ISO-P is not in "
        f"{summary['only_none_feasible']:,}; the reverse in {summary['only_iso_feasible']:,}"
    )
    print(f"wrote {', '.join(written)} ({len(payload) / 1024:.0f} KB of data)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
