"""Animated top-down demo: three conformal tube sets on one ``val_dev`` scenario.

The panels share one prediction, ego reference and planner and differ only in the tubes:
ISO-P-sugeno (baseline), PN-T-sugeno (preregistered primary) and PN-T-none (recommended),
at alpha = 0.1. Obstacles come from ``planner_study.arm_boxes``, and every plan is
recomputed with the study's pipeline; it must reproduce the study's stored result.

Only ``val_dev`` is read: a study of any other split is refused before its results are
opened. Needs a finished planner study (``report.json`` and ``planner_chunks/``), its
exported predictions, the built planner and matplotlib. Run from the repository root::

    python scripts/render_demo.py

Without ``--scenario-index`` (a ``val_dev`` cache row) the scenario is chosen by a fixed
rule, printed and written on the frames. Writes ``runs/demo/val_dev_<row>_<id>.gif``, and
``.mp4`` if ffmpeg is on PATH.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import textwrap
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter, writers
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
except ImportError as error:
    raise SystemExit(f"the demo needs matplotlib: pip install matplotlib ({error})") from error

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.export_predictions import prediction_dir
from scripts.planner_cp_study import load_split
from src.data.av2_map import KIND_CROSSWALK, from_local
from src.data.cache_schema import OBJECT_TYPES
from src.data.cached_dataset import CachedSceneDataset
from src.planner.frenet_wrapper import MAX_LATERAL_OFFSET_M, FrenetPlannerWrapper, load_planner
from src.uncertainty import planner_study as study
from src.uncertainty.cp_variants import scale_axes
from src.uncertainty.frenet_np import Reference, project, straight_reference

SPLIT = "val_dev"
ALPHA = 0.1
DT = 0.1
STEPS = 60  # 6 s
ARMS = (  # (arm, panel title, subtitle, tube color)
    ("ISO-P-sugeno", "Baseline", "ISO-P-sugeno: per-step discs, persistent", "#d29922"),
    ("PN-T-sugeno", "Preregistered primary", "PN-T-sugeno: planner boxes, timewise", "#58a6ff"),
    ("PN-T-none", "Recommended", "PN-T-none: the same without Sugeno weighting", "#bc8cff"),
)
BG, PANEL, TEXT, MUTED = "#0d1117", "#161b22", "#e6edf3", "#8b949e"
LANE, CROSSWALK, MODE, TRUTH = "#3d444d", "#57606a", "#39c5cf", "#ffffff"
FEASIBLE, INFEASIBLE = "#3fb950", "#f85149"
CHECKED_FIELDS = ("feasible", "overlap", "boxes", "slack")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Three-panel planner demo on val_dev.")
    parser.add_argument("--study-dir", type=Path, default=Path("runs/m3b_map_focal"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--pred-root", type=Path, default=Path("runs/predictions"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/demo"))
    parser.add_argument("--scenario-index", type=int, help="val_dev cache row, picked by hand")
    parser.add_argument(
        "--min-speed",
        type=float,
        default=2.0,
        help="automatic choice: ego and focal agent at least this fast at t = 0 (m/s), "
        "so the motion is visible; 0 disables",
    )
    parser.add_argument("--fps", type=int, default=10, help="10 plays in real time")
    parser.add_argument("--dpi", type=int, default=100)
    args = parser.parse_args(argv)
    if args.fps < 1 or args.dpi < 30 or args.min_speed < 0:
        parser.error("--fps must be >= 1, --dpi >= 30 and --min-speed >= 0")
    return args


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


def summarize_split(results: np.ndarray, labels: list[str]) -> dict:
    """How often the shown contrast happens on all of val_dev, and the reverse."""
    iso = column(results, labels, "ISO-P-sugeno", "feasible") > 0
    none = column(results, labels, "PN-T-none", "feasible") > 0
    hits = {
        arm: int(
            (
                (column(results, labels, arm, "feasible") > 0)
                & (column(results, labels, arm, "overlap") > 0)
            ).sum()
        )
        for arm, *_ in ARMS
    }
    return {
        "n": len(results),
        "only_none_feasible": int((none & ~iso).sum()),
        "only_iso_feasible": int((iso & ~none).sum()),
        "feasible_hits": hits,
    }


def select_row(
    rows: np.ndarray,
    results: np.ndarray,
    labels: list[str],
    speeds: Callable[[np.ndarray], np.ndarray],
    min_speed: float,
) -> tuple[int, str]:
    """The median-severity scenario of the strictest non-empty candidate set.

    ``speeds(rows)`` returns min(ego speed, focal speed) at t = 0.
    """

    def clear(arm: str) -> np.ndarray:
        feasible = column(results, labels, arm, "feasible") > 0
        return feasible & (column(results, labels, arm, "overlap") == 0)

    blocked = column(results, labels, "ISO-P-sugeno", "feasible") == 0
    tiers = (
        (
            blocked & clear("PN-T-none") & clear("PN-T-sugeno"),
            "ISO-P infeasible and both PN-T plans feasible, clear of the recorded track",
        ),
        (
            blocked & clear("PN-T-none"),
            "ISO-P infeasible and PN-T-none feasible, clear of the recorded track",
        ),
    )
    severity = column(results, labels, "ISO-P-sugeno", "slack")
    for mask, text in tiers:
        candidates = np.flatnonzero(mask)
        if not candidates.size:
            continue
        if min_speed > 0:
            moving = candidates[speeds(rows[candidates]) >= min_speed]
            if moving.size:
                candidates = moving
                text += f", ego and focal agent at {min_speed:g} m/s or more"
            else:
                text += f" (none has ego and focal agent at {min_speed:g} m/s or more)"
        order = np.lexsort((rows[candidates], severity[candidates]))
        pick = candidates[order[len(order) // 2]]
        if len(candidates) == 1:
            return int(rows[pick]), f"the only val_dev scenario with {text}"
        reason = (
            f"the median ISO-P penetration among {len(candidates):,} val_dev scenarios with {text}"
        )
        return int(rows[pick]), reason
    raise ValueError("no scenario has ISO-P infeasible and PN-T-none clear; use --scenario-index")


def start_speeds(cache_dir: Path, rows: np.ndarray) -> np.ndarray:
    """min(ego speed, focal speed) at t = 0 for each row."""
    dataset = CachedSceneDataset(cache_dir, SPLIT, fields=("agent_hist", "ego_state"))
    out = np.empty(len(rows))
    for start in range(0, len(rows), 1024):
        batch = dataset.__getitems__(rows[start : start + 1024].tolist())
        hist = batch["agent_hist"].numpy()
        focal = np.hypot(hist[:, 0, -1, 2], hist[:, 0, -1, 3])
        out[start : start + 1024] = np.minimum(batch["ego_state"].numpy()[:, 3], focal)
    return out


# -- one scenario -------------------------------------------------------------------------


@dataclass
class Plan:
    boxes: list  # the ObstacleBox objects the planner received
    frenet: np.ndarray  # [61, 2] (s, d) of the planned path
    feasible: bool
    slack: float
    overlap: bool


@dataclass
class Scene:
    row: int
    scenario_id: str
    model: str
    focal_type: str
    reference: Reference
    s0: float  # ego arc length at t = 0
    history: np.ndarray  # [H, 2] focal frame
    heading: np.ndarray  # focal unit heading at t = 0
    truth: np.ndarray  # [61, 2] recorded focal positions, t = 0..6 s
    modes: np.ndarray  # [6, 61, 2]
    probability: np.ndarray  # [6]
    lanes: list  # [20, 2] boundary polylines
    crosswalks: list
    plans: dict  # arm -> Plan

    def view(self, points) -> np.ndarray:
        """Focal frame [..., 2] to screen meters: x right, y along the ego reference."""
        projected = project(points, self.reference)
        return np.stack([-projected.d, projected.s - self.s0], axis=-1)

    def view_frenet(self, sd: np.ndarray) -> np.ndarray:
        return np.stack([-sd[..., 1], sd[..., 0] - self.s0], axis=-1)


def map_polylines(batch: dict) -> tuple[list, list]:
    """Lane boundaries (centerline ± half width) and crosswalk edges in the focal frame."""
    points = from_local(
        batch["lane_local"][0].numpy().astype(np.float64),
        batch["lane_anchor"][0].numpy().astype(np.float64),
    )
    width = batch["lane_width"][0].numpy().astype(np.float64)
    kind = batch["lane_kind"][0].numpy()
    lanes, crosswalks = [], []
    for m in np.flatnonzero(batch["lane_valid"][0].numpy()):
        line = points[m]
        if kind[m] == KIND_CROSSWALK:
            crosswalks.append(line)
            continue
        tangent = np.gradient(line, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
        offset = 0.5 * width[m][:, None] * normal
        lanes += [line + offset, line - offset]
    return lanes, crosswalks


def build_scene(
    module, args: argparse.Namespace, report: dict, row: int, stored: np.ndarray, labels: list
) -> Scene:
    """Replan one row with the study's inputs and check it against the stored result."""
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
    wrapper = FrenetPlannerWrapper(straight_reference(item.ego), module=module)
    ego = tuple(float(v) for v in item.ego)
    plans = {}
    for arm, *_ in ARMS:
        boxes = study.arm_boxes(wrapper, item, arm, report["arms"][f"{arm}@{ALPHA}"]["q"])
        out = wrapper.plan(ego, boxes)
        overlap = study.overlaps_truth(wrapper, out.frenet, item.future, item.mask)
        plan = Plan(boxes, out.frenet, out.feasible, out.slack_violation, overlap)
        got = (plan.feasible, plan.overlap, len(boxes), plan.slack)
        saved = stored[labels.index(f"{arm}@{ALPHA}")]
        expected = [saved[study.PLAN_FIELDS.index(name)] for name in CHECKED_FIELDS]
        if not np.allclose(np.array(got, dtype=float), expected, rtol=0, atol=1e-6):
            raise RuntimeError(
                f"{arm}: replanning gave (feasible, overlap, boxes, slack) = {got}, the study "
                f"stored {tuple(expected)}. The planner binary or predictions have changed."
            )
        plans[arm] = plan

    extra = CachedSceneDataset(
        args.cache_dir,
        SPLIT,
        fields=("lane_local", "lane_anchor", "lane_width", "lane_valid", "lane_kind"),
    ).__getitems__([row])
    lanes, crosswalks = map_polylines(extra)
    hist, hist_mask = data["agent_hist"][0, 0], data["agent_hist_mask"][0, 0]
    truth = np.zeros((STEPS + 1, 2))
    for step in range(STEPS):  # hold the last recorded position over gaps
        truth[step + 1] = item.future[step] if item.mask[step] else truth[step]
    logits = data["pred"]["pi_logits"][0].astype(np.float64)
    probability = np.exp(logits - logits.max())
    manifest_path = (
        prediction_dir(args.pred_root, report["checkpoint_sha256"], SPLIT) / "manifest.json"
    )
    name = json.loads(manifest_path.read_text(encoding="utf-8")).get("model_name", "hivt_lite")
    reference = Reference.from_points(straight_reference(item.ego))
    return Scene(
        row=row,
        scenario_id=data["scenario_id"][0],
        model={"hivt_lite_map": "HiVT-Lite-Map", "hivt_lite": "HiVT-Lite"}[name],
        focal_type=OBJECT_TYPES[int(data["agent_type"][0, 0])],
        reference=reference,
        s0=float(project(item.ego[None, :2], reference).s[0]),
        history=hist[hist_mask, :2].astype(np.float64),
        heading=hist[-1, 4:6].astype(np.float64),
        truth=truth,
        modes=np.concatenate([np.zeros((6, 1, 2)), item.loc], axis=1),
        probability=probability / probability.sum(),
        lanes=lanes,
        crosswalks=crosswalks,
        plans=plans,
    )


# -- drawing ------------------------------------------------------------------------------


def inside(box, s: float, d: float) -> bool:
    """True inside the planner's rounded box (the penetration test of the C++ planner)."""
    gap_s, gap_d = abs(s - box.s) - box.half_s, abs(d - box.d) - box.half_d
    signed = np.hypot(max(gap_s, 0.0), max(gap_d, 0.0)) + min(max(gap_s, gap_d), 0.0)
    return bool(signed < box.radius)


def box_patch(box, s0: float, color: str) -> FancyBboxPatch:
    style = (
        f"round,pad={box.radius},rounding_size={box.radius}" if box.radius > 0 else "square,pad=0"
    )
    return FancyBboxPatch(
        (-box.d - box.half_d, box.s - s0 - box.half_s),
        2 * box.half_d,
        2 * box.half_s,
        boxstyle=style,
        facecolor=color,
        edgecolor=color,
        visible=False,
        zorder=3,
    )


def view_limits(scene: Scene, aspect: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """Shared limits for all panels: paths and tracks, plus nearby predicted modes."""
    core = np.concatenate(
        [scene.view_frenet(p.frenet) for p in scene.plans.values()]
        + [scene.view(scene.truth), scene.view(scene.history)]
    )
    low, high = core.min(axis=0), core.max(axis=0)
    modes = scene.view(scene.modes.reshape(-1, 2))
    # The margin leaves room for the boxes, which reach past the tracks.
    low = np.minimum(low, np.maximum(modes.min(axis=0), low - 15.0)) - 9.0
    high = np.maximum(high, np.minimum(modes.max(axis=0), high + 15.0)) + 9.0
    badge = 0.14  # share of each panel covered by the badge at the top
    width = max(high[0] - low[0], (high[1] - low[1]) / ((1 - badge) * aspect), 30.0)
    height = width * aspect
    bottom = low[1] - 0.5 * (height * (1 - badge) - (high[1] - low[1]))
    left = 0.5 * (low[0] + high[0] - width)
    return (left, left + width), (bottom, bottom + height)


def agent_outline(center: np.ndarray, heading: np.ndarray) -> np.ndarray:
    """A car of the study's size (its footprint is two such cars), facing ``heading``."""
    forward = heading / max(np.linalg.norm(heading), 1e-9)
    left = np.array([-forward[1], forward[0]])
    half = (forward * study.HALF_LENGTH_M / 2, left * study.HALF_WIDTH_M / 2)
    return np.array(
        [center + a * half[0] + b * half[1] for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    )


def headings(scene: Scene) -> list[np.ndarray]:
    """Direction of travel at each step; the last clear one while (nearly) standing."""
    out, current = [], scene.heading
    for step in range(STEPS + 1):
        ahead = min(step + 5, STEPS)
        delta = scene.truth[ahead] - scene.truth[max(ahead - 5, 0)]
        if np.linalg.norm(delta) > 0.5:
            current = delta
        out.append(current)
    return out


def badge_text(plan: Plan) -> tuple[str, str]:
    if plan.feasible:
        detail = "hits the recorded track" if plan.overlap else "clear of the recorded track"
        return "FEASIBLE", detail
    if plan.slack > 1e-9:
        detail = f"least-bad path shown, {plan.slack:.1f} m into a tube"
    else:
        detail = "least-bad path shown, breaks kinematic limits"
    return "INFEASIBLE", detail


def animate(scene: Scene, summary: dict, reason: str, fps: int):
    """The figure, the per-frame draw function and the time step of each frame."""
    fig = plt.figure(figsize=(13.4, 8.2), facecolor=BG)
    panel_width, panel_height, bottom = 0.31, 0.67, 0.17
    xlim, ylim = view_limits(scene, panel_height * 8.2 / (panel_width * 13.4))
    fig.text(
        0.015,
        0.965,
        f"{scene.model}: one prediction, three conformal tube sets (val_dev, α = {ALPHA})",
        color=TEXT,
        fontsize=14,
        weight="bold",
    )
    clock = fig.text(0.985, 0.965, "", color=TEXT, fontsize=14, ha="right", family="monospace")
    directions = headings(scene)
    history, truth = scene.view(scene.history), scene.view(scene.truth)
    modes = scene.view(scene.modes)
    panels = []
    for index, (arm, title, subtitle, color) in enumerate(ARMS):
        left = 0.015 + index * (panel_width + 0.02)
        ax = fig.add_axes((left, bottom, panel_width, panel_height), facecolor=PANEL)
        ax.set(xlim=xlim, ylim=ylim, xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_color(color)
        fig.text(left, 0.91, title, color=color, fontsize=13, weight="bold")
        fig.text(left, 0.885, subtitle, color=MUTED, fontsize=9.5)
        for line in scene.lanes:
            ax.plot(*scene.view(line).T, color=LANE, lw=0.7, zorder=1)
        for line in scene.crosswalks:
            ax.plot(*scene.view(line).T, color=CROSSWALK, lw=0.8, ls=":", zorder=1)
        ax.axvline(0.0, color=MUTED, lw=0.6, ls=(0, (6, 6)), alpha=0.5, zorder=1)
        for side in (-MAX_LATERAL_OFFSET_M, MAX_LATERAL_OFFSET_M):
            ax.axvline(side, color=MUTED, lw=0.6, alpha=0.35, zorder=1)
        weight = scene.probability / scene.probability.max()
        for mode, w in zip(modes, weight, strict=True):
            ax.plot(*mode.T, color=MODE, lw=1.2, alpha=0.25 + 0.6 * w, zorder=4)
        mode_dots = ax.scatter([], [], s=12, color=MODE, zorder=5)
        ax.plot(*history.T, color=MUTED, lw=2.0, zorder=5)
        ax.plot(*truth.T, color=TRUTH, lw=0.8, ls="--", alpha=0.45, zorder=5)
        (trail,) = ax.plot([], [], color=TRUTH, lw=2.0, zorder=6)
        vehicle = scene.focal_type in ("vehicle", "bus")
        if vehicle:
            glyph = Polygon(np.zeros((4, 2)), closed=True, color=TRUTH, zorder=7)
        else:
            glyph = Circle((0, 0), 0.6, color=TRUTH, zorder=7)
        ax.add_patch(glyph)
        # The study's overlap test: the ego point must not enter this (s, d) region.
        size = (2 * study.HALF_WIDTH_M, 2 * study.HALF_LENGTH_M)
        region = Rectangle(
            (0, 0), *size, fill=False, ec=TRUTH, lw=0.9, ls="--", alpha=0.7, zorder=7
        )
        ax.add_patch(region)

        plan = scene.plans[arm]
        patches = [ax.add_patch(box_patch(b, scene.s0, color)) for b in plan.boxes]
        path = scene.view_frenet(plan.frenet)
        outcome = FEASIBLE if plan.feasible else INFEASIBLE
        style = "-" if plan.feasible else (0, (4, 2))
        ax.plot(*path.T, color=outcome, lw=1.0, ls=style, alpha=0.45, zorder=8)
        (done,) = ax.plot([], [], color=outcome, lw=2.6, ls=style, zorder=9)
        (ego,) = ax.plot([], [], marker="^", ms=10, color=outcome, mec=TEXT, ls="", zorder=10)
        label, detail = badge_text(plan)
        ax.text(
            0.5,
            0.975,
            label,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=15,
            weight="bold",
            color=BG,
            bbox={"boxstyle": "round,pad=0.35", "fc": outcome, "ec": "none"},
            zorder=12,
        )
        ax.text(
            0.5,
            0.905,
            detail,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9,
            color=TEXT,
            bbox={"boxstyle": "round,pad=0.25", "fc": PANEL, "ec": "none", "alpha": 0.85},
            zorder=12,
        )
        scale_x = xlim[0] + 0.06 * (xlim[1] - xlim[0])
        scale_y = ylim[0] + 0.03 * (ylim[1] - ylim[0])
        ax.plot([scale_x, scale_x + 10], [scale_y, scale_y], color=TEXT, lw=2, zorder=11)
        ax.text(scale_x + 5, scale_y + 0.8, "10 m", color=TEXT, fontsize=8, ha="center", zorder=11)
        panels.append(
            (color, plan, patches, path, done, ego, trail, glyph, region, mode_dots, vehicle)
        )

    handles = [
        Line2D([], [], color=MUTED, lw=2, label="focal history"),
        Line2D([], [], color=TRUTH, lw=2, label="recorded future"),
        Line2D([], [], color=MODE, lw=1.5, label="6 predicted modes"),
        Rectangle((0, 0), 1, 1, fc=MUTED, alpha=0.5, label="tube boxes active now"),
        Rectangle((0, 0), 1, 1, fill=False, ec=TRUTH, ls="--", label="overlap region"),
        Line2D([], [], color=FEASIBLE, lw=2.5, label="planned path (red: infeasible)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.108),
        ncol=len(handles),
        fontsize=8.5,
        frameon=False,
        labelcolor=TEXT,
    )
    hits = summary["feasible_hits"]
    footer = [
        (
            f"val_dev row {scene.row}, scenario {scene.scenario_id} "
            f"(focal: {scene.focal_type}). Chosen as: {reason}."
        ),
        (
            f"All {summary['n']:,} val_dev scenarios: PN-T-none is feasible and ISO-P is not in "
            f"{summary['only_none_feasible']:,}; the reverse in {summary['only_iso_feasible']:,}. "
            f"Feasible plans that hit the recorded track: ISO-P {hits['ISO-P-sugeno']}, "
            f"PN-T-sugeno {hits['PN-T-sugeno']}, PN-T-none {hits['PN-T-none']}."
        ),
        (
            "Open loop: one plan at t = 0. The focal agent is the only obstacle, and its boxes "
            "include both footprints, so the ego is a point. Boxes out of the ego's reach are "
            "dropped."
        ),
    ]
    lines = [part for line in footer for part in textwrap.wrap(line, 205)]
    for row, line in enumerate(lines):
        fig.text(0.015, 0.09 - 0.022 * row, line, color=MUTED, fontsize=8.5)

    steps = [0] * fps + list(range(STEPS + 1)) + [STEPS] * (2 * fps)

    def draw(frame: int):
        k = steps[frame]
        t = k * DT
        clock.set_text(f"t = {t:3.1f} s")
        center = scene.truth[k]
        for panel in panels:
            color, plan, patches, path, done, ego, trail, glyph, region, mode_dots, vehicle = panel
            s, d = plan.frenet[k]
            for box, patch in zip(plan.boxes, patches, strict=True):
                active = box.t_start - 1e-9 <= t <= box.t_end + 1e-9
                past = box.t_end < t - 1e-9
                patch.set_visible(active or past)
                if active:
                    hit = inside(box, s, d)  # the ego is inside this box now
                    # Faint fills: the six modes' boxes often stack on each other.
                    patch.set_facecolor(to_rgba(color, 0.06))
                    patch.set_edgecolor(INFEASIBLE if hit else to_rgba(color, 0.85))
                    patch.set_linewidth(2.2 if hit else 1.0)
                elif past:
                    patch.set_facecolor("none")
                    patch.set_edgecolor(to_rgba(color, 0.09))
                    patch.set_linewidth(0.5)
            done.set_data(*path[: k + 1].T)
            ego.set_data(*path[k : k + 1].T)
            trail.set_data(*truth[: k + 1].T)
            if vehicle:
                glyph.set_xy(scene.view(agent_outline(center, directions[k])))
            else:
                glyph.set_center(tuple(truth[k]))
            region.set_xy((truth[k, 0] - study.HALF_WIDTH_M, truth[k, 1] - study.HALF_LENGTH_M))
            mode_dots.set_offsets(modes[:, k])
        return []

    return fig, draw, steps


def save(fig, draw, frames: int, stem: Path, fps: int, dpi: int) -> list[Path]:
    """Write the GIF and, if ffmpeg works, the MP4."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    animation = FuncAnimation(fig, draw, frames=frames, blit=False)
    written = [stem.with_suffix(".gif")]
    animation.save(written[0], writer=PillowWriter(fps=fps), dpi=dpi)
    if not writers.is_available("ffmpeg"):
        print("ffmpeg is not on PATH: wrote the GIF only (winget install Gyan.FFmpeg).")
        return written
    mp4 = stem.with_suffix(".mp4")
    # H.264 with yuv420p needs even sizes, and plays in Windows and PowerPoint.
    even = "pad=ceil(iw/2)*2:ceil(ih/2)*2"
    writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-vf", even, "-pix_fmt", "yuv420p"])
    try:
        animation.save(mp4, writer=writer, dpi=dpi)
    except (subprocess.CalledProcessError, OSError, RuntimeError) as error:
        print(f"ffmpeg failed ({error}): wrote the GIF only.")
        return written
    return [*written, mp4]


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report, labels, rows, results = load_study(args.study_dir)
    summary = summarize_split(results, labels)
    if args.scenario_index is None:
        row, reason = select_row(
            rows,
            results,
            labels,
            lambda picked: start_speeds(args.cache_dir, picked),
            args.min_speed,
        )
    else:
        row, reason = args.scenario_index, "picked by hand (--scenario-index)"
        if row not in rows:
            raise SystemExit(f"row {row} is not among the study's {len(rows):,} eligible rows")
    position = int(np.searchsorted(rows, row))
    scene = build_scene(load_planner(), args, report, row, results[position], labels)
    print(f"val_dev row {row}, scenario {scene.scenario_id}: {reason}")
    for arm, *_ in ARMS:
        plan = scene.plans[arm]
        label, detail = badge_text(plan)
        print(f"  {arm:13s} {label:10s} {detail}; matches the study")
    for arm in ("PN-T-sugeno", "PN-T-none"):
        bad = rows[
            (column(results, labels, arm, "feasible") > 0)
            & (column(results, labels, arm, "overlap") > 0)
        ]
        print(f"feasible {arm} plans that hit the recorded track, rows: {bad[:10].tolist()}")

    fig, draw, steps = animate(scene, summary, reason, args.fps)
    stem = args.out_dir / f"{SPLIT}_{row}_{scene.scenario_id[:8]}"
    written = save(fig, draw, len(steps), stem, args.fps, args.dpi)
    plt.close(fig)
    print("wrote " + ", ".join(path.as_posix() for path in written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
