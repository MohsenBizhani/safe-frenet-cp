"""Root-cause diagnostics for an M2a run (HiVT-Lite-Map or HiVT-Lite), inference only.

Run from the repository root::

    python scripts/diagnose_m2a.py --checkpoint runs/m2a_oriented/final.pt
    python scripts/diagnose_m2a.py --checkpoint runs/m2a_isotropic/final.pt
    python scripts/diagnose_m2a.py --checkpoint runs/m2a_hivt_lite_subset/final.pt
    python scripts/diagnose_m2a.py --model-free     # D4 geometry and D8 only, no checkpoint

The training subset, cache directory and loss weights are read from the run's
``metrics.json`` (next to the checkpoint), so "seen" rows are exactly the rows the
model trained on. Sections:

- D0 precision: ``val_dev`` minFDE6 in float32 vs bf16, and vs the value logged in training.
- D1 train vs val: seen training rows, unseen ``train_fit`` rows, ``val_dev``; minADE6,
  minFDE6, MR6, brier-minFDE6, Laplace NLL and the training objective in eval mode.
- D2 map ablation (map model): intact map, no map, map of another scenario.
- D4 decoder view: radius of the decoder's 48 tokens, map tokens among them, whether
  the lane nearest the true endpoint is among them; minFDE6 by endpoint distance.
- D5 proposals vs refined trajectories (map model).
- D6 scales and modes: scale distributions, calibration by horizon, the share of the
  Laplace location gradient (1/b) per horizon, mode usage, dead and collapsed modes.
- D7 breakdown by focal type and speed, and non-focal predicted agents.
- D8 kinematic reference: constant velocity (K = 1) and a 6-mode kinematic set.
- D10 motion prior: focal agents by what they do in the next 6 s (stationary and stays,
  stationary and starts, creeping, slowing, moving), with metrics per category, and how
  the training loss weights the same categories over all predicted agents.
- D9 gradient health (needs backward passes, still no optimizer step): pre-clip gradient
  norm per micro-batch and per effective batch vs the trainer's clip threshold, and how
  the regression gradient splits over 0-2 s, 2-4 s and 4-6 s.

Writes ``diagnosis.json`` next to the checkpoint (``--out`` to change it) and prints a
summary with heuristic flags. ``val_final`` is refused.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import itertools

from scripts.export_predictions import load_model
from src.data.av2_map import KIND_LANE
from src.data.cache_schema import NUM_OBJECT_TYPES, OBJECT_TYPES
from src.data.cached_dataset import CachedSceneDataset, ResumableBatchSampler, identity_collate
from src.predictor.hivt_lite import HiVTLiteLoss
from src.predictor.hivt_lite_map import (
    NUM_KINDS,
    NUM_LANE_TYPES,
    HiVTLiteMap,
    HiVTLiteMapLoss,
    knn_indices,
)
from src.predictor.train import MAX_GRAD_NORM, forward_batch, subset_rows
from src.runtime.checkpoint import atomic_write_json, file_sha256

MISS_M = 2.0
HORIZONS = {"1s": 9, "3s": 29, "6s": 59}
SECONDS = 6
ENDPOINT_BINS = (0.0, 10.0, 25.0, 50.0, 80.0, math.inf)
SPEED_BINS = (0.0, 2.0, 8.0, 15.0, math.inf)
VIEW_KS = (32, 48, 64, 96, 128, 192)
DEFAULT_DECODER_K = 48
DEAD_PROB = 0.01
COLLAPSE_M = 2.0
FLOOR_M = (0.05, 0.1)
VARIANTS = ("intact", "no_map", "permuted_map")
# (speed factor, yaw-rate offset in rad/s, use the yaw rate observed over the last second)
KINEMATIC_MODES = (
    (1.0, 0.0, False),
    (1.0, 0.0, True),
    (0.6, 0.0, True),
    (1.3, 0.0, True),
    (1.0, 0.25, True),
    (1.0, -0.25, True),
)
HORIZON_GROUPS = ((0, 20), (20, 40), (40, 60))  # steps of 0-2 s, 2-4 s, 4-6 s
MOTION_CATEGORIES = ("still_stays", "still_starts", "creeping", "slowing", "moving")
STILL_MPS, CREEP_MPS, START_M = 0.5, 2.0, 2.0
PRIOR_WEIGHTS = (0.0, 0.5)
FIELDS = (
    "agent_hist",
    "agent_hist_mask",
    "agent_type",
    "lane_local",
    "lane_width",
    "lane_anchor",
    "lane_valid",
    "lane_kind",
    "lane_type",
    "lane_flags",
    "pred_agent_index",
    "pred_agent_valid",
    "focal_fut",
    "focal_fut_mask",
    "agent_fut",
    "agent_fut_mask",
)
MAP_FIELDS = (
    "lane_local",
    "lane_width",
    "lane_anchor",
    "lane_valid",
    "lane_kind",
    "lane_type",
    "lane_flags",
)


# -- batch transforms and geometry ----------------------------------------------------


def apply_variant(batch: dict, variant: str, rng: np.random.Generator) -> dict:
    """``no_map``: every map element invalid. ``permuted_map``: each scenario gets the
    map of another scenario in the batch (a cyclic shift by a random non-zero offset)."""
    if variant == "intact":
        return batch
    out = dict(batch)
    if variant == "no_map":
        out["lane_valid"] = torch.zeros_like(batch["lane_valid"])
        return out
    if variant == "permuted_map":
        size = len(batch["agent_hist"])
        if size < 2:
            return out
        perm = (torch.arange(size) + int(rng.integers(1, size))) % size
        for name in MAP_FIELDS:
            out[name] = batch[name][perm]
        return out
    raise ValueError(f"unknown variant {variant!r}")


def token_anchors(batch: dict) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Token positions and validity exactly as in ``HiVTLiteMap.forward``: agents at their
    last observed position, map elements at their anchor. Returns ``(pos, valid, A)``."""
    hist = batch["agent_hist"].float()
    mask = batch["agent_hist_mask"].bool()
    B, A, T, _ = hist.shape
    hist = torch.where(mask[..., None], hist, 0.0)
    last = torch.where(mask, torch.arange(T, device=hist.device), -1).amax(-1).clamp(min=0)
    ref = hist.gather(2, last[..., None, None].expand(B, A, 1, 6)).squeeze(2)
    lane_valid = batch["lane_valid"].bool()
    anchor = batch["lane_anchor"].float()
    pos = torch.cat([ref[..., :2], torch.where(lane_valid[..., None], anchor[..., :2], 0.0)], 1)
    valid = torch.cat([mask.any(-1), lane_valid], dim=1)
    return pos, valid, A


def lane_points(batch: dict) -> torch.Tensor:
    """[B, M, P, 2] map element points in the focal frame (``from_local`` in torch)."""
    local = batch["lane_local"].float()
    anchor = batch["lane_anchor"].float()
    cos, sin = anchor[..., 2:3], anchor[..., 3:4]
    x, y = local[..., 0], local[..., 1]
    rotated = torch.stack([cos * x - sin * y, sin * x + cos * y], dim=-1)
    return rotated + anchor[:, :, None, :2]


def polyline_distance(points: torch.Tensor, query: torch.Tensor, valid: torch.Tensor):
    """Distance from ``query`` [B, 2] to every polyline [B, M, P, 2] (segments, not
    vertices); ``inf`` where not ``valid``. Returns ``(distance [B, M], segment [B, M])``."""
    start = points[:, :, :-1] - query[:, None, None]
    segment = points[:, :, 1:] - points[:, :, :-1]
    length_sq = (segment**2).sum(-1).clamp(min=1e-12)
    t = (-(start * segment).sum(-1) / length_sq).clamp(0.0, 1.0)
    distance = torch.linalg.vector_norm(start + t[..., None] * segment, dim=-1)
    best, index = distance.min(-1)
    return best.masked_fill(~valid, math.inf), index


def view_geometry(batch: dict, decoder_k: int, fusion_k: int | None = 32) -> dict:
    """Per-scenario D4 quantities for the focal agent's decoder query (token 0).

    ``fusion_k=None`` means the focal agent attends to every agent in fusion
    (``agent_neighbors="all_agents"``)."""
    pos, valid, A = token_anchors(batch)
    B, N, _ = pos.shape
    device = pos.device
    order, _ = knn_indices(
        pos, valid, N, queries=torch.zeros(B, 1, dtype=torch.long, device=device)
    )
    order = order[:, 0]
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(N, device=device).expand(B, N).contiguous())
    distance = torch.linalg.vector_norm(pos - pos[:, :1], dim=-1).masked_fill(~valid, math.inf)
    sorted_distance = distance.sort(dim=-1).values
    count = valid.sum(-1)

    def radius(k):
        position = (torch.minimum(count, torch.tensor(k, device=device)) - 1).clamp(min=0)
        return sorted_distance.gather(1, position[:, None]).squeeze(1)

    lane_valid = batch["lane_valid"].bool()
    is_lane = lane_valid & (batch["lane_kind"].long() == KIND_LANE)
    points = lane_points(batch)
    rows = torch.arange(B, device=device)
    fut, mask = batch["focal_fut"].float(), batch["focal_fut_mask"].bool()
    last = torch.where(mask, torch.arange(mask.shape[-1], device=device), -1).amax(-1).clamp(min=0)
    endpoint = torch.where(mask.any(-1)[:, None], fut[rows, last], 0.0)

    cur_dist, cur_seg = polyline_distance(points, torch.zeros(B, 2, device=device), is_lane)
    end_dist, _ = polyline_distance(points, endpoint, is_lane)
    has_lane = is_lane.any(-1)
    cur = cur_dist.argmin(-1)
    end = end_dist.argmin(-1)
    segment_vectors = points[:, :, 1:] - points[:, :, :-1]
    direction = segment_vectors[rows, cur, cur_seg[rows, cur]]
    heading = batch["agent_hist"][:, 0, -1, 4:6].float()
    heading_cos = (direction * heading).sum(-1) / torch.linalg.vector_norm(direction, dim=-1).clamp(
        min=1e-9
    )
    map_rank = distance[:, A:].argsort(-1).argsort(-1)  # rank among map tokens only
    nan = torch.full((B,), math.nan, device=device)

    def where_lane(value):
        return torch.where(has_lane, value.float(), nan)

    in_view = (rank < decoder_k) & valid
    in_fusion = valid if fusion_k is None else (rank < fusion_k) & valid
    return {
        "fusion_agent_tokens": in_fusion[:, :A].sum(-1).float(),
        "present_agents": valid[:, :A].sum(-1).float(),
        "view_radius": radius(decoder_k),
        "view_radius_32": radius(32),
        "view_map_tokens": in_view[:, A:].sum(-1).float(),
        "view_agent_tokens": in_view[:, :A].sum(-1).float(),
        "view_farthest_map": torch.where(in_view[:, A:], distance[:, A:], -math.inf).amax(-1),
        "end_lane_rank": where_lane(rank[rows, A + end]),
        "end_lane_map_rank": where_lane(map_rank[rows, end]),
        "cur_lane_rank": where_lane(rank[rows, A + cur]),
        "end_lane_dist": where_lane(end_dist[rows, end]),
        "cur_lane_dist": where_lane(cur_dist[rows, cur]),
        "cur_heading_cos": where_lane(heading_cos),
    }


def motion_category(speed: torch.Tensor, displacement: torch.Tensor, horizon_s: torch.Tensor):
    """Index into ``MOTION_CATEGORIES`` from the speed at t = 49 and the future displacement.

    Stationary (< 0.5 m/s): stays, or starts (moves > 2 m). Creeping: 0.5-2 m/s.
    Otherwise slowing (covers less than half the constant-speed distance) or moving.
    """
    moving = torch.where(displacement < 0.5 * speed * horizon_s, 3, 4)
    slow = torch.where(speed < CREEP_MPS, 2, moving)
    still = torch.where(displacement > START_M, 1, 0)
    return torch.where(speed < STILL_MPS, still, slow)


def predicted_agent_motion(batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Motion category of every predicted agent with a future and a state at t = 49.

    Returns ``(category [B, P], valid [B, P])``; slot 0 is the focal agent.
    """
    hist = batch["agent_hist"].float()
    slots = batch["pred_agent_index"].long().clamp(min=0)
    B, P = slots.shape
    rows = torch.arange(B, device=hist.device)[:, None]
    now = hist[rows, slots, -1]  # [B, P, 6]
    observed = batch["agent_hist_mask"].bool()[rows, slots, -1]
    mask = batch["agent_fut_mask"].bool()
    last = torch.where(mask, torch.arange(mask.shape[-1], device=mask.device), -1).amax(-1)
    index = last.clamp(min=0)[..., None, None].expand(B, P, 1, 2)
    end = batch["agent_fut"].float().gather(2, index).squeeze(2)
    displacement = torch.linalg.vector_norm(end - now[..., :2], dim=-1)
    speed = torch.linalg.vector_norm(now[..., 2:4], dim=-1)
    valid = batch["pred_agent_valid"].bool() & mask.any(-1) & observed
    category = motion_category(speed, displacement, (last + 1).float() * 0.1)
    return category, valid


def kinematic_predictions(batch: dict, steps: int = 60, dt: float = 0.1) -> torch.Tensor:
    """[B, 6, T, 2] kinematic modes for the focal agent (focal frame)."""
    hist = batch["agent_hist"][:, 0].float()
    mask = batch["agent_hist_mask"][:, 0].bool()
    velocity = hist[:, -1, 2:4]
    speed = torch.linalg.vector_norm(velocity, dim=-1)
    phi = torch.atan2(velocity[:, 1], velocity[:, 0])
    now = torch.atan2(hist[:, -1, 5], hist[:, -1, 4])
    before = torch.atan2(hist[:, -11, 5], hist[:, -11, 4])
    turn = torch.remainder(now - before + math.pi, 2 * math.pi) - math.pi
    omega = torch.where(mask[:, -1] & mask[:, -11], turn, 0.0).clamp(-0.5, 0.5)
    t = (torch.arange(steps, device=hist.device) + 1) * dt
    modes = []
    for factor, offset, use_history in KINEMATIC_MODES:
        rate = (omega if use_history else torch.zeros_like(omega)) + offset
        angle = phi[:, None] + rate[:, None] * t
        step = factor * speed[:, None, None] * dt * torch.stack([angle.cos(), angle.sin()], -1)
        modes.append(step.cumsum(dim=1))
    return torch.stack(modes, dim=1)


# -- metrics ----------------------------------------------------------------------------


def trajectory_metrics(loc: torch.Tensor, fut: torch.Tensor, mask: torch.Tensor) -> dict:
    """Per-scenario minADE / minFDE (independent minima, FDE at the last valid step) as in
    ``compute_forecasting_metrics``, without dropping scenarios that have no future."""
    mask = mask.bool()
    target = torch.where(mask[..., None], fut.float(), 0.0)
    dist = torch.linalg.vector_norm(loc.float() - target[:, None], dim=-1)  # [B, K, T]
    count = mask.sum(-1).clamp(min=1)
    ade_k = (dist * mask[:, None]).sum(-1) / count[:, None]
    last = torch.where(mask, torch.arange(mask.shape[-1], device=mask.device), -1).amax(-1)
    last = last.clamp(min=0)
    fde_k = dist.gather(2, last[:, None, None].expand(-1, dist.shape[1], 1)).squeeze(2)
    min_fde, k_fde = fde_k.min(dim=1)
    return {
        "target": target,
        "dist": dist,
        "ade_k": ade_k,
        "min_ade": ade_k.min(dim=1).values,
        "min_fde": min_fde,
        "k_fde": k_fde,
        "last": last,
        "has": mask.any(-1),
    }


def _pick(tensor: torch.Tensor, mode: torch.Tensor) -> torch.Tensor:
    return tensor[torch.arange(len(mode), device=mode.device), mode]


def _left(axes: torch.Tensor) -> torch.Tensor:
    return torch.stack([-axes[..., 1], axes[..., 0]], dim=-1)


def _unit_x(loc: torch.Tensor) -> torch.Tensor:
    axes = torch.zeros_like(loc)
    axes[..., 0] = 1.0
    return axes


def analyze_batch(batch: dict, pred: dict | None, ctx: dict) -> tuple[dict, dict]:
    """Per-scenario arrays and batch sums for one batch (all on the batch's device)."""
    out: dict[str, torch.Tensor] = {}
    sums: dict[str, float] = defaultdict(float)
    fut, mask = batch["focal_fut"].float(), batch["focal_fut_mask"].bool()
    B = len(fut)
    rows = torch.arange(B, device=fut.device)
    out["has_future"] = mask.any(-1)
    out["focal_type"] = batch["agent_type"][:, 0].long()
    out["focal_speed"] = torch.linalg.vector_norm(
        batch["agent_hist"][:, 0, -1, 2:4].float(), dim=-1
    )
    last = torch.where(mask, torch.arange(mask.shape[-1], device=mask.device), -1).amax(-1)
    out["endpoint_dist"] = torch.linalg.vector_norm(fut[rows, last.clamp(min=0)], dim=-1)

    category, cat_valid = predicted_agent_motion(batch)
    out["focal_motion"] = torch.where(cat_valid[:, 0], category[:, 0], -1)
    for index in range(len(MOTION_CATEGORIES)):
        hit = (category == index) & cat_valid
        sums[f"focal_motion_{index}"] += float(hit[:, 0].sum())
        sums[f"other_motion_{index}"] += float(hit[:, 1:].sum())
    if ctx["geometry"]:
        out.update(view_geometry(batch, ctx["decoder_k"], ctx.get("fusion_k", 32)))
    if ctx["kinematic"]:
        km = trajectory_metrics(kinematic_predictions(batch), fut, mask)
        out["kin_cv_fde"] = km["dist"][:, 0].gather(1, km["last"][:, None]).squeeze(1)
        out["kin_cv_ade"] = km["ade_k"][:, 0]
        out["kin_min_ade"], out["kin_min_fde"] = km["min_ade"], km["min_fde"]
    if pred is None:
        return out, sums

    loc, scale, pi = pred["loc"].float(), pred["scale"].float(), pred["pi_logits"].float()
    axes = pred["scale_axes"].float() if "scale_axes" in pred else _unit_x(loc)
    m = trajectory_metrics(loc, fut, mask)
    probs = pi.softmax(-1)
    p_win = probs[rows, m["k_fde"]]
    out.update(
        min_ade=m["min_ade"],
        min_fde=m["min_fde"],
        miss=m["min_fde"] > MISS_M,
        brier=m["min_fde"] + (1.0 - p_win) ** 2,
        k_fde=m["k_fde"],
        p_win=p_win,
    )
    for name, step in HORIZONS.items():  # displacement of the min-FDE mode at 1/3/6 s
        out[f"err_{name}"] = torch.where(
            mask[:, step], m["dist"][rows, m["k_fde"], step], torch.full_like(p_win, math.nan)
        )

    if ctx["map_model"]:
        agents = pred["agents"]
        proposal = agents["proposal_loc"][:, 0].float()
        pm = trajectory_metrics(proposal, fut, mask)
        k_train = pm["k_fde"]  # the loss regresses the proposal endpoint winner
        out.update(
            prop_min_ade=pm["min_ade"],
            prop_min_fde=pm["min_fde"],
            prop_miss=pm["min_fde"] > MISS_M,
            k_prop=pm["k_fde"],
            refined_better=m["min_fde"] < pm["min_fde"] - 1e-6,
            refined_worse=m["min_fde"] > pm["min_fde"] + 1e-6,
            winner_offset=torch.linalg.vector_norm(
                loc[rows, m["k_fde"], m["last"]] - proposal[rows, m["k_fde"], m["last"]], dim=-1
            ),
        )
        out["nll_proposal"] = HiVTLiteMapLoss.laplace_nll(
            _pick(proposal, k_train),
            _pick(agents["proposal_scale"][:, 0].float(), k_train),
            _pick(agents["proposal_axes"][:, 0].float(), k_train),
            m["target"],
            mask,
        )
        _non_focal(batch, agents, out)
    else:
        k_train = m["ade_k"].argmin(1)  # HiVTLiteLoss default: ADE winner
    out["nll_refined"] = HiVTLiteMapLoss.laplace_nll(
        _pick(loc, k_train), _pick(scale, k_train), _pick(axes, k_train), m["target"], mask
    )
    capture = ctx.get("capture")
    if capture is not None and "query" in capture:
        _query_separation(capture.pop("query"), ctx["model"], out)
    _scale_health(loc, scale, axes, k_train, m, mask, out)
    _mode_health(loc, probs, m, out)
    _loss_sums(batch, pred, ctx, sums)
    return out, sums


def _scale_health(loc, scale, axes, k_train, m, mask, out) -> None:
    """Scales of all modes at 1/3/6 s; calibration and 1/b shares of the trained mode."""
    steps = list(HORIZONS.values())
    out["scale_all_h"] = scale[:, :, steps]  # [B, K, 3, 2]
    win_scale = _pick(scale, k_train)  # [B, T, 2]
    win_axes = _pick(axes, k_train)
    error = m["target"] - _pick(loc, k_train)
    abs_err = torch.stack(
        [(error * win_axes).sum(-1).abs(), (error * _left(win_axes)).sum(-1).abs()], dim=-1
    )
    valid = mask[..., None].float()
    T = mask.shape[-1]
    buckets = (torch.arange(T, device=mask.device) * SECONDS) // T  # 0..5 per second
    onehot = torch.nn.functional.one_hot(buckets, SECONDS).float()  # [T, 6]
    out["cal_b_sum"] = torch.einsum("btc,ts->bsc", win_scale * valid, onehot)
    out["cal_e_sum"] = torch.einsum("btc,ts->bsc", abs_err * valid, onehot)
    out["cal_n"] = torch.einsum("bt,ts->bs", mask.float(), onehot)
    inverse = (1.0 / win_scale).sum(-1) * mask.float()  # Laplace location-gradient weight
    thirds = (torch.arange(T, device=mask.device) * 3) // T
    share = torch.einsum("bt,ts->bs", inverse, torch.nn.functional.one_hot(thirds, 3).float())
    out["inv_share"] = share / share.sum(-1, keepdim=True).clamp(min=1e-12)


def _query_separation(query: torch.Tensor, model, out) -> None:
    """Mean pairwise cosine of the focal agent's 6 decoder queries as the first decoder
    attention sees them (after its query LayerNorm). Near 1 means the modes start alike."""
    layer = model.proposal_cross[0]
    q = layer.norm_q(query[:, 0].float())  # [B, K, D]
    unit = torch.nn.functional.normalize(q, dim=-1)
    sim = unit @ unit.transpose(1, 2)
    K = sim.shape[-1]
    off = ~torch.eye(K, dtype=torch.bool, device=sim.device)
    out["mode_query_cos"] = sim[:, off].mean(-1)
    if getattr(model, "mode_query", "add") == "add":
        agent = query[:, 0, 0].float() - model.mode_embed.float()[0]
        out["agent_query_norm"] = torch.linalg.vector_norm(agent, dim=-1)


def _mode_health(loc, probs, m, out) -> None:
    K = probs.shape[-1]
    entropy = -(probs * probs.clamp(min=1e-12).log()).sum(-1) / math.log(K)
    rows = torch.arange(len(probs), device=probs.device)
    ends = loc[rows[:, None], torch.arange(K, device=loc.device)[None], m["last"][:, None]]
    pairwise = torch.cdist(ends, ends)  # [B, K, K]
    off = ~torch.eye(K, dtype=torch.bool, device=loc.device)
    out.update(
        entropy=entropy,
        dead_modes=(probs < DEAD_PROB).sum(-1).float(),
        argmax_mode=probs.argmax(-1),
        top1=probs.argmax(-1) == m["k_fde"],
        spread_mean=pairwise[:, off].mean(-1),
        spread_max=pairwise.flatten(1).amax(-1),
    )


def _non_focal(batch, agents, out) -> None:
    """minADE / minFDE of the other predicted agents (slots 1..P-1) with a future."""
    loc = agents["loc"][:, 1:].float()
    B, P1, K, T, _ = loc.shape
    mask = batch["agent_fut_mask"][:, 1:].bool() & agents["valid"][:, 1:, None]
    m = trajectory_metrics(
        loc.reshape(B * P1, K, T, 2),
        batch["agent_fut"][:, 1:].reshape(B * P1, T, 2),
        mask.reshape(B * P1, T),
    )
    keep = m["has"]
    slots = batch["pred_agent_index"][:, 1:].long().clamp(min=0)
    types = batch["agent_type"].long().gather(1, slots).reshape(-1)
    # Variable length per batch; stored under keys prefixed "nf_" and concatenated as-is.
    out["nf_min_ade"] = m["min_ade"][keep]
    out["nf_min_fde"] = m["min_fde"][keep]
    out["nf_type"] = types[keep]


def _loss_sums(batch, pred, ctx, sums) -> None:
    """Training objective in eval mode, accumulated so that it averages like the trainer."""
    if ctx["map_model"]:
        terms = ctx["criterion"](pred, batch["agent_fut"], batch["agent_fut_mask"])
        has = (batch["agent_fut_mask"].bool() & pred["agents"]["valid"][..., None]).any(-1)
        weight = torch.full(has.shape, ctx["criterion"].other_weight, device=has.device)
        weight[:, 0] = 1.0
        total = float((weight * has).sum())
        names = ("loss", "reg_loss", "cls_loss", "proposal_nll", "refined_nll")
    else:
        terms = ctx["criterion"](pred, batch["focal_fut"], batch["focal_fut_mask"])
        total = float(batch["focal_fut_mask"].any(-1).sum())
        names = ("loss", "reg_loss", "cls_loss")
    for name in names:
        sums[name] += float(terms[name]) * total
    sums["weight"] += total


# -- D2 token composition --------------------------------------------------------------------


def _mean_cosine(tokens: torch.Tensor, limit: int = 512) -> float | None:
    tokens = tokens[:limit]
    if len(tokens) < 2:
        return None
    unit = torch.nn.functional.normalize(tokens.float(), dim=-1)
    sim = unit @ unit.T
    n = len(unit)
    return float((sim.sum() - sim.diagonal().sum()) / (n * (n - 1)))


@torch.no_grad()
def token_composition(model: HiVTLiteMap, batch: dict) -> dict:
    """How much of each token is geometry vs categorical embeddings (trained weights).

    Map token = PointNet(geometry) + kind + lane type + 3 flag embeddings; agent token =
    temporal summary + type embedding. Large categorical parts and near-identical
    geometry parts mean the map branch carries little shape information.
    """
    lane_valid = batch["lane_valid"].bool()
    kind, lane_type, flags = batch["lane_kind"], batch["lane_type"], batch["lane_flags"]
    full = model._encode_map(
        batch["lane_local"], batch["lane_width"], lane_valid, kind, lane_type, flags
    )
    categorical = model.kind_embed(kind.long().clamp(0, NUM_KINDS - 1)) + model.lane_type_embed(
        lane_type.long().clamp(0, NUM_LANE_TYPES - 1)
    )
    for i, embed in enumerate(model.flag_embed):
        categorical = categorical + embed(flags[..., i].long().clamp(0, embed.num_embeddings - 1))
    geometry = (full - categorical)[lane_valid]
    categorical = categorical[lane_valid]
    mask = batch["agent_hist_mask"].bool()
    agent_x, *_, present = model._encode_agents(batch["agent_hist"], mask, batch["agent_type"])
    type_part = model.type_embed(batch["agent_type"].long().clamp(0, NUM_OBJECT_TYPES))
    temporal = (agent_x - type_part)[present]
    geometry_norm = torch.linalg.vector_norm(geometry, dim=-1)
    categorical_norm = torch.linalg.vector_norm(categorical, dim=-1)
    return {
        "map_geometry_norm": _dist(geometry_norm.cpu().numpy()),
        "map_categorical_norm": _dist(categorical_norm.cpu().numpy()),
        "map_categorical_over_geometry": _dist(
            (categorical_norm / geometry_norm.clamp(min=1e-9)).cpu().numpy()
        ),
        "map_token_mean_cosine_full": _mean_cosine(geometry + categorical),
        "map_token_mean_cosine_geometry_only": _mean_cosine(geometry),
        "agent_temporal_norm": _dist(torch.linalg.vector_norm(temporal, dim=-1).cpu().numpy()),
        "agent_type_norm": _dist(
            torch.linalg.vector_norm(type_part[present], dim=-1).cpu().numpy()
        ),
    }


# -- D9 gradient health ------------------------------------------------------------------------


def step_nll(loc, scale, axes, target) -> torch.Tensor:
    """Per-step 2-axis Laplace NLL [..., T], the summand of ``HiVTLiteMapLoss.laplace_nll``."""
    error = target - loc
    along = (error * axes).sum(-1).abs()
    across = (error * _left(axes)).sum(-1).abs()
    return (
        torch.log(2 * scale[..., 0])
        + along / scale[..., 0]
        + torch.log(2 * scale[..., 1])
        + across / scale[..., 1]
    )


def regression_terms(pred: dict, batch: dict, map_model: bool, other_weight: float):
    """Per-step weighted regression terms ``[B, P, T]``, a normaliser such that
    ``terms.sum() / norm`` equals the criterion's ``reg_loss`` (tested), and the loss
    weight of each agent ``[B, P]``."""
    if map_model:
        agents = pred["agents"]
        mask = batch["agent_fut_mask"].bool() & agents["valid"][..., None]
        target = torch.where(mask[..., None], batch["agent_fut"].float(), 0.0)
        B, P, K, T, _ = agents["loc"].shape
        last = torch.where(mask, torch.arange(T, device=mask.device), -1).amax(-1).clamp(min=0)
        with torch.no_grad():
            index = last[:, :, None, None, None].expand(B, P, K, 1, 2)
            end = agents["proposal_loc"].gather(3, index).squeeze(3)
            truth = target.gather(2, last[:, :, None, None].expand(B, P, 1, 2))
            k_p = torch.linalg.vector_norm(end - truth, dim=-1).argmin(-1)

        def pick(tensor):
            index = k_p[:, :, None, None, None].expand(B, P, 1, *tensor.shape[3:])
            return tensor.gather(2, index).squeeze(2)

        nll = step_nll(
            pick(agents["proposal_loc"]),
            pick(agents["proposal_scale"]),
            pick(agents["proposal_axes"]),
            target,
        ) + step_nll(
            pick(agents["loc"]), pick(agents["scale"]), pick(agents["scale_axes"]).detach(), target
        )
        has = mask.any(-1)
        weight = torch.full(has.shape, other_weight, device=mask.device)
        weight[:, 0] = 1.0
        weight = weight * has
        terms = nll * mask * (weight / mask.sum(-1).clamp(min=1))[..., None]
        return terms, weight.sum().clamp(min=1e-6), weight
    # HiVTLiteLoss (winner="ade"): Laplace NLL of the ADE winner in focal x/y axes.
    loc, scale = pred["loc"].float(), pred["scale"].float()
    mask = batch["focal_fut_mask"].bool()
    target = torch.where(mask[..., None], batch["focal_fut"].float(), 0.0)
    count = mask.sum(-1)
    with torch.no_grad():
        dist = torch.linalg.vector_norm(loc - target[:, None], dim=-1)
        best = ((dist * mask[:, None]).sum(-1) / count.clamp(min=1)[:, None]).argmin(1)
    rows = torch.arange(len(loc), device=loc.device)
    b, e = scale[rows, best], (target - loc[rows, best]).abs()
    nll = (torch.log(2 * b) + e / b).sum(-1)
    has = count > 0
    terms = nll * mask * (has / count.clamp(min=1))[:, None]
    return terms[:, None], has.sum().clamp(min=1), has.float()[:, None]


def gradient_health(model, dataset, rows, criterion, map_model, device, batch_size, batches):
    """D9: gradient norms on training rows in eval mode (no dropout), float32, without cuDNN."""
    params = [p for p in model.parameters() if p.requires_grad]
    other = getattr(criterion, "other_weight", 0.5)
    micro, effective, shares, cls_over_reg, loss_shares = [], [], [], [], []
    motion_shares = []
    # Totals over all batches: summed weighted NLL and summed loss weight per motion group.
    motion_nll, motion_weight = np.zeros(2), np.zeros(2)
    previous = None
    sampler = ResumableBatchSampler(list(map(int, rows)), batch_size, shuffle=False)
    for count, indices in enumerate(sampler):
        if count >= batches:
            break
        batch = {k: v.to(device) for k, v in dataset.__getitems__(indices).items()}
        # cuDNN RNNs (the refinement GRU) refuse backward in eval mode; the native kernels do
        # not, and eval mode keeps dropout off. The forward pass picks the kernel, so the
        # flag must cover it as well as the backward.
        with torch.backends.cudnn.flags(enabled=False):
            pred = forward_batch(model, batch)
            losses = (
                criterion(pred, batch["agent_fut"], batch["agent_fut_mask"])
                if map_model
                else criterion(pred, batch["focal_fut"], batch["focal_fut_mask"])
            )
            terms, norm, agent_weight = regression_terms(pred, batch, map_model, other)
            groups = [terms[..., a:b].sum() / norm for a, b in HORIZON_GROUPS]
            category, cat_valid = predicted_agent_motion(batch)
            P_terms = terms.shape[1]
            still = (category[:, :P_terms] <= 1) & cat_valid[:, :P_terms]
            moving = (category[:, :P_terms] >= 2) & cat_valid[:, :P_terms]
            motion = [(terms * m[..., None]).sum() / norm for m in (still, moving)]
            scalars = [losses["loss"], losses["cls_loss"], *groups, *motion]
            norms, full = [], None
            for i, scalar in enumerate(scalars):
                grads = torch.autograd.grad(
                    scalar, params, retain_graph=i < len(scalars) - 1, allow_unused=True
                )
                flat = torch.cat(
                    [
                        (g if g is not None else torch.zeros_like(p)).flatten()
                        for g, p in zip(grads, params, strict=True)
                    ]
                )
                norms.append(float(torch.linalg.vector_norm(flat)))
                if i == 0:
                    full = flat
        micro.append(norms[0])
        if previous is not None and count % 2 == 1:  # pairs = effective batch of 2 micro-batches
            effective.append(float(torch.linalg.vector_norm(0.5 * (previous + full))))
        previous = full
        group_norms = norms[2:5]
        shares.append([n / max(sum(group_norms), 1e-12) for n in group_norms])
        motion_norms = norms[5:7]
        motion_shares.append([n / max(sum(motion_norms), 1e-12) for n in motion_norms])
        for i, group in enumerate((still, moving)):
            # The NLL can be negative (small scales), so report means, not shares of a sum.
            motion_nll[i] += float((terms.detach() * group[..., None]).sum())
            motion_weight[i] += float((agent_weight * group).sum())
        cls_over_reg.append(norms[1] / max(sum(group_norms), 1e-12))
        values = [float(g.detach()) for g in groups]
        loss_shares.append(values)
    model.zero_grad(set_to_none=True)
    shares, loss_values = np.array(shares), np.array(loss_shares)
    return {
        "batches": len(micro),
        "batch_size": batch_size,
        "clip_threshold": MAX_GRAD_NORM,
        "grad_norm_micro_batch": _dist(micro),
        "fraction_micro_batches_above_clip": _mean(np.array(micro) > MAX_GRAD_NORM),
        "grad_norm_effective_batch_of_2": _dist(effective),
        "fraction_effective_batches_above_clip": _mean(np.array(effective) > MAX_GRAD_NORM)
        if effective
        else None,
        "regression_gradient_norm_share_0_2s_2_4s_4_6s": [float(v) for v in shares.mean(0)],
        "regression_loss_by_horizon_0_2s_2_4s_4_6s": [float(v) for v in loss_values.mean(0)],
        "classification_over_regression_gradient_norm": _mean(cls_over_reg),
        # Agents stationary at t = 49 (< 0.5 m/s) vs the rest, over every supervised agent.
        "regression_gradient_norm_share_stationary_moving": [
            float(v) for v in np.array(motion_shares).mean(0)
        ],
        "loss_weight_share_stationary_moving": [
            float(v) for v in motion_weight / max(motion_weight.sum(), 1e-12)
        ],
        # Loss-weighted mean of the per-step Laplace NLL (proposal + refined for the map
        # model), in nats; negative means confident (small-scale) and accurate predictions.
        "mean_step_nll_stationary_moving": [
            float(n / w) if w > 0 else None for n, w in zip(motion_nll, motion_weight, strict=True)
        ],
    }


# -- passes ------------------------------------------------------------------------------


@torch.no_grad()
def run_pass(model, dataset, rows, variant, amp, device, args, ctx) -> dict:
    sampler = ResumableBatchSampler(list(map(int, rows)), args.batch_size, shuffle=False)
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=identity_collate,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    rng = np.random.default_rng([args.seed, VARIANTS.index(variant)])
    arrays, sums = defaultdict(list), defaultdict(float)
    start = time.perf_counter()
    for batch in loader:
        batch = apply_variant(batch, variant, rng)
        batch = {name: value.to(device, non_blocking=True) for name, value in batch.items()}
        pred = None
        if model is not None:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp == "bf16"):
                pred = forward_batch(model, batch)
        values, batch_sums = analyze_batch(batch, pred, ctx)
        for name, value in values.items():
            arrays[name].append(value.detach().float().cpu().numpy())
        for name, value in batch_sums.items():
            sums[name] += value
    result = {name: np.concatenate(values) for name, values in arrays.items()}
    result["_sums"] = dict(sums)
    result["_seconds"] = time.perf_counter() - start
    result["_rows"] = len(rows)
    return result


# -- summaries -----------------------------------------------------------------------------


def _mean(values) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else None


def _dist(values) -> dict | None:
    values = np.asarray(values, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    if not values.size:
        return None
    p10, p50, p90 = np.percentile(values, [10, 50, 90])
    return {
        "min": float(values.min()),
        "p10": float(p10),
        "p50": float(p50),
        "p90": float(p90),
        "max": float(values.max()),
    }


def core_summary(r: dict, select=None) -> dict:
    keep = r["has_future"].astype(bool)
    if select is not None:
        keep = keep & select
    out = {"n": int(keep.sum())}
    if not keep.any() or "min_fde" not in r:
        return out
    out.update(
        minADE6=_mean(r["min_ade"][keep]),
        minFDE6=_mean(r["min_fde"][keep]),
        MR6=_mean(r["miss"][keep]),
        brier_minFDE6=_mean(r["brier"][keep]),
        nll_refined_trained_mode=_mean(r["nll_refined"][keep]),
    )
    if "nll_proposal" in r:
        out["nll_proposal_trained_mode"] = _mean(r["nll_proposal"][keep])
    return out


def loss_summary(r: dict) -> dict:
    sums = {k: v for k, v in r["_sums"].items() if "motion" not in k}
    weight = sums.get("weight", 0.0)
    return {k: v / weight for k, v in sums.items() if k != "weight"} if weight else {}


def motion_composition(r: dict, run_weight: float | None) -> dict:
    """How a loss with non-focal weight w weights the motion categories (counts from a pass)."""
    sums = r["_sums"]
    names = range(len(MOTION_CATEGORIES))
    focal = np.array([sums.get(f"focal_motion_{i}", 0.0) for i in names])
    other = np.array([sums.get(f"other_motion_{i}", 0.0) for i in names])
    out = {
        "focal_counts": dict(zip(MOTION_CATEGORIES, focal.tolist(), strict=True)),
        "non_focal_counts": dict(zip(MOTION_CATEGORIES, other.tolist(), strict=True)),
        "focal_start_rate_when_stationary": _ratio(focal[1], focal[0] + focal[1]),
        "non_focal_start_rate_when_stationary": _ratio(other[1], other[0] + other[1]),
        "run_other_agent_weight": run_weight,
        "by_other_agent_weight": {},
    }
    weights = sorted({*PRIOR_WEIGHTS, *([run_weight] if run_weight is not None else [])})
    for w in weights:
        weighted = focal + w * other
        total = weighted.sum()
        share = weighted / total if total else weighted
        out["by_other_agent_weight"][f"{w:g}"] = {
            "loss_weight_share": dict(zip(MOTION_CATEGORIES, share.tolist(), strict=True)),
            "start_rate_when_stationary": _ratio(weighted[1], weighted[0] + weighted[1]),
        }
    return out


def d10_summary(r: dict, composition: dict) -> dict:
    """Focal agents by motion category on this split, with metrics when a model ran."""
    has = r["has_future"].astype(bool)
    n = max(int((has & (r["focal_motion"] >= 0)).sum()), 1)
    categories = {}
    for index, name in enumerate(MOTION_CATEGORIES):
        member = has & (r["focal_motion"] == index)
        entry = {"n": int(member.sum()), "share": float(member.sum() / n)}
        if "min_fde" in r and member.any():
            entry.update(
                minFDE6=_mean(r["min_fde"][member]),
                MR6=_mean(r["miss"][member]),
                brier_minFDE6=_mean(r["brier"][member]),
                probability_of_min_fde_mode=_mean(r["p_win"][member]),
                collapsed_fraction=_mean(r["spread_max"][member] < COLLAPSE_M),
                dead_mode_fraction=_mean(r["dead_modes"][member] / r["scale_all_h"].shape[1]),
            )
            entry["minFDE6_contribution"] = entry["minFDE6"] * entry["share"]
            entry["brier_contribution"] = entry["brier_minFDE6"] * entry["share"]
        categories[name] = entry
    return {"focal_by_motion": categories, "training_signal": composition}


def d4_summary(r: dict, decoder_k: int) -> dict:
    has_lane = np.isfinite(r["end_lane_rank"])
    end_rank, cur_rank = r["end_lane_rank"], r["cur_lane_rank"]
    vehicles = r["focal_type"] == OBJECT_TYPES.index("vehicle")
    out = {
        "decoder_k": decoder_k,
        "n_with_lanes": int(has_lane.sum()),
        "view_radius_m": _dist(r["view_radius"]),
        "view_radius_k32_m": _dist(r["view_radius_32"]),
        "map_tokens_in_view": _dist(r["view_map_tokens"]),
        "agent_tokens_in_view": _dist(r["view_agent_tokens"]),
        "farthest_map_token_in_view_m": _dist(r["view_farthest_map"]),
        "endpoint_beyond_view_radius": _mean(r["endpoint_dist"] > r["view_radius"]),
        "fusion_agent_tokens_of_focal": _dist(r["fusion_agent_tokens"]),
        "present_agents": _dist(r["present_agents"]),
        "endpoint_distance_m": _dist(r["endpoint_dist"]),
        "endpoint_lane_in_view": {
            str(k): _mean(end_rank[has_lane] < k) for k in sorted(set(VIEW_KS) | {decoder_k})
        },
        "endpoint_lane_in_view_map_only": _mean(r["end_lane_map_rank"][has_lane] < decoder_k),
        "current_lane_in_view": _mean(cur_rank[has_lane] < decoder_k),
        "frame_check_vehicles": {
            "current_lane_distance_m": _dist(r["cur_lane_dist"][vehicles & has_lane]),
            "endpoint_lane_distance_m": _dist(r["end_lane_dist"][vehicles & has_lane]),
            "heading_cos_with_current_lane": _dist(r["cur_heading_cos"][vehicles & has_lane]),
            "fraction_heading_cos_below_0.5": _mean(
                r["cur_heading_cos"][vehicles & has_lane] < 0.5
            ),
        },
    }
    if "min_fde" in r:
        num_modes = r["scale_all_h"].shape[1]
        in_view = has_lane & (end_rank < decoder_k)
        bins = {}
        for lo, hi in itertools.pairwise(ENDPOINT_BINS):
            member = (
                r["has_future"].astype(bool)
                & (r["endpoint_dist"] >= lo)
                & (r["endpoint_dist"] < hi)
            )
            name = f"{lo:g}-{hi:g}m" if math.isfinite(hi) else f"{lo:g}m+"
            bins[name] = {
                "n": int(member.sum()),
                "share": _mean(member[r["has_future"].astype(bool)]),
                "minFDE6": _mean(r["min_fde"][member]),
                "MR6": _mean(r["miss"][member]),
                "endpoint_lane_in_view": _mean(in_view[member & has_lane]),
                "minFDE6_lane_in_view": _mean(r["min_fde"][member & in_view]),
                "minFDE6_lane_not_in_view": _mean(r["min_fde"][member & has_lane & ~in_view]),
                "collapsed_fraction": _mean(r["spread_max"][member] < COLLAPSE_M),
                "dead_mode_fraction": _mean(r["dead_modes"][member] / num_modes),
                "mode_query_cosine": _mean(r["mode_query_cos"][member])
                if "mode_query_cos" in r
                else None,
            }
        out["by_endpoint_distance"] = bins
    return out


def d5_summary(r: dict) -> dict:
    keep = r["has_future"].astype(bool)
    return {
        "proposal": {
            "minADE6": _mean(r["prop_min_ade"][keep]),
            "minFDE6": _mean(r["prop_min_fde"][keep]),
            "MR6": _mean(r["prop_miss"][keep]),
        },
        "refined": {
            "minADE6": _mean(r["min_ade"][keep]),
            "minFDE6": _mean(r["min_fde"][keep]),
            "MR6": _mean(r["miss"][keep]),
        },
        "refined_better_fraction": _mean(r["refined_better"][keep]),
        "refined_worse_fraction": _mean(r["refined_worse"][keep]),
        "winner_mismatch_fraction": _mean(r["k_prop"][keep] != r["k_fde"][keep]),
        "refined_winner_endpoint_offset_m": _dist(r["winner_offset"][keep]),
    }


def d6_summary(r: dict) -> dict:
    keep = r["has_future"].astype(bool)
    K = r["scale_all_h"].shape[1]
    scales = {}
    for i, name in enumerate(HORIZONS):
        block = r["scale_all_h"][keep][:, :, i]  # [N, K, 2]
        scales[name] = {
            "first_axis_m": _dist(block[..., 0]),
            "second_axis_m": _dist(block[..., 1]),
            **{f"fraction_below_{f:g}m": _mean(block < f) for f in FLOOR_M},
        }
    b_sum, e_sum, n = (
        r["cal_b_sum"][keep].sum(0),
        r["cal_e_sum"][keep].sum(0),
        r["cal_n"][keep].sum(0),
    )
    calibration = {}
    for s in range(SECONDS):
        if n[s] <= 0:
            continue
        mean_b, mean_e = b_sum[s] / n[s], e_sum[s] / n[s]
        calibration[f"{s}-{s + 1}s"] = {
            "mean_scale_m": [float(v) for v in mean_b],
            "mean_abs_error_m": [float(v) for v in mean_e],
            "error_over_scale": [float(e / b) for e, b in zip(mean_e, mean_b, strict=True)],
        }
    usage = np.bincount(r["argmax_mode"][keep].astype(int), minlength=K) / max(keep.sum(), 1)
    winners = np.bincount(r["k_fde"][keep].astype(int), minlength=K) / max(keep.sum(), 1)
    share = r["inv_share"][keep].mean(0) if keep.any() else [math.nan] * 3
    return {
        "scales_all_modes": scales,
        "trained_mode_calibration_by_second": calibration,
        "inverse_scale_share_steps_1_20_21_40_41_60": [float(v) for v in share],
        "probability_entropy_normalized": _dist(r["entropy"][keep]),
        "dead_mode_fraction": _mean(r["dead_modes"][keep] / K),
        "scenarios_with_3plus_dead_modes": _mean(r["dead_modes"][keep] >= 3),
        "argmax_mode_usage": [float(v) for v in usage],
        "min_fde_mode_usage": [float(v) for v in winners],
        "top1_mode_accuracy": _mean(r["top1"][keep]),
        "mode_query_cosine": _dist(r["mode_query_cos"][keep]) if "mode_query_cos" in r else None,
        "agent_query_norm": _dist(r["agent_query_norm"][keep]) if "agent_query_norm" in r else None,
        "mean_probability_of_min_fde_mode": _mean(r["p_win"][keep]),
        "brier_excess_mean_one_minus_p_squared": _mean((1.0 - r["p_win"][keep]) ** 2),
        "min_fde_mode_is_dead_fraction": _mean(r["p_win"][keep] < DEAD_PROB),
        "endpoint_spread_mean_m": _dist(r["spread_mean"][keep]),
        "collapsed_fraction": _mean(r["spread_max"][keep] < COLLAPSE_M),
        "error_of_min_fde_mode_by_horizon_m": {
            name: _mean(r[f"err_{name}"][keep]) for name in HORIZONS
        },
    }


def d7_summary(r: dict, map_model: bool) -> dict:
    by_type = {}
    for index, name in enumerate(OBJECT_TYPES):
        member = r["focal_type"] == index
        if member.any():
            by_type[name] = core_summary(r, member)
    by_speed = {}
    for lo, hi in itertools.pairwise(SPEED_BINS):
        member = (r["focal_speed"] >= lo) & (r["focal_speed"] < hi)
        name = f"{lo:g}-{hi:g}m/s" if math.isfinite(hi) else f"{lo:g}m/s+"
        by_speed[name] = core_summary(r, member)
    out = {"by_focal_type": by_type, "by_focal_speed": by_speed}
    if map_model and "nf_min_fde" in r and r["nf_min_fde"].size:
        nf = {
            "n": int(r["nf_min_fde"].size),
            "minADE6": _mean(r["nf_min_ade"]),
            "minFDE6": _mean(r["nf_min_fde"]),
            "MR6": _mean(r["nf_min_fde"] > MISS_M),
            "by_type": {},
        }
        for index, name in enumerate(OBJECT_TYPES):
            member = r["nf_type"] == index
            if member.any():
                nf["by_type"][name] = {
                    "n": int(member.sum()),
                    "minFDE6": _mean(r["nf_min_fde"][member]),
                }
        out["non_focal_predicted_agents"] = nf
    return out


def d8_summary(r: dict) -> dict:
    keep = r["has_future"].astype(bool)
    out = {
        "constant_velocity_K1": {
            "minADE1": _mean(r["kin_cv_ade"][keep]),
            "minFDE1": _mean(r["kin_cv_fde"][keep]),
            "MR1": _mean(r["kin_cv_fde"][keep] > MISS_M),
        },
        "kinematic_K6": {
            "minADE6": _mean(r["kin_min_ade"][keep]),
            "minFDE6": _mean(r["kin_min_fde"][keep]),
            "MR6": _mean(r["kin_min_fde"][keep] > MISS_M),
        },
    }
    if "min_fde" in r:
        out["model_minFDE6_over_kinematic_minFDE6"] = _ratio(
            _mean(r["min_fde"][keep]), out["kinematic_K6"]["minFDE6"]
        )
    return out


def _ratio(a, b):
    return None if a is None or not b else a / b


def interpret(report: dict) -> list[str]:
    """Heuristic flags; thresholds are judgment calls, not statistical tests."""
    flags = []
    d0 = report.get("D0_precision", {})
    if (
        d0.get("relative_difference_bf16") is not None
        and abs(d0["relative_difference_bf16"]) > 0.01
    ):
        flags.append("D0: bf16 changes val minFDE6 by more than 1%.")
    if (
        d0.get("relative_difference_logged") is not None
        and abs(d0["relative_difference_logged"]) > 0.02
    ):
        flags.append("D0: could not reproduce the logged val minFDE6 (wrong checkpoint or cache?).")
    d1 = report.get("D1_train_vs_val", {})
    seen, val = d1.get("train_seen", {}), d1.get("val", {})
    unseen = d1.get("train_unseen", {})
    if seen.get("minFDE6") and val.get("minFDE6"):
        ratio = val["minFDE6"] / seen["minFDE6"]
        if ratio >= 1.25:
            flags.append(
                f"D1: val minFDE6 is {ratio:.2f}x the seen-train value: overfitting; "
                "more data (M2b) should help."
            )
        elif ratio <= 1.10:
            flags.append(
                f"D1: val/seen minFDE6 ratio {ratio:.2f}: little overfitting; the limit is "
                "capacity, loss or architecture, so more data alone may not help."
            )
        if unseen.get("minFDE6") and val["minFDE6"] > 1.10 * unseen["minFDE6"]:
            flags.append("D1: val is >10% worse than unseen train_fit rows: distribution shift?")
    d2 = report.get("D2_map_ablation", {}).get("relative_minFDE6_change", {})
    if d2.get("no_map") is not None and d2["no_map"] < 0.05:
        flags.append(f"D2: removing the map raises minFDE6 by only {100 * d2['no_map']:.1f}%.")
    if d2.get("permuted_map") is not None and d2["permuted_map"] < 0.10:
        flags.append(
            f"D2: a wrong scenario's map raises minFDE6 by only {100 * d2['permuted_map']:.1f}%."
        )
    d6v = report.get("D6_scales_modes", {}).get("val", {})
    qcos = (d6v.get("mode_query_cosine") or {}).get("p50")
    if qcos is not None and qcos > 0.9:
        flags.append(
            f"D6: the focal agent's 6 decoder queries are nearly identical (median cosine "
            f"{qcos:.2f}); modes must diverge from almost the same start."
        )
    tokens = report.get("D2_token_composition", {})
    ratio = (tokens.get("map_categorical_over_geometry") or {}).get("p50")
    if ratio is not None and ratio > 3.0:
        flags.append(
            f"D2: categorical embeddings are {ratio:.1f}x the geometry part of map tokens (median)."
        )
    cosine = tokens.get("map_token_mean_cosine_geometry_only")
    if cosine is not None and cosine > 0.9:
        flags.append(f"D2: map geometry encodings are nearly identical (mean cosine {cosine:.2f}).")
    d4 = report.get("D4_decoder_view", {})
    k = str(d4.get("decoder_k", DEFAULT_DECODER_K))
    in_view = d4.get("endpoint_lane_in_view", {}).get(k)
    missed = None if in_view is None else 1.0 - in_view
    if missed is not None and missed > 0.25:
        flags.append(
            f"D4: the lane nearest the true endpoint is outside the decoder's {k} tokens in "
            f"{100 * missed:.0f}% of scenarios."
        )
    frame = d4.get("frame_check_vehicles", {})
    if (frame.get("current_lane_distance_m") or {}).get("p50", 0.0) > 1.5:
        flags.append("D4: vehicles sit >1.5 m from the nearest lane (median): frame or map bug?")
    if (frame.get("fraction_heading_cos_below_0.5") or 0.0) > 0.1:
        flags.append("D4: >10% of vehicles disagree with their lane direction: frame bug?")
    d5 = report.get("D5_proposal_vs_refined", {})
    if d5:
        if d5["refined"]["minFDE6"] >= d5["proposal"]["minFDE6"]:
            flags.append("D5: refinement does not improve minFDE6 over the proposals.")
        if (d5.get("winner_mismatch_fraction") or 0.0) > 0.30:
            flags.append(
                "D5: proposal and refined min-FDE modes differ in "
                f"{100 * d5['winner_mismatch_fraction']:.0f}% of scenarios."
            )
    d6 = report.get("D6_scales_modes", {}).get("val", {})
    share = d6.get("inverse_scale_share_steps_1_20_21_40_41_60")
    if share and share[0] is not None and share[0] > 0.6:
        flags.append(
            f"D6: {100 * share[0]:.0f}% of the Laplace location-gradient weight (1/b) falls on "
            "the first 2 s; the 6 s endpoint is weakly supervised."
        )
    last = list(d6.get("trained_mode_calibration_by_second", {}).values())
    if last and max(last[-1]["error_over_scale"]) > 1.5:
        flags.append("D6: scales at 5-6 s are >1.5x too small on val (overconfident).")
    if (d6.get("dead_mode_fraction") or 0.0) > 0.3:
        flags.append("D6: more than 30% of mode probabilities are below 0.01.")
    usage = d6.get("min_fde_mode_usage") or []
    if usage and max(usage) > 0.5:
        flags.append("D6: one mode index is the best mode in >50% of scenarios (mode collapse).")
    if (d6.get("collapsed_fraction") or 0.0) > 0.2:
        flags.append("D6: all 6 endpoints lie within 2 m of each other in >20% of scenarios.")
    signal = report.get("D10_motion_prior", {}).get("training_signal", {})
    focal_rate = signal.get("focal_start_rate_when_stationary")
    run_w = signal.get("run_other_agent_weight")
    if focal_rate and run_w is not None:
        weighted = (signal["by_other_agent_weight"].get(f"{run_w:g}") or {}).get(
            "start_rate_when_stationary"
        )
        if weighted is not None and weighted < 0.5 * focal_rate:
            flags.append(
                f"D10: in the training loss, stationary agents start moving in {100 * weighted:.0f}%"
                f" of the weighted cases, but {100 * focal_rate:.0f}% of stationary focal agents "
                "start: the loss teaches a 'stays put' prior that is wrong for the focal agent."
            )
    d9 = report.get("D9_gradient_health", {})
    clipped = d9.get("fraction_effective_batches_above_clip")
    if clipped is None:
        clipped = d9.get("fraction_micro_batches_above_clip")
    if clipped is not None and clipped > 0.5:
        flags.append(
            f"D9: {100 * clipped:.0f}% of steps exceed the clip norm {MAX_GRAD_NORM:g}. Under AdamW "
            "a uniform rescale mostly cancels, but clipping equalizes batches and so damps "
            "batches with large errors."
        )
    still_share = (d9.get("regression_gradient_norm_share_stationary_moving") or [None])[0]
    if still_share is not None and still_share > 0.4:
        flags.append(
            f"D9: agents stationary at t = 49 carry {100 * still_share:.0f}% of the regression "
            "gradient norm."
        )
    gshare = d9.get("regression_gradient_norm_share_0_2s_2_4s_4_6s")
    if gshare and gshare[2] < 0.2:
        flags.append(
            f"D9: the 4-6 s steps carry only {100 * gshare[2]:.0f}% of the regression gradient."
        )
    ratio = report.get("D8_kinematic", {}).get("model_minFDE6_over_kinematic_minFDE6")
    if ratio is not None and ratio > 0.85:
        flags.append(f"D8: the model's minFDE6 is {ratio:.2f}x a 6-mode kinematic baseline.")
    return flags


# -- console ---------------------------------------------------------------------------------


def _f(value, digits=3, pct=False) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:.1f}%" if pct else f"{value:.{digits}f}"


def console_summary(report: dict) -> str:
    lines = [f"Diagnosis of {report['checkpoint'] or 'cache only (--model-free)'}"]
    if report.get("model_name"):
        lines[0] += f" ({report['model_name']}, head={report.get('head')})"
    d0 = report.get("D0_precision")
    if d0:
        lines.append(
            f"D0 precision   val minFDE6 fp32 {_f(d0.get('minFDE6_fp32'))} | bf16 "
            f"{_f(d0.get('minFDE6_bf16'))} | logged {_f(d0.get('minFDE6_logged'))}"
        )
    d1 = report.get("D1_train_vs_val")
    if d1:
        for name in ("train_seen", "train_unseen", "val"):
            s = d1.get(name)
            if s and s.get("n"):
                lines.append(
                    f"D1 {name:12s} n={s['n']:6d} minADE6 {_f(s.get('minADE6'))} minFDE6 "
                    f"{_f(s.get('minFDE6'))} MR6 {_f(s.get('MR6'))} brier "
                    f"{_f(s.get('brier_minFDE6'))} NLL {_f(s.get('nll_refined_trained_mode'))}"
                )
    d2 = report.get("D2_map_ablation")
    if d2:
        change = d2["relative_minFDE6_change"]
        lines.append(
            f"D2 map         intact {_f(d2['intact'].get('minFDE6'))} | no map "
            f"{_f(d2['no_map'].get('minFDE6'))} ({_f(change['no_map'], pct=True)}) | permuted "
            f"{_f(d2['permuted_map'].get('minFDE6'))} ({_f(change['permuted_map'], pct=True)})"
        )
    tokens = report.get("D2_token_composition")
    if tokens:
        lines.append(
            f"D2 tokens      map |geometry| p50 {_f(tokens['map_geometry_norm']['p50'], 1)} vs "
            f"|categorical| {_f(tokens['map_categorical_norm']['p50'], 1)} | geometry cosine "
            f"{_f(tokens['map_token_mean_cosine_geometry_only'], 2)} | agent |temporal| "
            f"{_f(tokens['agent_temporal_norm']['p50'], 1)} vs |type| "
            f"{_f(tokens['agent_type_norm']['p50'], 1)}"
        )
    d4 = report.get("D4_decoder_view")
    if d4:
        k = str(d4["decoder_k"])
        fusion = d4.get("fusion_agent_tokens_of_focal") or {}
        present = d4.get("present_agents") or {}
        lines.append(
            f"D4 fusion      focal attends to {_f(fusion.get('p50'), 0)} agents (p50) of "
            f"{_f(present.get('p50'), 0)} present"
            + (
                f" | |mode_embed| {report['mode_embed_norm']:.1f}"
                if report.get("mode_embed_norm")
                else ""
            )
        )
        lines.append(
            f"D4 view k={k}   radius p50 {_f(d4['view_radius_m']['p50'], 1)} m | map tokens p50 "
            f"{_f(d4['map_tokens_in_view']['p50'], 0)} | endpoint lane in view "
            f"{_f(d4['endpoint_lane_in_view'][k], pct=True)} (k=96 "
            f"{_f(d4['endpoint_lane_in_view'].get('96'), pct=True)}, map-only "
            f"{_f(d4['endpoint_lane_in_view_map_only'], pct=True)}) | endpoint beyond radius "
            f"{_f(d4['endpoint_beyond_view_radius'], pct=True)}"
        )
        for name, b in d4.get("by_endpoint_distance", {}).items():
            lines.append(
                f"   endpoint {name:8s} n={b['n']:6d} minFDE6 {_f(b['minFDE6'])} MR6 "
                f"{_f(b['MR6'])} lane in view {_f(b['endpoint_lane_in_view'], pct=True)} "
                f"(minFDE6 in/out {_f(b['minFDE6_lane_in_view'])}/"
                f"{_f(b['minFDE6_lane_not_in_view'])}) collapsed "
                f"{_f(b['collapsed_fraction'], pct=True)} dead {_f(b['dead_mode_fraction'], pct=True)}"
                + (
                    f" query cos {_f(b['mode_query_cosine'], 2)}"
                    if b.get("mode_query_cosine") is not None
                    else ""
                )
            )
    d5 = report.get("D5_proposal_vs_refined")
    if d5:
        lines.append(
            f"D5 refinement  proposal minFDE6 {_f(d5['proposal']['minFDE6'])} -> refined "
            f"{_f(d5['refined']['minFDE6'])} | better {_f(d5['refined_better_fraction'], pct=True)}"
            f" worse {_f(d5['refined_worse_fraction'], pct=True)} | winner mismatch "
            f"{_f(d5['winner_mismatch_fraction'], pct=True)}"
        )
    d6 = report.get("D6_scales_modes", {})
    for name in ("train_seen", "val"):
        s = d6.get(name)
        if not s:
            continue
        cal = list(s["trained_mode_calibration_by_second"].values())
        last = cal[-1]["error_over_scale"] if cal else [None, None]
        share = s["inverse_scale_share_steps_1_20_21_40_41_60"]
        lines.append(
            f"D6 {name:10s} 1/b share 0-2s/2-4s/4-6s {_f(share[0], pct=True)}/"
            f"{_f(share[1], pct=True)}/{_f(share[2], pct=True)} | |e|/b at 5-6 s "
            f"{_f(last[0], 2)}/{_f(last[1], 2)} | scales<0.05 m at 1 s "
            f"{_f(s['scales_all_modes']['1s']['fraction_below_0.05m'], pct=True)} | dead modes "
            f"{_f(s['dead_mode_fraction'], pct=True)} | collapsed {_f(s['collapsed_fraction'], pct=True)}"
            f" | top-1 {_f(s['top1_mode_accuracy'], pct=True)}"
            f" | best mode dead {_f(s['min_fde_mode_is_dead_fraction'], pct=True)}"
            + (
                f" | mode-query cos p50 {_f(s['mode_query_cosine']['p50'], 2)}"
                if s.get("mode_query_cosine")
                else ""
            )
        )
    d7 = report.get("D7_breakdown")
    if d7:
        parts = [
            f"{name} {_f(s.get('minFDE6'), 2)} (n={s['n']})"
            for name, s in d7["by_focal_type"].items()
        ]
        lines.append("D7 focal type  " + " | ".join(parts))
        nf = d7.get("non_focal_predicted_agents")
        if nf:
            lines.append(
                f"D7 non-focal   n={nf['n']} minFDE6 {_f(nf['minFDE6'])} MR6 {_f(nf['MR6'])}"
            )
    d8 = report.get("D8_kinematic")
    if d8:
        lines.append(
            f"D8 kinematic   CV minFDE1 {_f(d8['constant_velocity_K1']['minFDE1'])} | 6-mode "
            f"minFDE6 {_f(d8['kinematic_K6']['minFDE6'])} | model/kinematic "
            f"{_f(d8.get('model_minFDE6_over_kinematic_minFDE6'), 2)}"
        )
    d10 = report.get("D10_motion_prior")
    if d10:
        parts = []
        for name, entry in d10["focal_by_motion"].items():
            text = f"{name} {_f(entry['share'], pct=True)}"
            if entry.get("minFDE6") is not None:
                text += (
                    f" (minFDE6 {_f(entry['minFDE6'], 2)}, MR6 {_f(entry['MR6'], 2)}, "
                    f"p {_f(entry['probability_of_min_fde_mode'], 2)})"
                )
            parts.append(text)
        lines.append("D10 focal      " + " | ".join(parts))
        signal = d10["training_signal"]
        rates = []
        for w, v in signal["by_other_agent_weight"].items():
            share = v["loss_weight_share"]["still_stays"] + v["loss_weight_share"]["still_starts"]
            rates.append(
                f"w={w}: start {_f(v['start_rate_when_stationary'], pct=True)}, "
                f"{_f(share, pct=True)} of the loss"
            )
        lines.append(
            "D10 loss prior stationary agents "
            + " | ".join(rates)
            + f" | focal only {_f(signal['focal_start_rate_when_stationary'], pct=True)} start"
            + f" ({signal.get('source', '')})"
        )
    d9 = report.get("D9_gradient_health")
    if d9:
        g = d9["regression_gradient_norm_share_0_2s_2_4s_4_6s"]
        lines.append(
            f"D9 gradients   norm p50 micro {_f((d9['grad_norm_micro_batch'] or {}).get('p50'), 2)}"
            f" (above clip {_f(d9['fraction_micro_batches_above_clip'], pct=True)}) | effective "
            f"{_f((d9['grad_norm_effective_batch_of_2'] or {}).get('p50'), 2)} (above clip "
            f"{_f(d9['fraction_effective_batches_above_clip'], pct=True)}) | regression gradient "
            f"0-2s/2-4s/4-6s {_f(g[0], pct=True)}/{_f(g[1], pct=True)}/{_f(g[2], pct=True)}"
        )
        sm = d9.get("regression_gradient_norm_share_stationary_moving") or [None, None]
        ws = d9.get("loss_weight_share_stationary_moving") or [None, None]
        nll = d9.get("mean_step_nll_stationary_moving") or [None, None]
        lines.append(
            f"D9 by motion   stationary/moving agents: regression gradient {_f(sm[0], pct=True)}/"
            f"{_f(sm[1], pct=True)} | loss weight {_f(ws[0], pct=True)}/{_f(ws[1], pct=True)}"
            f" | mean NLL per step {_f(nll[0], 2)}/{_f(nll[1], 2)}"
        )
    lines.append("Flags (heuristic):")
    lines += [f"  - {flag}" for flag in report["flags"]] or ["  - none"]
    return "\n".join(lines)


# -- main ------------------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Root-cause diagnostics for an M2a run.")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/m2a_oriented/final.pt"))
    parser.add_argument("--model-free", action="store_true", help="D4 geometry and D8 only")
    parser.add_argument("--run-dir", type=Path, help="run directory (default: checkpoint's)")
    parser.add_argument("--cache-dir", type=Path, help="default: from the run's metrics.json")
    parser.add_argument("--val-split", default="val_dev")
    parser.add_argument("--train-split", help="default: from the run's metrics.json")
    parser.add_argument("--train-rows", type=int, default=12_000, help="rows per train set")
    parser.add_argument("--subset-fraction", type=float, help="override the run's subset")
    parser.add_argument("--subset-seed", type=int, help="override the run's subset seed")
    parser.add_argument("--max-val-scenarios", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--no-bf16", action="store_true", help="skip the D0 bf16 pass")
    parser.add_argument("--no-ablation", action="store_true", help="skip the D2 passes")
    parser.add_argument("--no-train", action="store_true", help="skip the D1 train passes")
    parser.add_argument(
        "--grad-batches", type=int, default=20, help="D9 micro-batches (0 skips D9)"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    for split in (args.val_split, args.train_split):
        if split == "val_final":
            parser.error("val_final is locked; diagnostics never read it")
    if args.batch_size < 1 or args.num_workers < 0 or args.train_rows < 1:
        parser.error("--batch-size and --train-rows must be >= 1, --num-workers >= 0")
    return args


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return value.as_posix()
    return value


def _sample(rows: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    if len(rows) <= count:
        return rows
    return np.sort(rng.choice(rows, size=count, replace=False))


def run(args: argparse.Namespace) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = args.run_dir or args.checkpoint.parent
    metrics_path = run_dir / "metrics.json"
    run_log = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
    run_args = run_log.get("args", {})
    cache_dir = args.cache_dir or Path(run_args.get("cache_dir") or "cache")
    report: dict = {
        "checkpoint": None if args.model_free else args.checkpoint.as_posix(),
        "device": device.type,
        "cache_dir": cache_dir.as_posix(),
        "val_split": args.val_split,
        "passes": {},
    }

    model, criterion, map_model, decoder_k = None, None, False, DEFAULT_DECODER_K
    if not args.model_free:
        model, checkpoint = load_model(args.checkpoint)
        model.to(device).eval()
        map_model = isinstance(model, HiVTLiteMap)
        decoder_k = model.decoder_knn if map_model else DEFAULT_DECODER_K
        other = float(run_args.get("other_agent_weight", 0.5))
        criterion = HiVTLiteMapLoss(other_weight=other) if map_model else HiVTLiteLoss()
        report.update(
            checkpoint_sha256=file_sha256(args.checkpoint),
            model_name=checkpoint.get("model_name", "hivt_lite"),
            model_config=checkpoint.get("model_config", {}),
            head=checkpoint.get("model_config", {}).get("head"),
            epoch=checkpoint.get("epoch"),
            parameters=sum(p.numel() for p in model.parameters()),
        )

    val_set = CachedSceneDataset(cache_dir, args.val_split, fields=FIELDS)
    val_rows = np.arange(len(val_set))
    if args.max_val_scenarios is not None:
        val_rows = val_rows[: args.max_val_scenarios]
    base = {"map_model": map_model, "decoder_k": decoder_k, "criterion": criterion}
    if map_model:
        capture: dict = {}

        def keep_query(module, inputs):
            capture["query"] = inputs[0].detach()

        model.proposal_cross[0].register_forward_pre_hook(keep_query)
        all_agents = getattr(model, "agent_neighbors", "knn") == "all_agents"
        base.update(capture=capture, model=model, fusion_k=None if all_agents else model.knn)
        report["mode_embed_norm"] = float(model.mode_embed.detach().norm(dim=-1).mean())

    def timed(name, *pass_args, **ctx):
        result = run_pass(*pass_args, device, args, {**base, **ctx})
        report["passes"][name] = {"rows": result["_rows"], "seconds": result["_seconds"]}
        print(f"pass {name}: {result['_rows']} scenarios in {result['_seconds']:.1f}s", flush=True)
        return result

    val = timed(
        "val_fp32", model, val_set, val_rows, "intact", "off", geometry=True, kinematic=True
    )
    run_weight = None
    if model is not None:
        run_weight = float(run_args.get("other_agent_weight", 0.5)) if map_model else 0.0
    report["D10_motion_prior"] = d10_summary(val, motion_composition(val, run_weight))
    report["D10_motion_prior"]["training_signal"]["source"] = f"{args.val_split} (no train pass)"
    report["D4_decoder_view"] = d4_summary(val, decoder_k)
    report["D8_kinematic"] = d8_summary(val)
    if model is not None:
        logged = (run_log.get("history") or [{}])[-1].get("minFDE6")
        d0 = {"minFDE6_fp32": core_summary(val).get("minFDE6"), "minFDE6_logged": logged}
        if not args.no_bf16:
            bf16 = timed(
                "val_bf16",
                model,
                val_set,
                val_rows,
                "intact",
                "bf16",
                geometry=False,
                kinematic=False,
            )
            d0["minFDE6_bf16"] = core_summary(bf16).get("minFDE6")
            d0["relative_difference_bf16"] = _ratio(d0["minFDE6_bf16"], d0["minFDE6_fp32"])
            if d0["relative_difference_bf16"] is not None:
                d0["relative_difference_bf16"] -= 1.0
        # Training validated under bf16 autocast, so compare the log with the bf16 pass.
        compared = d0.get("minFDE6_bf16") or d0["minFDE6_fp32"]
        if logged and compared is not None:
            d0["relative_difference_logged"] = compared / logged - 1.0
            if args.max_val_scenarios is not None:
                d0["note"] = "--max-val-scenarios is set: the logged value covers all rows"
        report["D0_precision"] = d0

        d1 = {"val": core_summary(val), "val_loss_terms": loss_summary(val)}
        if (run_log.get("history") or [{}])[-1].get("train_loss") is not None:
            d1["logged_last_train_loss_with_dropout"] = run_log["history"][-1]["train_loss"]
        d6 = {"val": d6_summary(val)}
        if not args.no_train:
            train_split = args.train_split or run_args.get("train_split") or "train_fit"
            train_set = CachedSceneDataset(cache_dir, train_split, fields=FIELDS)
            fraction = (
                args.subset_fraction
                if args.subset_fraction is not None
                else run_args.get("train_subset_fraction")
            )
            seed = (
                args.subset_seed
                if args.subset_seed is not None
                else run_args.get("train_subset_seed", 7)
            )
            ids = train_set.scenario_ids()
            seen = (
                np.arange(len(ids))
                if fraction is None
                else np.array(subset_rows(ids, fraction, seed), dtype=np.int64)
            )
            if run_args.get("max_train_scenarios"):
                seen = seen[: run_args["max_train_scenarios"]]
            unseen = np.setdiff1d(np.arange(len(ids)), seen)
            rng = np.random.default_rng(args.seed)
            d1["train_definition"] = {
                "split": train_split,
                "subset_fraction": fraction,
                "subset_seed": seed,
                "seen_rows": len(seen),
                "unseen_rows": len(unseen),
                "source": "metrics.json" if run_args else "command line / defaults",
            }
            seen_result = timed(
                "train_seen",
                model,
                train_set,
                _sample(seen, args.train_rows, rng),
                "intact",
                "off",
                geometry=False,
                kinematic=False,
            )
            d1["train_seen"] = core_summary(seen_result)
            composition = motion_composition(seen_result, run_weight)
            composition["source"] = f"{train_split} rows the model trained on (sample)"
            report["D10_motion_prior"]["training_signal"] = composition
            d1["train_seen_loss_terms"] = loss_summary(seen_result)
            d6["train_seen"] = d6_summary(seen_result)
            if args.grad_batches:
                started = time.perf_counter()
                report["D9_gradient_health"] = gradient_health(
                    model,
                    train_set,
                    _sample(seen, args.grad_batches * int(run_args.get("batch_size", 32)), rng),
                    criterion,
                    map_model,
                    device,
                    int(run_args.get("batch_size", 32)),
                    args.grad_batches,
                )
                seconds = time.perf_counter() - started
                report["passes"]["gradients"] = {"batches": args.grad_batches, "seconds": seconds}
                print(f"pass gradients: {args.grad_batches} batches in {seconds:.1f}s", flush=True)
            if len(unseen):
                unseen_result = timed(
                    "train_unseen",
                    model,
                    train_set,
                    _sample(unseen, args.train_rows, rng),
                    "intact",
                    "off",
                    geometry=False,
                    kinematic=False,
                )
                d1["train_unseen"] = core_summary(unseen_result)
                d1["train_unseen_loss_terms"] = loss_summary(unseen_result)
        report["D1_train_vs_val"] = d1
        report["D6_scales_modes"] = d6

        if map_model:
            report["D5_proposal_vs_refined"] = d5_summary(val)
            sample = val_set.__getitems__(val_rows[: args.batch_size].tolist())
            report["D2_token_composition"] = token_composition(
                model, {name: value.to(device) for name, value in sample.items()}
            )
            if not args.no_ablation:
                d2 = {"intact": core_summary(val)}
                for variant in ("no_map", "permuted_map"):
                    result = timed(
                        f"val_{variant}",
                        model,
                        val_set,
                        val_rows,
                        variant,
                        "off",
                        geometry=False,
                        kinematic=False,
                    )
                    d2[variant] = core_summary(result)
                d2["relative_minFDE6_change"] = {
                    variant: (
                        _ratio(d2[variant].get("minFDE6"), d2["intact"].get("minFDE6")) or 1.0
                    )
                    - 1.0
                    for variant in ("no_map", "permuted_map")
                }
                report["D2_map_ablation"] = d2
        report["D7_breakdown"] = d7_summary(val, map_model)

    report["flags"] = interpret(report)
    return _clean(report)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = run(args)
    if args.out is not None:
        out = args.out
    elif args.model_free:
        out = Path("runs") / f"diagnosis_model_free_{args.val_split}.json"
    else:
        out = (args.run_dir or args.checkpoint.parent) / "diagnosis.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out, report)
    print(console_summary(report))
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
