"""HiVT-Lite-Map: a lean map-aware forecaster with an oriented Laplace head (task M2a).

Design (design.md §5), in short:

- Agents keep the HiVT-Lite temporal encoder (each history in its own frame) plus
  an object-type embedding. Map elements (lane centerlines, crosswalk edges) are
  encoded by a two-stage PointNet in their own frame.
- Three relative-pose attention layers fuse agent and map tokens. Each token
  attends to its ``knn`` nearest valid tokens by anchor distance; tokens interact
  only through Fourier features of (distance, bearing, relative heading).
- Up to 8 predicted agents get 6 mode queries each. Two proposal layers (scene
  cross-attention, mode self-attention) give Cartesian proposals; one refinement
  layer (QCNet-style, gradient stopped at the proposal) gives offsets, Laplace
  scales and mode logits.
- ``head="oriented"`` predicts scales along and across each mode's direction of
  motion (``scale_axes``); ``head="isotropic"`` predicts them along the agent's
  heading at its last observed step, the ablation in design.md §5.4.

Options added after the M2a diagnosis (``docs/m2a_audit.md``); the defaults reproduce
the M2a model exactly:

- ``mode_query="concat"`` builds each mode query from ``[LayerNorm(agent token);
  mode embedding]`` with an MLP, as HiVT-Lite's decoder does, instead of adding the
  mode embedding to the much larger agent token ("add").
- ``agent_neighbors="all_agents"`` lets every agent token attend to all agent slots
  (HiVT-Lite's interaction) plus its ``agent_map_knn`` nearest map elements, instead
  of its ``knn`` nearest tokens of either kind ("knn"). Map tokens keep "knn".
- ``decoder_knn`` at or above the token count (32 + M) makes the decoder attend to
  every valid token.

Outputs are expressed in the frame of agent 0 (the focal agent) at its last
observed state, which is the dataset's focal frame, so the model is invariant to
rigid transformations of the whole input scene.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.data.cache_schema import NUM_OBJECT_TYPES

_LENGTH_SCALE = 10.0  # meters per network unit, as in HiVT-Lite
NUM_KINDS, NUM_LANE_TYPES, NUM_MARKS = 2, 4, 4
MAP_KEYS = (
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
)


def _mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, out_dim)
    )


def _rotate_inverse(vec: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate 2D vectors by -theta."""
    x, y = vec[..., 0], vec[..., 1]
    return torch.stack([cos * x + sin * y, cos * y - sin * x], dim=-1)


def _rotate(vec: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate 2D vectors by +theta."""
    x, y = vec[..., 0], vec[..., 1]
    return torch.stack([cos * x - sin * y, sin * x + cos * y], dim=-1)


def _gather(x: Tensor, index: Tensor) -> Tensor:
    """``x`` [B, N, ...], ``index`` [B, ...idx] -> [B, ...idx, ...]."""
    B = x.shape[0]
    flat = index.reshape(B, -1)
    out = x[torch.arange(B, device=x.device)[:, None], flat]
    return out.reshape(*index.shape, *x.shape[2:])


def nearest(query_pos: Tensor, key_pos: Tensor, key_valid: Tensor, k: int):
    """Indices ``[B, Q, k]`` of the ``k`` nearest valid keys to each query, and their mask."""
    k = min(k, key_pos.shape[1])
    distance = torch.cdist(query_pos.float(), key_pos.float())
    distance = distance.masked_fill(~key_valid[:, None, :], math.inf)
    neighbour_distance, index = distance.topk(k, dim=-1, largest=False)
    return index, torch.isfinite(neighbour_distance)


def knn_indices(anchors: Tensor, valid: Tensor, k: int, queries: Tensor | None = None):
    """Nearest valid tokens by anchor distance.

    Args:
        anchors: [B, N, 2] token positions; the only tensor the search uses.
        valid: bool [B, N].
        k: neighbours per query (capped at N).
        queries: optional [B, Q] token indices; default every token. A query always
            has itself as a neighbour, so padding tokens attend only to themselves.

    Returns:
        ``(index [B, Q, k], mask [B, Q, k])``.
    """
    if anchors.dim() != 3 or anchors.shape[-1] != 2:
        raise ValueError(f"knn search expects [B, N, 2] anchors, got {tuple(anchors.shape)}")
    B, N, _ = anchors.shape
    k = min(k, N)
    query_anchor = anchors if queries is None else _gather(anchors, queries)
    distance = torch.cdist(query_anchor.float(), anchors.float())  # [B, Q, N]
    distance = distance.masked_fill(~valid[:, None, :], math.inf)
    query_index = (
        torch.arange(N, device=anchors.device).expand(B, N) if queries is None else queries
    )
    self_hit = torch.arange(N, device=anchors.device)[None, None, :] == query_index[..., None]
    distance = distance.masked_fill(self_hit, -1.0)
    neighbour_distance, index = distance.topk(k, dim=-1, largest=False)
    return index, torch.isfinite(neighbour_distance)


class FourierRelation(nn.Module):
    """Relative pose of j seen from i -> embedding: Fourier features of 5 scalars."""

    def __init__(self, dim: int, frequencies: int = 8) -> None:
        super().__init__()
        self.freqs = nn.Parameter(torch.randn(5, frequencies) * 1.0)
        self.proj = _mlp(5 * (2 * frequencies + 1), dim, dim)

    def forward(self, features: Tensor) -> Tensor:
        angle = features[..., None] * self.freqs * (2 * math.pi)
        fourier = torch.cat([angle.cos(), angle.sin(), features[..., None]], dim=-1)
        return self.proj(fourier.flatten(-2))


def relative_pose(pos_i, cos_i, sin_i, pos_j, cos_j, sin_j) -> Tensor:
    """(distance, bearing cos/sin, relative heading cos/sin) of j from i; [..., 5]."""
    local = _rotate_inverse(pos_j - pos_i, cos_i, sin_i)
    distance = torch.linalg.vector_norm(local, dim=-1)
    safe = distance.clamp(min=1e-6)
    bearing_cos = torch.where(distance > 1e-6, local[..., 0] / safe, torch.ones_like(distance))
    bearing_sin = torch.where(distance > 1e-6, local[..., 1] / safe, torch.zeros_like(distance))
    heading_cos = cos_i * cos_j + sin_i * sin_j
    heading_sin = cos_i * sin_j - sin_i * cos_j
    return torch.stack(
        [distance / (5 * _LENGTH_SCALE), bearing_cos, bearing_sin, heading_cos, heading_sin], -1
    )


class RelativeCrossAttention(nn.Module):
    """Queries attend to gathered keys whose keys and values include a relation embedding.

    ``x`` [B, Q, *, D] (``*`` e.g. modes, sharing the same neighbours),
    ``context`` [B, Q, k, D], ``rel`` [B, Q, k, D], ``mask`` bool [B, Q, k].
    """

    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.norm_q, self.norm_kv = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.q, self.k, self.v = nn.Linear(dim, dim), nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.rel_k, self.rel_v = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, context: Tensor, rel: Tensor, mask: Tensor) -> Tensor:
        extra = x.dim() - 3  # number of broadcast dimensions such as modes
        H, d = self.heads, self.head_dim
        kv = self.norm_kv(context)
        k = (self.k(kv) + self.rel_k(rel)).unflatten(-1, (H, d))  # [B, Q, k, H, d]
        v = (self.v(kv) + self.rel_v(rel)).unflatten(-1, (H, d))
        q = self.q(self.norm_q(x)).unflatten(-1, (H, d))  # [B, Q, *, H, d]
        for _ in range(extra):
            k, v = k.unsqueeze(2), v.unsqueeze(2)
        scores = (q.unsqueeze(-3) * k).sum(-1).float() / math.sqrt(d)  # [B, Q, *, k, H]
        m = mask
        for _ in range(extra):
            m = m.unsqueeze(2)
        scores = scores.masked_fill(~m[..., None], torch.finfo(scores.dtype).min)
        weights = self.dropout(scores.softmax(dim=-2)).to(v.dtype)
        message = (weights[..., None] * v).sum(dim=-3).flatten(-2)
        x = x + self.dropout(self.out(message))
        return x + self.dropout(self.ffn(x))


class ModeSelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(
            dim, heads, 4 * dim, dropout, activation="gelu", batch_first=True, norm_first=True
        )

    def forward(self, x: Tensor) -> Tensor:
        shape = x.shape
        return self.layer(x.reshape(-1, shape[-2], shape[-1])).reshape(shape)


class HiVTLiteMap(nn.Module):
    """Predict 6 Laplace trajectory modes for up to 8 agents, map- and interaction-aware."""

    input_keys = ("agent_hist", "agent_hist_mask", *MAP_KEYS)

    def __init__(
        self,
        dim: int = 128,
        heads: int = 8,
        temporal_layers: int = 2,
        fusion_layers: int = 3,
        proposal_layers: int = 2,
        num_modes: int = 6,
        hist_steps: int = 50,
        fut_steps: int = 60,
        knn: int = 32,
        decoder_knn: int = 48,
        head: str = "oriented",
        dropout: float = 0.1,
        min_scale: float = 1e-3,
        mode_query: str = "add",
        agent_neighbors: str = "knn",
        agent_map_knn: int = 32,
    ) -> None:
        super().__init__()
        if head not in ("oriented", "isotropic"):
            raise ValueError("head must be 'oriented' or 'isotropic'")
        if mode_query not in ("add", "concat"):
            raise ValueError("mode_query must be 'add' or 'concat'")
        if agent_neighbors not in ("knn", "all_agents"):
            raise ValueError("agent_neighbors must be 'knn' or 'all_agents'")
        self.config = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        self.num_modes, self.fut_steps, self.hist_steps = num_modes, fut_steps, hist_steps
        self.knn, self.decoder_knn, self.head, self.min_scale = knn, decoder_knn, head, min_scale
        self.mode_query, self.agent_neighbors = mode_query, agent_neighbors
        self.agent_map_knn = agent_map_knn

        # Agents: HiVT-Lite temporal encoder plus a type embedding.
        self.step_embed = _mlp(8, dim, dim)
        self.type_embed = nn.Embedding(NUM_OBJECT_TYPES + 1, dim)
        self.summary_token = nn.Parameter(torch.zeros(dim))
        self.time_embed = nn.Parameter(torch.zeros(hist_steps + 1, dim))
        nn.init.trunc_normal_(self.summary_token, std=0.02)
        nn.init.trunc_normal_(self.time_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(
            dim, heads, 4 * dim, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.temporal = nn.TransformerEncoder(layer, temporal_layers, enable_nested_tensor=False)

        # Map elements: two-stage PointNet in the element frame.
        self.point_embed = _mlp(5, dim // 2, dim // 2)
        self.point_mix = _mlp(dim, dim, dim)
        self.kind_embed = nn.Embedding(NUM_KINDS, dim)
        self.lane_type_embed = nn.Embedding(NUM_LANE_TYPES, dim)
        self.flag_embed = nn.ModuleList(nn.Embedding(n, dim) for n in (2, NUM_MARKS, NUM_MARKS))

        # Scene fusion.
        self.relation = FourierRelation(dim)
        self.fusion = nn.ModuleList(
            RelativeCrossAttention(dim, heads, dropout) for _ in range(fusion_layers)
        )

        # Decoder.
        self.decoder_relation = FourierRelation(dim)
        self.mode_embed = nn.Parameter(torch.empty(num_modes, dim))
        nn.init.trunc_normal_(self.mode_embed, std=1.0)
        if mode_query == "concat":  # created only when used, so old checkpoints still load
            self.query_norm = nn.LayerNorm(dim)
            self.query_init = _mlp(2 * dim, 2 * dim, dim)
        self.proposal_cross = nn.ModuleList(
            RelativeCrossAttention(dim, heads, dropout) for _ in range(proposal_layers)
        )
        self.proposal_self = nn.ModuleList(
            ModeSelfAttention(dim, heads, dropout) for _ in range(proposal_layers)
        )
        self.proposal_loc = _mlp(dim, dim, fut_steps * 2)
        self.proposal_scale = _mlp(dim, dim, fut_steps * 2)
        self.refine_gru = nn.GRU(2, dim, batch_first=True)
        self.refine_in = _mlp(2 * dim, dim, dim)
        self.refine_cross = RelativeCrossAttention(dim, heads, dropout)
        self.refine_self = ModeSelfAttention(dim, heads, dropout)
        self.refine_loc = _mlp(dim, dim, fut_steps * 2)
        self.refine_scale = _mlp(dim, dim, fut_steps * 2)
        self.pi_head = _mlp(dim, dim, 1)

    @staticmethod
    def _relation(embed, pos, cos, sin, index, queries=slice(None)) -> Tensor:
        """Relation embedding of each query token to its gathered neighbours."""
        return embed(
            relative_pose(
                pos[:, queries, None],
                cos[:, queries, None],
                sin[:, queries, None],
                _gather(pos, index),
                _gather(cos, index),
                _gather(sin, index),
            )
        )

    # -- encoders ---------------------------------------------------------------------

    def _encode_agents(self, agent_hist: Tensor, mask: Tensor, agent_type: Tensor):
        B, A, T, _ = agent_hist.shape
        hist = torch.where(mask[..., None], agent_hist.float(), 0.0)
        steps = torch.arange(T, device=hist.device)
        last = torch.where(mask, steps, -1).amax(dim=-1).clamp(min=0)
        ref = hist.gather(2, last[..., None, None].expand(B, A, 1, 6)).squeeze(2)
        ref_pos, ref_cos, ref_sin = ref[..., :2], ref[..., 4], ref[..., 5]
        norm = torch.sqrt(ref_cos**2 + ref_sin**2).clamp(min=1e-6)
        ref_cos, ref_sin = ref_cos / norm, ref_sin / norm
        present = mask.any(dim=-1)
        ref_cos = torch.where(present, ref_cos, torch.ones_like(ref_cos))
        ref_sin = torch.where(present, ref_sin, torch.zeros_like(ref_sin))

        cos, sin = ref_cos[..., None], ref_sin[..., None]
        pos = _rotate_inverse(hist[..., :2] - ref_pos[:, :, None], cos, sin)
        vel = _rotate_inverse(hist[..., 2:4], cos, sin)
        direction = _rotate_inverse(hist[..., 4:6], cos, sin)
        motion = torch.zeros_like(pos)
        both = mask[..., 1:] & mask[..., :-1]
        motion[..., 1:, :] = torch.where(both[..., None], pos[..., 1:, :] - pos[..., :-1, :], 0.0)
        feats = torch.cat([pos / _LENGTH_SCALE, motion, vel / _LENGTH_SCALE, direction], dim=-1)
        feats = torch.where(mask[..., None], feats, 0.0)

        tokens = self.step_embed(feats).reshape(B * A, T, -1)
        summary = self.summary_token.to(tokens.dtype).expand(B * A, 1, -1)
        tokens = torch.cat([tokens, summary], dim=1) + self.time_embed
        padding = F.pad(~mask.reshape(B * A, T), (0, 1), value=False)
        x = self.temporal(tokens, src_key_padding_mask=padding)[:, -1].reshape(B, A, -1)
        x = x + self.type_embed(agent_type.long().clamp(0, NUM_OBJECT_TYPES))
        return x, ref_pos, ref_cos, ref_sin, present

    def _encode_map(self, lane_local, lane_width, lane_valid, kind, lane_type, flags):
        local = torch.where(lane_valid[..., None, None], lane_local.float(), 0.0)
        width = torch.where(lane_valid[..., None], lane_width.float(), 0.0)
        segment = torch.diff(local, dim=-2, prepend=local[..., :1, :])
        point = torch.cat([local / _LENGTH_SCALE, segment, width[..., None] / _LENGTH_SCALE], -1)
        h = self.point_embed(point)  # [B, M, P, D/2]
        pooled = h.amax(dim=-2, keepdim=True).expand_as(h)
        x = self.point_mix(torch.cat([h, pooled], dim=-1)).amax(dim=-2)
        x = x + self.kind_embed(kind.long().clamp(0, NUM_KINDS - 1))
        x = x + self.lane_type_embed(lane_type.long().clamp(0, NUM_LANE_TYPES - 1))
        for i, embed in enumerate(self.flag_embed):
            x = x + embed(flags[..., i].long().clamp(0, embed.num_embeddings - 1))
        return x

    # -- forward ----------------------------------------------------------------------

    def forward(
        self,
        agent_hist: Tensor,
        agent_hist_mask: Tensor,
        *,
        agent_type: Tensor,
        lane_local: Tensor,
        lane_width: Tensor,
        lane_anchor: Tensor,
        lane_valid: Tensor,
        lane_kind: Tensor,
        lane_type: Tensor,
        lane_flags: Tensor,
        pred_agent_index: Tensor,
        pred_agent_valid: Tensor,
    ) -> dict:
        """Shapes as in design.md §8.3. Returns focal-agent ``loc``, ``scale``,
        ``pi_logits``, ``scale_axes`` and an ``agents`` dict for all predicted agents,
        all float32, in agent 0's frame at its last observed state."""
        mask = agent_hist_mask.bool()
        lane_valid = lane_valid.bool()
        B, A = mask.shape[:2]
        agent_x, a_pos, a_cos, a_sin, present = self._encode_agents(agent_hist, mask, agent_type)
        lane_x = self._encode_map(
            lane_local, lane_width, lane_valid, lane_kind, lane_type, lane_flags
        )
        anchor = lane_anchor.float()
        l_norm = torch.linalg.vector_norm(anchor[..., 2:], dim=-1).clamp(min=1e-6)
        l_cos = torch.where(lane_valid, anchor[..., 2] / l_norm, torch.ones_like(l_norm))
        l_sin = torch.where(lane_valid, anchor[..., 3] / l_norm, torch.zeros_like(l_norm))
        l_pos = torch.where(lane_valid[..., None], anchor[..., :2], 0.0)

        x = torch.cat([agent_x, lane_x.to(agent_x.dtype)], dim=1)  # [B, N, D]
        pos = torch.cat([a_pos, l_pos], dim=1)
        cos, sin = torch.cat([a_cos, l_cos], dim=1), torch.cat([a_sin, l_sin], dim=1)
        valid = torch.cat([present, lane_valid], dim=1)
        self.last_knn_candidates = tuple(pos.shape)

        N = pos.shape[1]
        if self.agent_neighbors == "knn":
            index, nb_mask = knn_indices(pos, valid, self.knn)  # [B, N, k]
            rel = self._relation(self.relation, pos, cos, sin, index).to(x.dtype)
            for layer in self.fusion:
                x = layer(x, _gather(x, index), rel, nb_mask)
        else:
            # Agents: every agent slot (HiVT-Lite's interaction) plus the nearest map tokens.
            map_index, map_mask = nearest(pos[:, :A], pos[:, A:], valid[:, A:], self.agent_map_knn)
            agent_index = torch.cat(
                [torch.arange(A, device=pos.device).expand(B, A, A), A + map_index], dim=-1
            )
            agent_mask = torch.cat([present[:, None, :].expand(B, A, A), map_mask], dim=-1)
            # Map tokens: their nearest tokens of either kind, as in "knn".
            lane_queries = torch.arange(A, N, device=pos.device).expand(B, N - A)
            lane_index, lane_mask = knn_indices(pos, valid, self.knn, queries=lane_queries)
            agent_rel = self._relation(self.relation, pos, cos, sin, agent_index, slice(0, A)).to(
                x.dtype
            )
            lane_rel = self._relation(self.relation, pos, cos, sin, lane_index, slice(A, N)).to(
                x.dtype
            )
            for layer in self.fusion:
                # Both halves read the same pre-layer tokens, like the single "knn" call.
                agents_out = layer(x[:, :A], _gather(x, agent_index), agent_rel, agent_mask)
                lanes_out = layer(x[:, A:], _gather(x, lane_index), lane_rel, lane_mask)
                x = torch.cat([agents_out, lanes_out], dim=1)

        # Decoder for the predicted agents.
        slots = pred_agent_index.long().clamp(0, A - 1)  # [B, P]
        p_valid = pred_agent_valid.bool() & _gather(present, slots)
        d_index, d_mask = knn_indices(pos, valid, self.decoder_knn, queries=slots)
        p_pos, p_cos, p_sin = _gather(pos, slots), _gather(cos, slots), _gather(sin, slots)
        d_rel = self.decoder_relation(
            relative_pose(
                p_pos[:, :, None],
                p_cos[:, :, None],
                p_sin[:, :, None],
                _gather(pos, d_index),
                _gather(cos, d_index),
                _gather(sin, d_index),
            )
        ).to(x.dtype)
        context = _gather(x, d_index)  # [B, P, k, D]
        K, T = self.num_modes, self.fut_steps
        agent_query = _gather(x, slots)  # [B, P, D]
        modes = self.mode_embed.to(x.dtype)
        if self.mode_query == "add":
            query = agent_query[:, :, None] + modes  # [B, P, K, D]
        else:
            P0 = agent_query.shape[1]
            normed = self.query_norm(agent_query)[:, :, None].expand(B, P0, K, -1)
            query = self.query_init(torch.cat([normed, modes.expand(B, P0, K, -1)], dim=-1))
        for cross, self_attn in zip(self.proposal_cross, self.proposal_self, strict=True):
            query = self_attn(cross(query, context, d_rel, d_mask))
        P = slots.shape[1]
        proposal = self.proposal_loc(query).float().view(B, P, K, T, 2).cumsum(dim=3)
        proposal_scale = F.softplus(self.proposal_scale(query).float()).view(B, P, K, T, 2)
        proposal_scale = proposal_scale + self.min_scale

        # Refinement, with the gradient stopped at the proposal.
        stopped = proposal.detach()
        gru_in = (stopped / _LENGTH_SCALE).reshape(B * P * K, T, 2).to(x.dtype)
        _, gru_h = self.refine_gru(gru_in)
        refine = self.refine_in(torch.cat([query, gru_h[-1].view(B, P, K, -1).to(x.dtype)], -1))
        refine = self.refine_self(self.refine_cross(refine, context, d_rel, d_mask))
        offset = self.refine_loc(refine).float().view(B, P, K, T, 2)
        loc = stopped + offset
        scale = F.softplus(self.refine_scale(refine).float()).view(B, P, K, T, 2) + self.min_scale
        pi_logits = self.pi_head(refine).float().squeeze(-1)  # [B, P, K]
        axes = motion_axes(loc) if self.head == "oriented" else _unit_x_like(loc)

        # Agent frames -> agent 0's frame.
        cos0, sin0, pos0 = cos[:, 0], sin[:, 0], pos[:, 0]
        rel_cos = (p_cos * cos0[:, None] + p_sin * sin0[:, None]).float()  # heading of a from 0
        rel_sin = (p_sin * cos0[:, None] - p_cos * sin0[:, None]).float()
        origin = _rotate_inverse(
            p_pos.float() - pos0[:, None].float(), cos0[:, None].float(), sin0[:, None].float()
        )
        rc, rs = rel_cos[:, :, None, None], rel_sin[:, :, None, None]

        def to_frame0(v: Tensor) -> Tensor:
            return _rotate(v, rc, rs) + origin[:, :, None, None]

        agents = {
            "loc": to_frame0(loc),
            "scale": scale,
            "scale_axes": _rotate(axes, rc, rs),
            "pi_logits": pi_logits,
            "proposal_loc": to_frame0(proposal),
            "proposal_scale": proposal_scale,
            "proposal_axes": _rotate(_unit_x_like(proposal), rc, rs),
            "valid": p_valid,
        }
        return {
            "loc": agents["loc"][:, 0],
            "scale": scale[:, 0],
            "pi_logits": pi_logits[:, 0],
            "scale_axes": agents["scale_axes"][:, 0],
            "agents": agents,
        }


def _unit_x_like(loc: Tensor) -> Tensor:
    axes = torch.zeros_like(loc)
    axes[..., 0] = 1.0
    return axes


@torch.no_grad()
def motion_axes(loc: Tensor, min_step_m: float = 0.1) -> Tensor:
    """Unit direction of motion per step of ``loc`` [..., T, 2] (agent frame, t = 0 at 0).

    Central differences of ``[0, loc_0, ..., loc_{T-1}]`` (one-sided at the end).
    Where the 2-step displacement is below ``min_step_m`` the last valid axis is
    carried forward; before any valid axis it is +x, the agent's heading.
    """
    T = loc.shape[-2]
    padded = torch.cat([torch.zeros_like(loc[..., :1, :]), loc], dim=-2)  # [..., T+1, 2]
    ahead = torch.cat([padded[..., 2:, :], padded[..., -1:, :]], dim=-2)  # P[j+1], clamped
    diff = ahead - padded[..., :-1, :]  # step i: P[i+2] - P[i]  (P index j = i + 1)
    length = torch.linalg.vector_norm(diff, dim=-1)
    ok = length >= min_step_m
    steps = torch.arange(T, device=loc.device)
    last_ok = torch.where(ok, steps, -1).cummax(dim=-1).values  # [..., T]
    unit = diff / length.clamp(min=1e-12)[..., None]
    gathered = unit.gather(-2, last_ok.clamp(min=0)[..., None].expand(*last_ok.shape, 2))
    return torch.where((last_ok >= 0)[..., None], gathered, _unit_x_like(loc))


def batch_inputs(batch: dict, keys=HiVTLiteMap.input_keys) -> tuple[tuple, dict]:
    """Positional and keyword arguments of ``HiVTLiteMap.forward`` from a batch dict."""
    return (batch["agent_hist"], batch["agent_hist_mask"]), {k: batch[k] for k in keys[2:]}


class HiVTLiteMapLoss(nn.Module):
    """Winner-takes-all Laplace NLL (proposal and refined) plus brier-aware classification.

    Per predicted agent with at least one valid future step (design.md §5.5):

    - ``k_p``: proposal mode with the smallest endpoint error at the last valid step;
      Laplace NLL of proposal ``k_p`` along its axes and of refined ``k_p`` along the
      detached ``scale_axes``;
    - ``k_F``: refined mode with the smallest final displacement error (the mode
      brier-minFDE6 scores); ``CE(pi, k_F) + (1 - p_{k_F})^2``.

    Agents are weighted 1.0 (focal, slot 0) and ``other_weight`` (others).
    """

    def __init__(self, other_weight: float = 0.5, brier_weight: float = 1.0) -> None:
        super().__init__()
        self.other_weight, self.brier_weight = other_weight, brier_weight

    @staticmethod
    def laplace_nll(loc, scale, axes, target, mask) -> Tensor:
        """Mean over valid steps of the 2-axis Laplace NLL; [B, P]."""
        error = target - loc
        e1 = axes
        e2 = torch.stack([-axes[..., 1], axes[..., 0]], dim=-1)
        along = (error * e1).sum(-1).abs()
        across = (error * e2).sum(-1).abs()
        nll = torch.log(2 * scale[..., 0]) + along / scale[..., 0]
        nll = nll + torch.log(2 * scale[..., 1]) + across / scale[..., 1]
        count = mask.sum(-1).clamp(min=1)
        return (nll * mask).sum(-1) / count

    def forward(self, pred: dict, agent_fut: Tensor, agent_fut_mask: Tensor) -> dict:
        agents = pred["agents"]
        mask = agent_fut_mask.bool() & agents["valid"][..., None]  # [B, P, T]
        target = torch.where(mask[..., None], agent_fut.float(), 0.0)
        has = mask.any(-1)
        B, P, K, T, _ = agents["loc"].shape
        steps = torch.arange(T, device=mask.device)
        last = torch.where(mask, steps, -1).amax(-1).clamp(min=0)  # [B, P]

        def endpoint_error(loc):
            index = last[:, :, None, None, None].expand(B, P, K, 1, 2)
            end = loc.gather(3, index).squeeze(3)
            truth = target.gather(2, last[:, :, None, None].expand(B, P, 1, 2))
            return torch.linalg.vector_norm(end - truth, dim=-1)  # [B, P, K]

        def pick(tensor, mode):
            index = mode[:, :, None, None, None].expand(B, P, 1, *tensor.shape[3:])
            return tensor.gather(2, index).squeeze(2)

        with torch.no_grad():
            k_p = endpoint_error(agents["proposal_loc"]).argmin(-1)
            k_f = endpoint_error(agents["loc"]).argmin(-1)
        prop = self.laplace_nll(
            pick(agents["proposal_loc"], k_p),
            pick(agents["proposal_scale"], k_p),
            pick(agents["proposal_axes"], k_p),
            target,
            mask,
        )
        ref = self.laplace_nll(
            pick(agents["loc"], k_p),
            pick(agents["scale"], k_p),
            pick(agents["scale_axes"], k_p).detach(),
            target,
            mask,
        )
        logits = agents["pi_logits"].float()
        ce = F.cross_entropy(logits.reshape(-1, K), k_f.reshape(-1), reduction="none").view(B, P)
        prob = logits.softmax(-1).gather(-1, k_f[..., None]).squeeze(-1)
        cls = ce + self.brier_weight * (1.0 - prob) ** 2

        weight = torch.full((B, P), self.other_weight, device=mask.device)
        weight[:, 0] = 1.0
        weight = weight * has
        total = weight.sum().clamp(min=1e-6)
        reg_loss = ((prop + ref) * weight).sum() / total
        cls_loss = (cls * weight).sum() / total
        return {
            "loss": reg_loss + cls_loss,
            "reg_loss": reg_loss,
            "cls_loss": cls_loss,
            "proposal_nll": (prop * weight).sum() / total,
            "refined_nll": (ref * weight).sum() / total,
            "best_mode": k_f[:, 0],
        }
