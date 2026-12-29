"""HiVT-Lite: a small rotation-invariant vector transformer for focal-agent forecasting.

Each agent's history is re-expressed in that agent's own frame (its last observed
position and heading), and agents interact only through relative poses. Outputs
are in the frame of agent 0 (the focal agent), so they do not change when the
whole input scene is rotated or translated.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# Meters (and m/s) per network unit, to keep inputs and outputs near unit scale.
_LENGTH_SCALE = 10.0


def _mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, out_dim),
    )


def _rotate_inverse(vec: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate 2D vectors by -theta, given cos(theta) and sin(theta)."""
    x, y = vec[..., 0], vec[..., 1]
    return torch.stack([cos * x + sin * y, cos * y - sin * x], dim=-1)


class RelativeAttentionLayer(nn.Module):
    """Agent-to-agent attention whose keys and values include the relative pose."""

    def __init__(self, dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.rel_k = nn.Linear(dim, dim)
        self.rel_v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, rel: Tensor, attend: Tensor) -> Tensor:
        """x: [B, A, D], rel: [B, A, A, D], attend: bool [B, A, A] (query, key)."""
        B, A, D = x.shape
        H, d = self.num_heads, self.head_dim
        h = self.norm(x)
        q = self.q(h).view(B, A, H, d)
        k = self.k(h).view(B, 1, A, H, d) + self.rel_k(rel).view(B, A, A, H, d)
        v = self.v(h).view(B, 1, A, H, d) + self.rel_v(rel).view(B, A, A, H, d)

        scores = (q.unsqueeze(2) * k).sum(-1).float() / math.sqrt(d)  # [B, A, A, H]
        scores = scores.masked_fill(~attend.unsqueeze(-1), torch.finfo(scores.dtype).min)
        weights = self.dropout(scores.softmax(dim=2))
        message = (weights.unsqueeze(-1) * v).sum(dim=2).reshape(B, A, D)

        x = x + self.dropout(self.out(message.to(x.dtype)))
        return x + self.dropout(self.ffn(x))


class HiVTLite(nn.Module):
    """Predict K Laplace-mixture trajectory modes for agent 0."""

    def __init__(
        self,
        dim: int = 128,
        num_heads: int = 8,
        temporal_layers: int = 2,
        interaction_layers: int = 3,
        num_modes: int = 6,
        hist_steps: int = 50,
        fut_steps: int = 60,
        dropout: float = 0.1,
        min_scale: float = 1e-3,
    ) -> None:
        super().__init__()
        self.num_modes = num_modes
        self.hist_steps = hist_steps
        self.fut_steps = fut_steps
        self.min_scale = min_scale

        self.step_embed = _mlp(8, dim, dim)
        self.summary_token = nn.Parameter(torch.zeros(dim))
        self.time_embed = nn.Parameter(torch.zeros(hist_steps + 1, dim))
        nn.init.trunc_normal_(self.summary_token, std=0.02)
        nn.init.trunc_normal_(self.time_embed, std=0.02)

        layer = nn.TransformerEncoderLayer(
            dim,
            num_heads,
            dim_feedforward=4 * dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(layer, temporal_layers, enable_nested_tensor=False)

        self.rel_embed = _mlp(5, dim, dim)
        self.interaction = nn.ModuleList(
            RelativeAttentionLayer(dim, num_heads, dropout) for _ in range(interaction_layers)
        )

        self.mode_embed = nn.Parameter(torch.empty(num_modes, dim))
        nn.init.trunc_normal_(self.mode_embed, std=1.0)
        self.decoder = nn.Sequential(_mlp(2 * dim, 2 * dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.loc_head = _mlp(dim, dim, fut_steps * 2)
        self.scale_head = _mlp(dim, dim, fut_steps * 2)
        self.pi_head = _mlp(dim, dim, 1)

    def forward(self, agent_hist: Tensor, agent_hist_mask: Tensor) -> dict[str, Tensor]:
        """
        Args:
            agent_hist: [B, A, T, 6] of (x, y, vx, vy, cos(heading), sin(heading)).
            agent_hist_mask: bool [B, A, T], True where the state is observed.

        Returns:
            ``loc`` [B, K, F, 2], ``scale`` [B, K, F, 2] and ``pi_logits`` [B, K],
            all float32.
        """
        B, A, T, _ = agent_hist.shape
        if T != self.hist_steps:
            raise ValueError(f"expected {self.hist_steps} history steps, got {T}")
        mask = agent_hist_mask.bool()
        hist = torch.where(mask.unsqueeze(-1), agent_hist.float(), 0.0)

        # Each agent's reference pose is its last observed state.
        steps = torch.arange(T, device=hist.device)
        last = torch.where(mask, steps, -1).amax(dim=-1).clamp(min=0)  # [B, A]
        ref = hist.gather(2, last[..., None, None].expand(B, A, 1, 6)).squeeze(2)
        ref_pos, ref_cos, ref_sin = ref[..., :2], ref[..., 4], ref[..., 5]

        cos, sin = ref_cos.unsqueeze(-1), ref_sin.unsqueeze(-1)
        pos = _rotate_inverse(hist[..., :2] - ref_pos.unsqueeze(2), cos, sin)
        vel = _rotate_inverse(hist[..., 2:4], cos, sin)
        direction = _rotate_inverse(hist[..., 4:6], cos, sin)
        # Motion vector between consecutive steps, zero unless both ends are observed.
        motion = torch.zeros_like(pos)
        both = mask[..., 1:] & mask[..., :-1]
        motion[..., 1:, :] = torch.where(
            both.unsqueeze(-1), pos[..., 1:, :] - pos[..., :-1, :], 0.0
        )

        feats = torch.cat([pos / _LENGTH_SCALE, motion, vel / _LENGTH_SCALE, direction], dim=-1)
        feats = torch.where(mask.unsqueeze(-1), feats, 0.0)

        # Temporal attention per agent. The summary token is never masked, so
        # empty (padding) slots cannot produce NaNs.
        tokens = self.step_embed(feats).reshape(B * A, T, -1)
        summary = self.summary_token.to(tokens.dtype).expand(B * A, 1, -1)
        tokens = torch.cat([tokens, summary], dim=1) + self.time_embed
        padding = F.pad(~mask.reshape(B * A, T), (0, 1), value=False)
        x = self.temporal(tokens, src_key_padding_mask=padding)[:, -1].reshape(B, A, -1)

        # rel_*[:, i, j] describes agent j as seen from agent i.
        offset = ref_pos.unsqueeze(1) - ref_pos.unsqueeze(2)
        rel_pos = _rotate_inverse(offset, ref_cos.unsqueeze(2), ref_sin.unsqueeze(2))
        heading_vec = torch.stack([ref_cos, ref_sin], dim=-1).unsqueeze(1)
        rel_dir = _rotate_inverse(
            heading_vec.expand(B, A, A, 2), ref_cos.unsqueeze(2), ref_sin.unsqueeze(2)
        )
        distance = torch.linalg.vector_norm(offset, dim=-1, keepdim=True)
        rel = self.rel_embed(
            torch.cat([rel_pos / _LENGTH_SCALE, rel_dir, distance / _LENGTH_SCALE], dim=-1)
        )

        present = mask.any(dim=-1)  # [B, A]
        # Everyone attends to present agents. Self-attention stays on for padding slots.
        eye = torch.eye(A, dtype=torch.bool, device=hist.device)
        attend = present.unsqueeze(1) | eye
        for block in self.interaction:
            x = block(x, rel, attend)

        focal = x[:, :1].expand(B, self.num_modes, -1)
        modes = self.mode_embed.to(focal.dtype).expand(B, -1, -1)
        decoded = self.decoder(torch.cat([focal, modes], dim=-1))

        # float32 for the accumulation and softplus, which lose precision in fp16.
        deltas = self.loc_head(decoded).float().view(B, self.num_modes, self.fut_steps, 2)
        raw_scale = self.scale_head(decoded).float().view(B, self.num_modes, self.fut_steps, 2)
        return {
            "loc": deltas.cumsum(dim=2),
            "scale": F.softplus(raw_scale) + self.min_scale,
            "pi_logits": self.pi_head(decoded).float().squeeze(-1),
        }


class HiVTLiteLoss(nn.Module):
    """Winner-takes-all Laplace NLL plus mode classification.

    Args:
        winner: ``"ade"`` picks the mode with the lowest average displacement over
            valid steps, ``"fde"`` the lowest displacement at the last valid step.
        cls_weight: Weight of the cross-entropy term.
    """

    def __init__(self, winner: str = "ade", cls_weight: float = 1.0) -> None:
        super().__init__()
        if winner not in ("ade", "fde"):
            raise ValueError("winner must be 'ade' or 'fde'")
        self.winner = winner
        self.cls_weight = cls_weight

    def forward(
        self, pred: dict[str, Tensor], focal_fut: Tensor, focal_fut_mask: Tensor
    ) -> dict[str, Tensor]:
        """Return ``loss``, ``reg_loss``, ``cls_loss`` and the ``best_mode`` indices [B].

        Samples without any valid future step contribute nothing.
        """
        loc = pred["loc"].float()
        scale = pred["scale"].float()
        logits = pred["pi_logits"].float()
        mask = focal_fut_mask.bool()
        target = torch.where(mask.unsqueeze(-1), focal_fut.float(), 0.0)

        B, _, T, _ = loc.shape
        count = mask.sum(dim=-1)  # [B]
        has_future = count > 0
        with torch.no_grad():
            dist = torch.linalg.vector_norm(loc - target.unsqueeze(1), dim=-1)  # [B, K, T]
            if self.winner == "ade":
                error = (dist * mask.unsqueeze(1)).sum(dim=-1) / count.clamp(min=1).unsqueeze(1)
            else:
                steps = torch.arange(T, device=loc.device)
                last = torch.where(mask, steps, -1).amax(dim=-1).clamp(min=0)
                error = dist.gather(2, last[:, None, None].expand(B, dist.shape[1], 1)).squeeze(2)
            best = error.argmin(dim=1)

        batch = torch.arange(B, device=loc.device)
        best_loc, best_scale = loc[batch, best], scale[batch, best]  # [B, T, 2]
        nll = torch.log(2 * best_scale) + (target - best_loc).abs() / best_scale
        per_sample = (nll.sum(dim=-1) * mask).sum(dim=-1) / count.clamp(min=1)

        num_samples = has_future.sum().clamp(min=1)
        reg_loss = (per_sample * has_future).sum() / num_samples
        cls = F.cross_entropy(logits, best, reduction="none")
        cls_loss = (cls * has_future).sum() / num_samples
        return {
            "loss": reg_loss + self.cls_weight * cls_loss,
            "reg_loss": reg_loss,
            "cls_loss": cls_loss,
            "best_mode": best,
        }
