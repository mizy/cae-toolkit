"""Geometry-only coarse and sparse fine tokens, independent of the flow lattice."""

from dataclasses import dataclass

import torch
from batched_geometry import BatchedGeometryCode
from torch import nn

CHANNELS = (
    13  # unsigned distance, exact box hit, sign/known, closest offset, normal dyad
)
GRID_KEYS = (
    "origin",
    "shape",
    "pitch",
    "ratio",
    "tolerance",
    "coarse",
    "parents",
    "fine",
)


def coordinates(shape, device):
    return torch.cartesian_prod(*(torch.arange(int(n), device=device) for n in shape))


def linear(ijk, shape):
    return (ijk[..., 0] * shape[1] + ijk[..., 1]) * shape[2] + ijk[..., 2]


@dataclass(frozen=True)
class GeometryGrid:
    origin: torch.Tensor
    shape: torch.Tensor
    pitch: float
    ratio: int
    tolerance: float
    coarse: torch.Tensor
    parents: torch.Tensor
    fine: torch.Tensor

    @classmethod
    def from_archive(cls, raw):
        """Read the numeric preprocessing cache; archives without any grid are legacy."""
        if not any("voxel_" + k in raw for k in GRID_KEYS):
            return None
        if not all("voxel_" + k in raw for k in GRID_KEYS):
            raise ValueError("Incomplete adaptive geometry grid")
        a = {k: torch.as_tensor(raw["voxel_" + k]) for k in GRID_KEYS}
        for key in ("shape", "parents", "ratio"):
            if a[key].dtype not in (torch.int32, torch.int64):
                raise ValueError(f"Expected integer voxel_{key}")
        if any(a[k].ndim for k in ("ratio", "pitch", "tolerance")):
            raise ValueError("Invalid voxel grid settings")
        g = cls(
            a["origin"].float(),
            a["shape"].long(),
            float(a["pitch"]),
            int(a["ratio"]),
            float(a["tolerance"]),
            a["coarse"].float(),
            a["parents"].long(),
            a["fine"].float(),
        )
        n = int(g.shape.prod())
        if (
            g.shape.shape != (3,)
            or (g.shape < 1).any()
            or g.origin.shape != (3,)
            or not all(torch.isfinite(v).all() for v in a.values())
            or g.pitch <= 0
            or g.tolerance <= 0
            or g.ratio < 2
            or g.ratio % 2
            or g.coarse.shape != (n, CHANNELS)
            or g.parents.ndim != 1
            or (g.parents < 0).any()
            or (g.parents >= n).any()
            or (g.parents.diff() <= 0).any()
            or g.fine.shape != (len(g.parents), g.ratio**3, CHANNELS)
        ):
            raise ValueError("Invalid adaptive geometry grid")
        return g


@dataclass(frozen=True)
class GeometryCode:
    origin: torch.Tensor
    shape: torch.Tensor
    pitch: float
    ratio: int
    coarse: torch.Tensor
    fine: torch.Tensor
    child_row: torch.Tensor

    def at(self, xyz):
        """@entry Read the coarse cell and, where present, its local fine feature."""
        if xyz.shape[-1:] != (3,) or not torch.isfinite(xyz).all():
            raise ValueError("Expected finite XYZ geometry coordinates")
        pos = (xyz - self.origin) / self.pitch
        valid = ((pos >= -1e-6) & (pos <= self.shape + 1e-6)).all(-1)
        ijk = pos.floor().long().clamp_min(0).minimum(self.shape - 1)
        index = linear(ijk, self.shape)
        result = self.coarse[index]
        if self.fine.shape[0]:
            sub = ((pos - ijk) * self.ratio).floor().long().clamp(0, self.ratio - 1)
            row = self.child_row[index]
            local = self.fine[row.clamp_min(0), linear(sub, (self.ratio,) * 3)]
            result = result + local * (row >= 0)[..., None]
        return result * valid[..., None]


class GeometryEncoder(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.coarse_embed = nn.Linear(CHANNELS + 4, width)
        self.fine_embed = nn.Linear(CHANNELS + 4, width)

        def block():
            return nn.TransformerEncoderLayer(
                width, heads, width * 2, dropout=0, batch_first=True, norm_first=True
            )

        self.local = block()
        self.shifted = block()
        self.hint = nn.Linear(width * 2, width, bias=False)
        self.global_block = block()

    @staticmethod
    def _window_attention(layer, fine, indices, side, shift):
        # Pack occupied spatial windows without wrapping across the body.
        shifted = indices.reshape(-1, 3) + shift
        positions, group = torch.unique(shifted // side, dim=0, return_inverse=True)
        slot = linear(shifted % side, (side,) * 3)
        windows = fine.new_zeros(len(positions), side**3, fine.shape[-1])
        padding = torch.ones(windows.shape[:2], device=fine.device, dtype=torch.bool)
        windows[group, slot] = fine.flatten(0, 1)
        padding[group, slot] = False
        attended = layer(windows, src_key_padding_mask=padding)
        return attended[group, slot].reshape_as(fine)

    def forward(self, grid):
        """@entry Encode one mesh. No operating conditions, probes, loads or flow state."""
        device = self.coarse_embed.weight.device
        shape, origin, parents = (
            v.to(device) for v in (grid.shape, grid.origin, grid.parents)
        )
        ijk = coordinates(shape, device)

        def embed(layer, data, indices, pitch):
            xyz = origin + (indices + 0.5) * pitch
            log_pitch = torch.full_like(xyz[..., :1], pitch).log()
            return layer(torch.cat((data.to(device), xyz, log_pitch), dim=-1))

        coarse = embed(self.coarse_embed, grid.coarse, ijk, grid.pitch)
        ratio = grid.ratio
        width = coarse.shape[-1]
        child_row = torch.full((len(ijk),), -1, dtype=torch.long, device=device)
        fine = coarse.new_empty(0, ratio**3, width)
        if len(parents):
            child_row[parents] = torch.arange(len(parents), device=device)
            sub = coordinates((ratio,) * 3, device)
            fine_ijk = ijk[parents, None] * ratio + sub
            fine = embed(self.fine_embed, grid.fine, fine_ijk, grid.pitch / ratio)
            side = min(4, ratio)
            if side == ratio:
                fine = self.local(fine)  # A whole parent is one unpadded window.
            else:
                fine = self._window_attention(self.local, fine, fine_ijk, side, 0)
            fine = self._window_attention(self.shifted, fine, fine_ijk, side, side // 2)
            hint = self.hint(
                torch.cat((fine.mean(1), fine.std(1, unbiased=False)), dim=-1)
            )
            coarse = coarse.index_add(0, parents, hint)
        coarse = self.global_block(coarse.unsqueeze(0)).squeeze(0)
        return GeometryCode(origin, shape, grid.pitch, ratio, coarse, fine, child_row)


class GeometryReader(nn.Module):
    """The field chooses where to look. The stored geometry is read-only."""

    def __init__(self, width, heads):
        super().__init__()
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.cross_attention = nn.MultiheadAttention(width, heads, batch_first=True)

    def forward(self, state, code):
        if isinstance(code, BatchedGeometryCode):
            return code.attend(self, state)
        if isinstance(code, tuple):
            return torch.stack([self(s, g) for s, g in zip(state, code, strict=True)])
        keys = self.key(code.coarse)
        for _ in range(2):
            q = self.norm(state)
            scores = keys @ self.query(q.mean(0)) / keys.shape[-1] ** 0.5
            weights, ids = scores.topk(min(4, len(scores)))
            # Each selected region gets its own probability mass regardless of
            # child count. A flat region remains readable through its coarse token.
            fine_rows = code.child_row[ids]
            has_fine = fine_rows >= 0
            selected = code.coarse[ids]
            priors = weights.log_softmax(0)
            priors = priors - torch.log1p(has_fine.to(priors) * code.fine.shape[1])
            if has_fine.any():
                children = code.fine[fine_rows[has_fine]]
                selected = torch.cat((selected, children.flatten(0, 1)))
                priors = torch.cat(
                    (priors, priors[has_fine].repeat_interleave(children.shape[1]))
                )
            update = self.cross_attention(
                q,
                selected,
                selected,
                attn_mask=priors.expand(len(q), -1),
                need_weights=False,
            )[0]
            state = state + update
        return state
