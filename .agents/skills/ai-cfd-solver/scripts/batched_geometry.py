"""Pack independent adaptive grids for parallel accelerator execution with shared weights."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F


def layout(grid):
    """Cache only input data and addresses; model weights can change every batch."""
    shape = tuple(grid.shape.tolist())
    ijk = np.indices(shape).reshape(3, -1).T
    ratio = grid.ratio
    side = min(4, ratio)
    if ratio != side:
        raise ValueError("Use the individual encoder for refinement ratios above four")
    sub = np.indices((ratio,) * 3).reshape(3, -1).T
    indices = ijk[grid.parents.numpy(), None] * ratio + sub
    shifted = (indices + side // 2).reshape(-1, 3)
    wins, slots = np.divmod(shifted, side)
    if len(wins):
        keys = np.ravel_multi_index(wins.T, wins.max(0) + 1)
        unique, inverse = np.unique(keys, return_inverse=True)
        address = inverse * side**3 + np.ravel_multi_index(slots.T, (side,) * 3)
        gather = np.full(len(unique) * side**3, -1, dtype=np.int64)
        gather[address] = np.arange(len(address))
    else:
        address = gather = np.empty(0, dtype=np.int64)

    def inputs(values, indices, pitch):
        xyz = grid.origin + (torch.from_numpy(indices) + 0.5) * pitch
        log_pitch = torch.full_like(xyz[..., :1], pitch).log()
        return torch.cat((values, xyz, log_pitch), dim=-1)

    return (
        inputs(grid.coarse, ijk, grid.pitch),
        inputs(grid.fine, indices, grid.pitch / ratio),
        torch.from_numpy(gather),
        torch.from_numpy(address),
    )


@dataclass
class BatchedGeometryCode:
    coarse: torch.Tensor
    invalid: torch.Tensor
    fine: torch.Tensor
    child_rows: torch.Tensor
    origin: torch.Tensor
    shape: torch.Tensor
    pitch: torch.Tensor
    ratio: int

    def read(self, xyz, with_global):
        pos = (xyz - self.origin[:, None]) / self.pitch[:, None, None]
        shape = self.shape[:, None]
        inside = ((pos >= -1e-6) & (pos <= shape + 1e-6)).all(-1)
        ijk = pos.floor().long().clamp_min(0).minimum(shape - 1)
        idx = (ijk[..., 0] * shape[..., 1] + ijk[..., 1]) * shape[..., 2] + ijk[..., 2]
        batch = torch.arange(len(xyz), device=xyz.device)[:, None]
        coarse = self.coarse[batch, idx]
        if len(self.fine):
            child_rows = self.child_rows[batch, idx]
            sub = ((pos - ijk) * self.ratio).floor().long().clamp(0, self.ratio - 1)
            s = (sub[..., 0] * self.ratio + sub[..., 1]) * self.ratio + sub[..., 2]
            fine = self.fine[child_rows.clamp_min(0), s]
            coarse = coarse + fine * (child_rows >= 0)[..., None]
        values = coarse * inside[..., None]
        if with_global:
            mask = ~self.invalid
            values = (
                values
                + ((self.coarse * mask[..., None]).sum(1) / mask.sum(1, keepdim=True))[
                    :, None
                ]
            )
        return values

    def attend(self, reader, state):
        keys = reader.key(self.coarse)
        batch = torch.arange(len(keys), device=keys.device)[:, None]
        for _ in range(2):
            q = reader.norm(state)
            scores = (keys * reader.query(q.mean(1))[:, None]).sum(-1) / keys.shape[
                -1
            ] ** 0.5
            scores = scores.masked_fill(self.invalid, -torch.inf)
            weights, ids = scores.topk(min(4, keys.shape[1]))
            selected = self.coarse[batch, ids]
            priors = weights.log_softmax(-1)
            if len(self.fine):
                child_rows = self.child_rows[batch, ids]
                has_fine = child_rows >= 0
                priors = priors - torch.log1p(has_fine.to(priors) * self.fine.shape[1])
                children = self.fine[child_rows.clamp_min(0)]
                selected = torch.cat((selected, children.flatten(1, 2)), dim=1)
                fine_priors = priors.masked_fill(~has_fine, -torch.inf)
                priors = torch.cat(
                    (priors, fine_priors.repeat_interleave(self.ratio**3, dim=1)),
                    dim=1,
                )
            update = reader.cross_attention(
                q, selected, selected, key_padding_mask=priors, need_weights=False
            )[0]
            state = state + update
        return state


def bucket(count, step):
    return ((count + step - 1) // step) * step


def encode_batch(encoder, grids, layouts, row_ids):
    """@entry Run the same three Transformer blocks on packed independent geometries."""
    device = encoder.coarse_embed.weight.device
    ratio = grids[0].ratio
    if any(g.ratio != ratio for g in grids):
        raise ValueError("Packed grids need a shared refinement ratio")
    coarse_inputs, fine_inputs, gathers, addresses = zip(*layouts, strict=True)
    nc = [len(x) for x in coarse_inputs]
    # MPS caches graphs per tensor shape. Bucket on the CPU before transfer so
    # thousands of native meshes share a bounded number of accelerator shapes.
    max_coarse = bucket(max(nc), 128)
    raw = torch.stack([F.pad(x, (0, 0, 0, max_coarse - len(x))) for x in coarse_inputs])
    coarse = encoder.coarse_embed(raw.to(device))
    padding = (torch.arange(max_coarse)[None] >= torch.tensor(nc)[:, None]).to(device)
    src = torch.cat(fine_inputs)
    real = len(src)
    capacity = bucket(real, 128)
    fine = encoder.fine_embed(F.pad(src, (0, 0, 0, 0, 0, capacity - real)).to(device))
    child_rows = torch.full((len(grids), max_coarse), -1, dtype=torch.long)
    if len(fine):
        fine = encoder.local(fine)
        gather, reverse, parents = [], [], []
        nchild = nslot = 0
        for i, (g, idx, address) in enumerate(
            zip(grids, gathers, addresses, strict=True)
        ):
            child_rows[i, g.parents] = torch.arange(len(g.parents)) + nchild
            gather.append(torch.where(idx >= 0, idx + nchild * ratio**3, -1))
            reverse.append(address + nslot)
            parents.append(g.parents + i * max_coarse)
            nchild += len(g.parents)
            nslot += len(idx)
        gather = torch.cat(gather).reshape(-1, ratio**3)
        # Dummy windows read a valid source slot; their output is discarded.
        gather = F.pad(gather, (0, 0, 0, bucket(len(gather), 128) - len(gather))).to(
            device
        )
        windows = fine.flatten(0, 1)[gather.clamp_min(0)]
        attended = encoder.shifted(windows, src_key_padding_mask=gather < 0)
        reverse = F.pad(torch.cat(reverse), (0, (capacity - real) * ratio**3))
        fine = attended.flatten(0, 1)[reverse.to(device)].reshape_as(fine)
        hint = encoder.hint(
            torch.cat((fine.mean(1), fine.std(1, unbiased=False)), dim=-1)
        )
        hint = hint * (torch.arange(capacity) < real).to(device)[:, None]
        destinations = F.pad(torch.cat(parents), (0, capacity - real)).to(device)
        coarse = (
            coarse.flatten(0, 1).index_add(0, destinations, hint).reshape_as(coarse)
        )
    coarse = encoder.global_block(coarse, src_key_padding_mask=padding)
    rows = row_ids.to(device)
    return BatchedGeometryCode(
        coarse[rows],
        padding[rows],
        fine,
        child_rows.to(device)[rows],
        torch.stack([g.origin for g in grids]).to(device)[rows],
        torch.stack([g.shape for g in grids]).to(device)[rows],
        torch.tensor([g.pitch for g in grids], device=device)[rows],
        ratio,
    )
