"""Local features of the original nondimensional boundary quadrature."""

import torch
from scipy.spatial import cKDTree
from torch.nn import functional as F


def local_features(delta, normals, tags):
    return torch.cat(
        (
            delta,
            delta.norm(dim=-1, keepdim=True),
            normals,
            F.one_hot(tags, 6).to(delta),
        ),
        dim=-1,
    )


class BoundaryGeometry:
    def __init__(self, case):
        self.xyz = case["boundary_xyz"]
        self.normals = case["normals"]
        self.tags = case["tags"]
        self.areas = case["areas"]
        self.load_mask = case["load_mask"]
        self.names = case.get("patch_names", ())
        self.patch_ids = case.get("patch_ids")
        self._trees = {}

    def patch_mask(self, patch):
        if patch is None:
            return self.load_mask
        if patch in self.names:
            return self.patch_ids == self.names.index(patch)
        if patch == "body":
            return self.load_mask
        raise ValueError(f"Unknown boundary patch {patch!r}")

    def at(self, xyz, patch=None):
        if patch not in self._trees:
            members = (
                self.patch_mask(patch).nonzero().flatten()
                if patch is not None
                else torch.arange(len(self.xyz), device=self.xyz.device)
            )
            self._trees[patch] = (
                members,
                cKDTree(self.xyz[members].detach().cpu().numpy()),
            )
        members, tree = self._trees[patch]
        _, nearest = tree.query(xyz.detach().cpu().numpy(), k=1)
        ids = members[torch.as_tensor(nearest, device=xyz.device)]
        return local_features(xyz - self.xyz[ids], self.normals[ids], self.tags[ids])
