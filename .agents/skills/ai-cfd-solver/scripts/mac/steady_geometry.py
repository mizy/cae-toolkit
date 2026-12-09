"""Read coarse and fine geometry tokens into the existing steady flow lattice."""

import torch
from torch import nn

from adaptive_geometry import GeometryEncoder, coordinates
from latent_solver import read_geometry


class SteadyGeometryEncoder(nn.Module):
    def __init__(self, latent_width, geometry_width=64, heads=4):
        super().__init__()
        self.encoder = GeometryEncoder(geometry_width, heads)
        self.projection = nn.Linear(geometry_width, latent_width, bias=False)
        # Start at the pretrained steady field and learn the contribution of geometry.
        nn.init.zeros_(self.projection.weight)

    def forward(self, grid, solver, bounds):
        """@entry Encode geometry and return one feature offset per flow lattice site."""
        code = self.encoder(grid)
        lattice = bounds[0] + solver.grid * (bounds[1] - bounds[0])
        geometry = read_geometry(code, lattice, with_global=True)

        if grid.parents.numel():
            # Scatter fine geometry from its own coordinates. A thin feature can fall
            # between coarse flow sites and would then be missed by a direct lookup.
            device = lattice.device
            parents = coordinates(grid.shape, device)[grid.parents.to(device)]
            children = coordinates((grid.ratio,) * 3, device)
            xyz = code.origin + (parents[:, None] + (children + .5) / grid.ratio) * grid.pitch
            xyz = xyz.reshape(-1, 3)
            inside = ((xyz >= bounds[0]) & (xyz <= bounds[1])).all(dim=-1)
            wall_distance = grid.fine[..., 0].to(lattice).reshape(-1)
            weight = (1. - wall_distance / 1.5).clamp_min(0) * inside
            # Unused padding outside the flow domain has zero mass.
            xyz = xyz.clamp(min=bounds[0], max=bounds[1])
            pooled = solver.scatter(xyz, code.fine.flatten(0, 1), weight, bounds)
            geometry = geometry + pooled[:, :-1] * pooled[:, -1:].clamp(max=1.)

        return self.projection(geometry)
