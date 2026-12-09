"""Conditional latent dynamics for fixed-geometry, incompressible flows."""

import math
from dataclasses import dataclass, replace
from itertools import product

import torch
from adaptive_geometry import GeometryCode, GeometryEncoder, GeometryReader
from batched_geometry import BatchedGeometryCode
from boundary_geometry import BoundaryGeometry, local_features
from observed_flow import ObservedFlow, observation_scope
from torch import Tensor, nn
from torch.nn import functional as F


def mlp(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, outputs))


def bound_latent(state, rms_limit):
    """Keep recurrent state within the calibrated RMS range without changing its direction."""
    if rms_limit is None:
        return state
    denominator = state.square().mean().clamp_min(rms_limit**2).sqrt()
    return state * (rms_limit / denominator)


def time_weights(times):
    """Trapezoidal measure for a window of snapshots, including both endpoints."""
    if times.ndim != 1 or len(times) == 0 or not torch.isfinite(times).all():
        raise ValueError("Expected finite timestamps for a nonempty window")
    if not times.is_floating_point():
        times = times.to(torch.float32)
    if len(times) == 1:
        return torch.ones_like(times)
    dt = times.diff()
    if (dt <= 0).any():
        raise ValueError("Timestamps must increase strictly")
    weights = torch.zeros_like(times)
    weights[:-1] += dt / 2
    weights[1:] += dt / 2
    return weights / weights.sum()


class SpatialBlock(nn.Module):
    """Local attention over eight neighboring nodes, global attention over coarse cells."""

    def __init__(self, width, heads):
        super().__init__()
        self.local = nn.MultiheadAttention(width, heads, batch_first=True)
        self.global_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.local_norm = nn.LayerNorm(width)
        self.coarse_norm = nn.LayerNorm(width)
        self.mixer = nn.Sequential(nn.LayerNorm(width), mlp(width, 2 * width, width))

    def forward(self, state, side, local_attention_bias=None):
        half = side // 2
        width = state.shape[-1]
        groups = state.reshape(-1, half, 2, half, 2, half, 2, width)
        groups = groups.permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(-1, 8, width)
        local = self.local_norm(groups)
        if local_attention_bias is not None:
            local_attention_bias = local_attention_bias.to(local).reshape(-1, 8, 8)
            local_attention_bias = local_attention_bias.repeat_interleave(
                self.local.num_heads, dim=0
            )
        groups = groups + self.local(
            local, local, local, attn_mask=local_attention_bias, need_weights=False
        )[0]
        coarse = self.coarse_norm(groups.mean(dim=1)).reshape(-1, half**3, width)
        context = self.global_attention(coarse, coarse, coarse, need_weights=False)[0]
        groups = groups + context.reshape(-1, 1, width)
        groups = groups + self.mixer(groups)
        grid = groups.reshape(-1, half, half, half, 2, 2, 2, width)
        return grid.permute(0, 1, 4, 2, 5, 3, 6, 7).reshape_as(state)


class LatentSolver(nn.Module):
    def __init__(
        self,
        width=32,
        side=6,
        layers=2,
        heads=4,
        rank=4,
        invariant_readout=False,
        adaptive_geometry=False,
        latent_rms_limit=None,
        observed_flow=None,
        external_freestream=False,
    ):
        super().__init__()
        if (
            side < 4
            or side % 2
            or layers < 1
            or heads < 1
            or width <= 4
            or width % heads
            or not 1 <= rank <= width
        ):
            raise ValueError(
                "Require even side >= 4, width > 4 divisible by heads, and positive layers/rank <= width"
            )
        self.config = {
            "width": width,
            "side": side,
            "layers": layers,
            "heads": heads,
            "rank": rank,
            "invariant_readout": invariant_readout,
        }
        if adaptive_geometry:
            self.config["adaptive_geometry"] = True
        if external_freestream:
            self.config["external_freestream"] = True
        self.surface_width = 11 if external_freestream else 10
        self.detail_width = 15 if external_freestream else 13
        if latent_rms_limit is not None:
            if not math.isfinite(latent_rms_limit) or latent_rms_limit <= 0:
                raise ValueError("Latent RMS limit must be finite and positive")
            self.config["latent_rms_limit"] = latent_rms_limit
        self.side = side
        axis = torch.linspace(0, 1, side)
        self.register_buffer("grid", torch.cartesian_prod(axis, axis, axis))
        self.register_buffer("corners", torch.tensor(list(product((0, 1), repeat=3))))
        # Normal and boundary type describe the flow. Force-surface selection belongs to the readout.
        self.geometry = mlp(self.surface_width + 3 + 3 + 5, width, width)
        self.hyper = mlp(width, width, 2 * rank * width)
        self.initial = mlp(width + 5, width, width)
        self.controls = mlp(6, width, width)
        self.blocks = nn.ModuleList(SpatialBlock(width, heads) for _ in range(layers))
        self.rate = nn.Linear(width, width)
        self.query_net = mlp(2 * width + 3, width, width)
        self.pressure = nn.Linear(width, 1)
        self.velocity = nn.Linear(width, 3)
        self.shear = nn.Linear(width, 3)
        self.load_features = mlp(width + 6, width, width)
        self.load_score = nn.Linear(width, 1)
        self.load_head = mlp(width + 7, width, 2)
        self.local_geometry = nn.Linear(self.detail_width, width, bias=False)
        self.geometry_encoder = (
            GeometryEncoder(width, heads) if adaptive_geometry else None
        )
        self.geometry_reader = (
            GeometryReader(width, heads) if adaptive_geometry else None
        )
        self.observed_flow = None
        if observed_flow is not None:
            self.config["observed_flow"] = dict(observed_flow)
            self.observed_flow = ObservedFlow(side**3, width, observed_flow["rank"], observed_flow["centers"])
        self.supervised = None

    @classmethod
    def from_checkpoint(cls, path):
        """@entry Open a trajectory checkpoint for coordinate queries and rollout."""
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        if checkpoint["format"] not in (
            "ai-cfd-model-v1",
            "ai-cfd-model-v2",
            "ai-cfd-model-v3",
        ):
            raise ValueError("Expected a trajectory model checkpoint")
        model = cls(**checkpoint["config"])
        model.restore_weights(checkpoint["state"])
        model.supervised = dict(checkpoint["supervised"])
        if checkpoint["format"] == "ai-cfd-model-v1":
            for name in ("volume", "wall", "coefficients"):
                model.supervised["mean_" + name] = model.supervised[name]
        return model.eval()

    def restore_weights(self, weights, *, resize_grid=False, initialize_geometry=False):
        """Load the shared network strictly, migrating legacy learned window readouts."""
        state = dict(weights)
        if "time_score.0.weight" in state and "local_geometry.weight" not in state:
            state = {
                k: v
                for k, v in state.items()
                if not k.startswith(("time_score.", "time_value."))
            }
            state["local_geometry.weight"] = torch.zeros_like(
                self.local_geometry.weight
            )
        if resize_grid:
            state["grid"] = self.grid
        if initialize_geometry and self.geometry_encoder is not None:
            state.update(
                {
                    k: v
                    for k, v in self.state_dict().items()
                    if k.startswith(("geometry_encoder.", "geometry_reader."))
                }
            )
        self.load_state_dict(state)

    def stencil(self, xyz, bounds):
        if (
            xyz.ndim not in (2, 3)
            or xyz.shape[-1] != 3
            or not torch.isfinite(xyz).all()
        ):
            raise ValueError(
                "Expected finite N x 3 query coordinates or a batch of them"
            )
        if bounds.shape != (*xyz.shape[:-2], 2, 3):
            raise ValueError("Expected a bounding box for each geometry")
        low, high = bounds.unbind(-2)
        if not torch.isfinite(bounds).all() or (high <= low).any():
            raise ValueError("Domain bounds must have finite positive spans")
        unit = (xyz - low.unsqueeze(-2)) / (high - low).unsqueeze(-2)
        if (unit < -1e-6).any() or (unit > 1 + 1e-6).any():
            raise ValueError("Query lies outside declared bounds")
        position = unit.clamp(0, 1) * (self.side - 1)
        base = position.floor().long().clamp(max=self.side - 2)
        frac = (position - base).unsqueeze(-2)
        indices = base.unsqueeze(-2) + self.corners
        offsets = (indices[..., 0] * self.side + indices[..., 1]) * self.side + indices[
            ..., 2
        ]
        weights = torch.where(self.corners.bool(), frac, 1 - frac).prod(dim=-1)
        return offsets, weights

    def scatter(self, xyz, values, weights, bounds):
        indices, fractions = self.stencil(xyz, bounds)
        return self.scatter_stencil(indices, fractions, values, weights)

    def scatter_stencil(self, indices, fractions, values, weights):
        nodes = self.side**3
        total_nodes = nodes
        if indices.ndim == 3:
            total_nodes *= len(indices)
            indices = (
                indices
                + torch.arange(len(indices), device=indices.device)[:, None, None]
                * nodes
            )
        mass = fractions * weights.unsqueeze(-1)
        count = values.new_zeros(total_nodes, 1).index_add(
            0, indices.flatten(), mass.reshape(-1, 1)
        )
        channels = values.shape[-1]
        total = values.new_zeros(total_nodes, channels)
        total = total.index_add(
            0,
            indices.flatten(),
            (mass.unsqueeze(-1) * values.unsqueeze(-2)).reshape(-1, channels),
        )
        grid = torch.cat((total / count.clamp_min(1e-12), count.log1p()), dim=-1)
        return grid.reshape(*weights.shape[:-1], nodes, channels + 1)

    def surface_grid(self, case):
        xyz, bounds = case["boundary_xyz"], case["bounds"]
        surface = torch.cat(
            (
                case["normals"],
                F.one_hot(case["tags"], 6).to(xyz),
            ),
            dim=-1,
        )
        return self.scatter(xyz, surface, case["areas"], bounds)

    def bind_surface(
        self,
        samples,
        bounds,
        conditions,
        xyz,
        normals,
        areas,
        reference,
        invariant=False,
        geometry_code=None,
        geometry_offset=None,
    ):
        """Bind one surface or a batch with precomputed, weight-independent geometry samples."""
        if (geometry_code is None) != (self.geometry_encoder is None):
            raise ValueError("Adaptive model requires an encoded source triangle grid")
        shape = samples.shape[:-1]
        context = torch.cat((bounds[..., 1, :] - bounds[..., 0, :], conditions), dim=-1)
        inputs = torch.cat(
            (
                samples,
                self.grid.expand(*shape, -1),
                context.unsqueeze(-2).expand(*shape, -1),
            ),
            dim=-1,
        )
        geometry = self.geometry(inputs)
        if geometry_offset is not None:
            if geometry_offset.shape != geometry.shape:
                raise ValueError("Expected a geometry offset at each latent site")
            geometry = geometry + geometry_offset
        if geometry_code is not None:
            lattice_xyz = bounds[..., :1, :] + self.grid * (
                bounds[..., 1:, :] - bounds[..., :1, :]
            )
            geometry = geometry + read_geometry(
                geometry_code, lattice_xyz, with_global=True
            )
        factors = self.hyper(geometry.mean(-2)).reshape(
            *shape[:-1], 2, self.config["rank"], self.config["width"]
        )
        a, b = factors.unbind(-3)
        return CaseField(
            self,
            bounds,
            geometry,
            a,
            b,
            xyz,
            normals,
            areas,
            reference,
            invariant,
            geometry_code=geometry_code,
        )

    def bind(self, case, *, geometry_code=None):
        """@entry Build the model for one geometry and fixed operating condition."""
        if (self.observed_flow is not None
                and observation_scope(case) != self.config["observed_flow"]["scope"]):
            raise ValueError("Observed-flow checkpoint requires its trained geometry and conditions")
        mask = case["load_mask"]
        if self.geometry_encoder is not None and geometry_code is None:
            if case.get("voxel_grid") is None:
                raise ValueError(
                    "Adaptive model requires a case prepared from source triangles"
                )
            geometry_code = self.geometry_encoder(case["voxel_grid"])
        samples = self.surface_grid(case)
        if geometry_code is not None:
            # BC types remain spatial inputs. Native geometry already supplies shape.
            samples = torch.cat(
                (
                    torch.zeros_like(samples[..., :3]),
                    samples[..., 3:9],
                    torch.zeros_like(samples[..., 9:]),
                ),
                dim=-1,
            )
        field = self.bind_surface(
            samples,
            case["bounds"],
            case["conditions"],
            case["boundary_xyz"][mask],
            case["normals"][mask],
            case["areas"][mask],
            case["reference"],
            self.config["invariant_readout"]
            and case.get("time_invariant_cp_cl", False),
            geometry_code=geometry_code,
        )
        return replace(
            field, boundary=BoundaryGeometry(case), load_tags=case["tags"][mask]
        )


def read_geometry(code, xyz, with_global=False):
    if isinstance(code, BatchedGeometryCode):
        return code.read(xyz, with_global)
    if isinstance(code, tuple):
        return torch.stack(
            [read_geometry(g, q, with_global) for g, q in zip(code, xyz, strict=True)]
        )
    features = code.at(xyz)
    return features + code.coarse.mean(0) if with_global else features


@dataclass(frozen=True)
class CaseField:
    net: LatentSolver
    bounds: Tensor
    geometry: Tensor
    a: Tensor
    b: Tensor
    load_xyz: Tensor
    normals: Tensor
    areas: Tensor
    reference: Tensor
    use_invariant_readout: bool = False
    invariant_state: Tensor | None = None
    boundary: BoundaryGeometry | None = None
    load_tags: Tensor | None = None
    declared_load_surface: bool = True
    geometry_code: GeometryCode | BatchedGeometryCode | tuple | None = None

    def adapt(self, features):
        return (
            features + (features @ self.a.transpose(-1, -2)) @ self.b / self.a.shape[-2]
        )

    def static_state(self):
        """Untimed operating-point representation with no flow observations."""
        missing = self.geometry.new_zeros(*self.geometry.shape[:-1], 5)
        state = self.adapt(
            self.net.initial(torch.cat((self.geometry, missing), dim=-1))
        )
        if self.geometry_code is not None:
            state = self.net.geometry_reader(state, self.geometry_code)
        for block in self.net.blocks:
            state = block(state, self.net.side)
        return state

    def initialize(self, xyz, values):
        # Observations are only used here. All subsequent steps consume latent state.
        xyz, values = (
            torch.as_tensor(v, device=self.geometry.device, dtype=self.geometry.dtype)
            for v in (xyz, values)
        )
        if (
            xyz.ndim != 2
            or xyz.shape[1] != 3
            or not len(xyz)
            or values.shape != (len(xyz), 4)
            or not torch.isfinite(values).all()
        ):
            raise ValueError(
                "Expected sampled initial coordinates [N,3] and finite observations [N,4]"
            )
        data = self.net.scatter(xyz, values, torch.ones_like(xyz[:, 0]), self.bounds)
        return self.adapt(self.net.initial(torch.cat((self.geometry, data), dim=-1)))

    def start(self, initial_condition, values=None):
        """@entry Start a frame from (sample coordinates, observations) or four uniform values."""
        legacy_pair = values is not None
        if legacy_pair:
            state = self.initialize(initial_condition, values)
        elif isinstance(initial_condition, tuple) and len(initial_condition) == 2:
            state = self.initialize(*initial_condition)
        else:
            uniform = torch.as_tensor(
                initial_condition,
                device=self.geometry.device,
                dtype=self.geometry.dtype,
            )
            if uniform.shape != (4,) or not torch.isfinite(uniform).all():
                raise ValueError(
                    "Uniform initial condition requires three velocities and Cp"
                )
            # Uniform observations at every latent site, one observation per site.
            data = torch.cat((uniform, uniform.new_tensor([2.0]).log())).expand(
                len(self.geometry), -1
            )
            state = self.adapt(
                self.net.initial(torch.cat((self.geometry, data), dim=-1))
            )
        field = (
            replace(self, invariant_state=state) if self.use_invariant_readout else self
        )
        return (field, state) if legacy_pair else FieldFrame(field, state)

    def stationary_state(self, current):
        if self.use_invariant_readout and self.invariant_state is None:
            raise ValueError(
                "Call field.start to initialize this trajectory's invariant readout"
            )
        return self.invariant_state if self.use_invariant_readout else current

    def step(self, state, boundary, dt, *, local_attention_bias=None, refine_features=None):
        """@entry Advance the high-dimensional field by one physical time interval."""
        dt = torch.as_tensor(dt, dtype=state.dtype, device=state.device).reshape(())
        if (
            not torch.isfinite(dt)
            or dt <= 0
            or boundary.shape != (5,)
            or not torch.isfinite(boundary).all()
        ):
            raise ValueError("Expected positive dt and five finite step controls")
        if self.net.observed_flow is not None:
            return self.net.observed_flow.step(state, boundary, dt)
        features = (
            state + self.geometry + self.net.controls(torch.cat((boundary, dt[None])))
        )
        if self.geometry_code is not None:
            features = self.net.geometry_reader(features, self.geometry_code)
        for block in self.net.blocks:
            features = block(features, self.net.side, local_attention_bias)
        if refine_features is not None:
            features = refine_features(features)
        updated = state + dt * self.net.rate(self.adapt(features))
        return bound_latent(updated, self.net.config.get("latent_rms_limit"))

    def features_at(self, state, xyz, patch=None):
        indices, weights = self.net.stencil(xyz, self.bounds)
        detail = self.boundary.at(xyz, patch) if self.boundary is not None else None
        return self.interpolate_features(state, xyz, indices, weights, detail)

    def interpolate_features(self, state, xyz, indices, weights, detail=None):
        features = torch.cat((state, self.geometry), dim=-1)
        if features.ndim == 3:
            batch = torch.arange(len(features), device=features.device)[:, None, None]
            neighbors = features[batch, indices]
        else:
            neighbors = features[indices]
        local = (neighbors * weights[..., None]).sum(dim=-2)
        low, high = self.bounds.unbind(-2)
        unit = (xyz - low.unsqueeze(-2)) / (high - low).unsqueeze(-2)
        features = self.net.query_net(torch.cat((local, unit), dim=-1))
        if self.geometry_code is not None:
            features = features + read_geometry(self.geometry_code, xyz)
        if detail is not None:
            features = features + self.net.local_geometry(detail)
        return self.adapt(features)

    def query(self, state, xyz, kind, patch=None):
        """@entry Decode physical channels only at requested coordinates."""
        observation = self.net.observed_flow
        if kind == "volume" and observation is not None:
            if xyz.shape == (0, 3):
                return state.new_empty((0, 4))
            self.net.stencil(xyz, self.bounds)
            coordinates = observation.coordinate_features(xyz, self.bounds, self.boundary.at(xyz))
            return observation.decode(observation.modes(state), coordinates)
        features = self.features_at(state, xyz)
        pressure_features = features
        stationary = self.stationary_state(state)
        if state is not stationary:
            pressure_features = self.features_at(stationary, xyz)
        p = self.net.pressure(pressure_features)
        if kind == "volume":
            return torch.cat((self.net.velocity(features), p), dim=-1)
        if kind == "wall":
            wall = features if patch is None else self.features_at(state, xyz, patch)
            return torch.cat((p, self.net.shear(wall)), dim=-1)
        raise ValueError("Query kind must be volume or wall")

    def coefficients(self, state, stencil=None):
        loads = self._read_loads(state, stencil)
        stationary = self.stationary_state(state)
        if state is not stationary and self.declared_load_surface:
            fixed_loads = self._read_loads(stationary, stencil)
            return torch.stack((loads[0], fixed_loads[1]))
        return loads

    def _read_loads(self, state, stencil=None):
        ids, weights = (
            self.net.stencil(self.load_xyz, self.bounds) if stencil is None else stencil
        )
        tags = self.load_tags
        if tags is None:
            tags = torch.zeros_like(self.areas, dtype=torch.long)
        detail = local_features(torch.zeros_like(self.load_xyz), self.normals, tags)
        features = self.interpolate_features(state, self.load_xyz, ids, weights, detail)
        return self.pool_loads(features)

    def pool_loads(self, features):
        wall = self.net.load_features(
            torch.cat((features, self.load_xyz, self.normals), dim=-1)
        )
        scores = self.net.load_score(wall).squeeze(-1) + self.areas.log()
        pooled = (scores.softmax(-1).unsqueeze(-1) * wall).sum(-2)
        return self.net.load_head(torch.cat((pooled, self.reference), dim=-1))

    def on_patch(self, patch):
        if patch is None:
            return self
        geom = self.boundary
        mask = geom.patch_mask(patch)
        return replace(
            self,
            load_xyz=geom.xyz[mask],
            normals=geom.normals[mask],
            areas=geom.areas[mask],
            load_tags=geom.tags[mask],
            declared_load_surface=torch.equal(mask, geom.load_mask),
        )

    def integrated_loads(self, state, batch=4096):
        """Integrate decoded traction with each quadrature site's own normal and tag."""
        force = state.new_zeros(3)
        stationary = self.stationary_state(state)
        for xyz, normals, areas, tags in zip(
            self.load_xyz.split(batch),
            self.normals.split(batch),
            self.areas.split(batch),
            self.load_tags.split(batch),
            strict=True,
        ):
            ids, weights = self.net.stencil(xyz, self.bounds)
            detail = local_features(torch.zeros_like(xyz), normals, tags)
            wall = self.interpolate_features(state, xyz, ids, weights, detail)
            pressure = self.net.pressure(self.features_at(stationary, xyz))
            traction = self.net.shear(wall) - pressure * normals
            force = force + (traction * areas[:, None]).sum(0)
        return force @ self.reference[1:].reshape(2, 3).T / self.reference[0]


@dataclass(frozen=True)
class FieldFrame:
    """One latent state and its bound case network. Queries are read-only."""

    network: CaseField
    z: Tensor

    def __call__(self, x, y, z, field_name, *, patch=None):
        """@entry Query a point, a slice grid or a surface in the case reference units."""
        coords = torch.broadcast_tensors(
            *(
                torch.as_tensor(c, device=self.z.device, dtype=self.z.dtype)
                for c in (x, y, z)
            )
        )
        xyz = torch.stack(coords, dim=-1).reshape(-1, 3)
        if patch is not None:
            self.network.boundary.patch_mask(patch)
        if field_name == "velocity":
            kind, component = "volume", slice(0, 3)
        elif field_name in ("pressure", "Cp"):
            kind, component = ("volume", 3) if patch is None else ("wall", 0)
        elif field_name == "wallShearStress":
            kind, component = "wall", slice(1, 4)
        else:
            raise ValueError(f"Unknown field {field_name!r}")
        values = torch.cat(
            [
                self.network.query(self.z, q, kind, patch)[:, component]
                for q in xyz.split(4096)
            ]
        )
        result = self.observed(values, kind, component)
        return result.reshape(coords[0].shape + result.shape[1:])

    def observed(self, values, kind, component=slice(None)):
        masks = self.network.net.supervised
        return (
            values
            if masks is None
            else values.masked_fill(
                ~masks[kind][component].to(values.device), float("nan")
            )
        )

    def loads(self, patch=None):
        """Learned [Cd, Cl] on the selected surface, using the case reference area and axes."""
        return self.observed(
            self.network.on_patch(patch).coefficients(self.z), "coefficients"
        )

    def integrated_loads(self, patch=None, batch=4096):
        """Independent force diagnostic from decoded Cp and shear acting on the solid."""
        field = self.network.on_patch(patch)
        masks = self.network.net.supervised
        if masks is not None and not masks["wall"].all():
            return self.z.new_full((2,), float("nan"))
        return field.integrated_loads(self.z, batch)

    def step(self, dt, boundary_conditions):
        """@entry Return a new frame after one positive physical time interval."""
        controls = torch.as_tensor(
            boundary_conditions, device=self.z.device, dtype=self.z.dtype
        )
        return FieldFrame(self.network, self.network.step(self.z, controls, dt))
