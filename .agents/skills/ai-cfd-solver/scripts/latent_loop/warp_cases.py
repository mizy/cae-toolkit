"""Create the fixed case map and bind CFD observations in the computational grid."""

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from latent_loop.data import geom_lookup
from latent_loop.network import GRID
from latent_loop.warp import CaseWarp, GeometryDistance, centers, fluid_mass


def prepared_grid(case, target_grid):
    """Resolve the source mask grid before a density warp binds new sites."""
    sites = case.static["wet"].numel()
    if sites == np.prod(target_grid):
        return target_grid
    if sites == np.prod(GRID):
        return GRID
    raise ValueError(f"Unrecognized prepared case grid with {sites} sites for {target_grid}")


def geometry_distance(case, grid):
    return GeometryDistance(*(case.static[key].cpu().numpy() for key in ("coarse", "parents", "fine")),
                            case.static["wet"].cpu().numpy().reshape(prepared_grid(case, grid)))


def density_grid(case, model, distance_field=None):
    xyz = centers(model.warp_background)
    if distance_field is None:
        distance_field = geometry_distance(case, model.grid)
    distance = distance_field(xyz)
    ids, weights = geom_lookup(xyz, case.static["parents"].cpu().numpy())
    return xyz.astype("f4"), ids, weights, distance.astype("f4")


def observation_stencil(query, source, wall, scale):
    _, ids = cKDTree(source * scale).query(query * scale, k=list(range(1, min(12, len(source)) + 1)))
    anchor = wall[ids[:, 0]]
    offset = source[ids] - query[:, None]
    plane = source[ids[:, 0]] + anchor[:, 1:4]
    side = ((source[ids] - plane[:, None]) * anchor[:, None, 4:7]).sum(-1) >= -1e-6
    weights = 1 / np.linalg.norm(offset * scale, axis=2).clip(1e-8) ** 2
    weights *= side | (anchor[:, None, 0] > .1)
    missing = weights.sum(1) == 0
    weights[missing, 0] = 1
    return ids, (weights / weights.sum(1, keepdims=True)).astype("f4")


@torch.no_grad()
def bind_case(case, model):
    if case.warp is not None:
        raise ValueError("Each case accepts a single fixed coordinate binding")
    case.warp_distance = geometry_distance(case, model.grid)
    xyz, ids, weights, distance = density_grid(case, model, case.warp_distance)
    device = case.device
    code, condition = model.encode_conditions(case.static)
    density = []
    for left in range(0, len(xyz), 4096):
        selection = slice(left, left + 4096)
        inputs = (torch.as_tensor(array[selection], device=device) for array in (xyz, ids, weights, distance))
        density.append(model.density_logits(code, condition, *inputs).float().cpu().numpy())
    mass = fluid_mass(np.concatenate(density), distance >= 0).reshape(model.warp_background)
    case.warp = CaseWarp.bind(mass, model.grid, case.warp_distance, model.warp_order)
    xyz_ids, xyz_weights = geom_lookup(case.warp.site_xyz, case.static["parents"].cpu().numpy())
    case.static.update({key: torch.as_tensor(value, device=device) for key, value in {
        "gids": xyz_ids, "gweights": xyz_weights, "wet": case.warp.wet,
        "site_features": case.warp.site_features, "metric": case.warp.metric, "volume": case.warp.volume,
    }.items()})
    points, *_, wall = case.query
    source = points.cpu().numpy()
    scale = np.exp(case.static["condition"][9:12].cpu().numpy())
    ids, weights = observation_stencil(case.warp.site_xyz, source, wall.cpu().numpy(), scale)
    case.ids = case.labels[torch.as_tensor(ids, device=device)]
    case.weights = torch.as_tensor(weights, device=device)
    case.query = bind_query(case.warp, case.query)


def bind_query(warp, query):
    xyz, _, _, gids, gweights, wall = query
    ids, weights, features = warp.query(xyz.cpu().numpy(), wall.cpu().numpy())
    return (xyz, torch.as_tensor(ids, device=xyz.device), torch.as_tensor(weights, device=xyz.device),
            gids, gweights, wall, torch.as_tensor(features, device=xyz.device))


def query_coordinates(case, physical_xyz):
    """@entry Bind arbitrary coordinates in the case's normalized physical box."""
    if case.warp is None:
        raise ValueError("Arbitrary coordinate binding needs a warped case")
    xyz = np.asarray(physical_xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite physical coordinates [N,3]")
    distance = case.warp_distance
    signed = distance(xyz)
    if (signed < 0).any():
        raise ValueError("At least one requested coordinate is inside the solid")
    step = 1e-4
    offsets = np.eye(3) * step
    grad = np.column_stack(tuple((distance((xyz + axis).clip(0, 1))
                                  - distance((xyz - axis).clip(0, 1))) / (2 * step)
                                 for axis in offsets))
    normal = grad / np.linalg.norm(grad, axis=1, keepdims=True).clip(1e-8)
    wall = np.column_stack((abs(signed), -signed[:, None] * normal, normal, np.ones(len(xyz))))
    gids, gweights = geom_lookup(xyz, case.static["parents"].cpu().numpy())
    packed = tuple(torch.as_tensor(array, device=case.device) for array in
                   (xyz.astype("f4"), gids, gweights, wall.astype("f4")))
    coordinates, gids, gweights, wall = packed
    return bind_query(case.warp, (coordinates, None, None, gids, gweights, wall))


def density_target(case, shape, xyz, wet):
    """Build an oracle label using CFD snapshots solely during density fitting."""
    source = case.query[0].cpu().numpy()
    wall = case.query[-1].cpu().numpy()
    scale = np.exp(case.static["condition"][9:12].cpu().numpy())
    ids, weights = observation_stencil(xyz, source, wall, scale)
    frames = np.unique(np.linspace(0, len(case.samples) - 1, min(4, len(case.samples)), dtype=int))
    values = case.samples[frames][:, case.labels.cpu()][:, ids].float().numpy()
    values = np.einsum("tqkc,qk->tqc", values, weights)[:, :, :4].reshape(len(frames), *shape, 4)
    wet = wet.reshape(shape)
    mag = np.zeros((*shape, 4), dtype=np.float32)
    for axis in range(3):
        near, far = [slice(None)] * 3, [slice(None)] * 3
        near[axis], far[axis] = slice(0, -1), slice(1, None)
        near, far = tuple(near), tuple(far)
        delta = (values[(slice(None), *near)] - values[(slice(None), *far)]) ** 2
        difference = delta.mean(0) * (wet[near] & wet[far])[..., None]
        mag[near] += difference
        mag[far] += difference
    speed = np.sqrt(mag[..., :3].sum(-1))
    pressure = np.sqrt(mag[..., 3])
    monitor = np.hypot(speed / max(np.quantile(speed[wet], .9), 1e-8),
                       pressure / max(np.quantile(pressure[wet], .9), 1e-8))
    monitor = gaussian_filter(monitor.clip(0, np.quantile(monitor[wet], .995)), .75)
    support = gaussian_filter(wet.astype("f4"), .75)
    score = monitor / support.clip(.01)
    target = np.log((score / max(score[wet].mean(), 1e-8)).clip(.025))
    return target.ravel().astype("f4")
