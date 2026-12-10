"""Case-fixed monotone coordinate mapping and physical interpolation bindings."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.spatial import cKDTree

BACKGROUND = (48, 48, 36)
CORNERS = np.asarray(list(product((0, 1), repeat=3)))
ORDER = (2, 0, 1)
QUERY_FEATURES = 16


def centers(shape):
    return (np.indices(shape).reshape(3, -1).T + .5) / shape


def stencil(points, shape):
    index = points * shape - .5
    lower = np.floor(index).astype(int)
    fraction = index - lower
    cells = (lower[:, None] + CORNERS).clip(0, np.asarray(shape) - 1)
    ids = np.ravel_multi_index(cells.reshape(-1, 3).T, shape).reshape(-1, 8)
    weights = np.where(CORNERS, fraction[:, None], 1 - fraction[:, None]).prod(-1)
    return ids, weights


def fluid_mass(logits, wet):
    if not wet.any():
        raise ValueError("Density binding has no fluid cells")
    density = np.zeros(len(wet), dtype=np.float64)
    admissible = np.asarray(logits[wet], dtype=np.float64)
    importance = np.exp((admissible - admissible.max()).clip(-12, 0))
    density[wet] = .8 * importance / importance.sum() + .2 / wet.sum()
    return density


def cdf(weights):
    cumulative = weights.cumsum(axis=-1)
    cumulative /= cumulative[..., -1:]
    return np.concatenate((np.zeros_like(cumulative[..., :1]), cumulative), axis=-1)


def conditional(tables, *positions):
    indices = []
    for axis, coordinate in enumerate(positions):
        size = tables.shape[axis]
        index = (coordinate * size - .5).clip(0, size - 1)
        lower = index.astype(int)
        indices.append((lower, np.minimum(lower + 1, size - 1), (index - lower)[:, None]))
    first, second, fraction = indices[0]
    if len(indices) == 1:
        return (1 - fraction) * tables[first] + fraction * tables[second]
    low, high, fraction_y = indices[1]
    return ((1 - fraction) * ((1 - fraction_y) * tables[first, low] + fraction_y * tables[first, high])
            + fraction * ((1 - fraction_y) * tables[second, low] + fraction_y * tables[second, high]))


def evaluate_axis(table, value, quantile):
    count = table.shape[-1] - 1
    table = np.broadcast_to(table, (len(value), count + 1))
    value = np.clip(value, 0, 1)
    rows = np.arange(len(value))
    if quantile:
        left = np.zeros(len(rows), dtype=int)
        right = np.full(len(rows), count)
        for _ in range(count.bit_length()):
            middle = (left + right) // 2
            take_right = table[rows, middle] <= value
            left = np.where(take_right, middle, left)
            right = np.where(take_right, right, middle)
        cell = left
    else:
        cell = np.minimum((value * count).astype(int), count - 1)
    low, high = table[rows, cell], table[rows, cell + 1]
    if quantile:
        return (cell + (value - low) / (high - low)) / count
    return low + (value * count - cell) * (high - low)


class CoordinateWarp:
    def __init__(self, mass, order=ORDER):
        self.order = tuple(order)
        self.restore = np.argsort(order)
        if mass.ndim != 3 or not np.isfinite(mass).all() or (mass < 0).any() or not mass.any():
            raise ValueError("Expected a finite nonnegative 3D fluid mass")
        transport = (mass / mass.sum()) * (1 - 1e-4) + 1e-4 / mass.size
        density = transport.transpose(order)
        self.tables = cdf(density.sum((1, 2))), cdf(density.sum(2)), cdf(density)

    def map(self, points, *, quantile=False):
        x, y, z = np.asarray(points, dtype=np.float64)[:, self.order].T
        first, second, third = self.tables
        a = evaluate_axis(first, x, quantile)
        at = a if quantile else x
        b = evaluate_axis(conditional(second, at), y, quantile)
        bt = b if quantile else y
        c = evaluate_axis(conditional(third, at, bt), z, quantile)
        return np.column_stack((a, b, c))[:, self.restore]

    def inverse_with_jacobian(self, physical):
        physical = np.asarray(physical, dtype=np.float64)
        if physical.ndim != 2 or physical.shape[1] != 3 or not np.isfinite(physical).all():
            raise ValueError("Expected finite physical coordinates [N,3]")
        if ((physical < -1e-6) | (physical > 1 + 1e-6)).any():
            raise ValueError("Query coordinates are outside the case domain")
        physical = physical.clip(0, 1)
        mapped = self.map(physical)
        step = 1e-6
        jacobian = []
        for axis, direction in enumerate(np.eye(3)):
            plus = (physical + step * direction).clip(0, 1)
            minus = (physical - step * direction).clip(0, 1)
            jacobian.append((self.map(plus) - self.map(minus)) / (plus[:, axis] - minus[:, axis])[:, None])
        return mapped, np.stack(jacobian, axis=-1)


class GeometryDistance:
    """Signed geometry represented by the existing coarse and adaptive fine tokens."""

    def __init__(self, coarse, parents, fine, known_wet):
        self.coarse = self.features(coarse, 6)
        self.fine = self.features(fine, 24)
        self.known_wet = known_wet
        self.parent_row = np.full(216, -1)
        self.parent_row[parents] = np.arange(len(parents))

    @staticmethod
    def features(tokens, inverse_pitch):
        known = tokens[..., 3] > 0
        distance = tokens[..., 0] / inverse_pitch
        return np.stack((distance * np.where(known, tokens[..., 2], 1), distance, known), axis=-1)

    def __call__(self, points):
        ids, weight = stencil(points, (6, 6, 6))
        features = (self.coarse[ids] * weight[..., None]).sum(1)
        scaled = points.clip(0, 1) * 6
        cell = scaled.astype(int).clip(0, 5)
        parent = np.ravel_multi_index(cell.T, (6, 6, 6))
        rows = self.parent_row[parent]
        has_fine = rows >= 0
        ids, weight = stencil((scaled - cell)[has_fine], (4, 4, 4))
        features[has_fine] = (self.fine[rows[has_fine, None], ids] * weight[..., None]).sum(1)
        signed, unsigned, confidence = features.T
        unknown = confidence < 1 - 1e-7
        grid = np.asarray(self.known_wet.shape)
        cells = (points[unknown] * grid).astype(int).clip(0, grid - 1)
        signed[unknown] = unsigned[unknown] * np.where(self.known_wet[tuple(cells.T)], 1, -1)
        return signed


@dataclass
class CaseWarp:
    mapping: CoordinateWarp
    mass: np.ndarray
    grid: tuple
    site_xyz: np.ndarray
    wet: np.ndarray
    site_features: np.ndarray
    metric: np.ndarray
    volume: np.ndarray

    @classmethod
    def bind(cls, mass, grid, distance, order=ORDER):
        change = CoordinateWarp(mass, order)
        xyz = change.map(centers(grid), quantile=True)
        _, inverse = change.inverse_with_jacobian(xyz)
        local = np.linalg.inv(inverse)
        volume = np.linalg.det(local)
        signed = distance(xyz)
        if not (volume > 0).all() or not (signed >= 0).any():
            raise ValueError("Warp has invalid cells or no fluid sites")
        pitch = np.log(np.diagonal(local, axis1=1, axis2=2)).clip(-8, 8)
        density = mass_at(mass, xyz)
        features = np.column_stack((xyz, pitch, density, signed))
        return cls(change, mass, grid, xyz, signed >= 0, features.astype("f4"),
                   (inverse * np.asarray(grid)[None, :, None]).astype("f4"), volume.astype("f4"))

    def query(self, points, wall):
        logical, inverse = self.mapping.inverse_with_jacobian(points)
        ids, weight = stencil(logical, self.grid)
        displacement = self.site_xyz[ids] - points[:, None]
        signed = ((displacement - wall[:, None, 1:4]) * wall[:, None, 4:7]).sum(-1)
        close = wall[:, 0] <= 1.5 * np.linalg.norm(1 / np.asarray(self.grid))
        weight *= self.wet[ids] & ((signed >= -1e-6) | ~close[:, None])
        fallback = weight.sum(1) <= 1e-10
        if fallback.any():
            wet_ids = np.flatnonzero(self.wet)
            _, near = cKDTree(self.site_xyz[wet_ids]).query(
                points[fallback], k=[*range(1, min(16, len(wet_ids)) + 1)])
            choices = wet_ids[near]
            relative = self.site_xyz[choices] - points[fallback, None] - wall[fallback, None, 1:4]
            same_side = (relative * wall[fallback, None, 4:7]).sum(-1) >= -1e-6
            ids[fallback] = choices[np.arange(len(choices)), same_side.argmax(1), None]
            weight[fallback] = [1, 0, 0, 0, 0, 0, 0, 0]
        local = np.linalg.inv(inverse)
        cell = logical * self.grid
        pitch = np.log(np.diagonal(local, axis1=1, axis2=2)).clip(-8, 8)
        features = np.column_stack((cell - np.floor(cell) - .5,
                                    local.reshape(len(local), 9).clip(-16, 16),
                                    pitch, mass_at(self.mass, points)))
        return ids, (weight / weight.sum(1, keepdims=True)).astype("f4"), features.astype("f4")


def mass_at(mass, points):
    ids, weights = stencil(points, mass.shape)
    value = (mass.ravel()[ids] * weights).sum(1) * mass.size
    return np.log(value.clip(1e-4)).clip(-8, 8)
