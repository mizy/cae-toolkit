"""Distil the discrete Neumann square-wall response into a small linear neural operator.

The model inputs are the 32 normal pressure jumps of the open-channel solution.
Targets solve the actual fluid-cell Poisson equation for random jump combinations.
The pressure problem is linear, so the decoder needs no nonlinear activation.
"""

from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

nx, ny = 96, 40
active = np.ones((ny, nx), bool)
active[17:25, 22:30] = False
ids = np.full(active.shape, -1, int)
ids[active] = np.arange(active.sum())
edges = (
    [(21, y) for y in range(17, 25)]
    + [(30, y) for y in range(17, 25)]
    + [(x, 16) for x in range(22, 30)]
    + [(x, 25) for x in range(22, 30)]
)
operator = sparse.lil_matrix((active.sum(), active.sum()))
for y, x in zip(*np.nonzero(active)):
    i = ids[y, x]
    for xx, yy in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
        if xx == nx:
            operator[i, i] -= 1
        elif 0 <= xx < nx and 0 <= yy < ny and active[yy, xx]:
            operator[i, i] -= 1
            operator[i, ids[yy, xx]] += 1
lu = splu(operator.tocsc())


def reference(jumps):
    rhs = np.zeros((active.sum(), jumps.shape[1]))
    for j, (x, y) in enumerate(edges):
        rhs[ids[y, x]] += jumps[j]
    return lu.solve(rhs)


rng = np.random.default_rng(42)
train = rng.normal(size=(32, 96))
decoder = np.linalg.lstsq(train.T, reference(train).T, rcond=None)[0].T
test = rng.normal(size=(32, 12))
np.testing.assert_allclose(decoder @ test, reference(test), atol=1e-10)
# The Dirichlet Green response on the fluid nodes is symmetric.
# Retain its boundary samples; harmonic extension reconstructs the volume.
boundary = decoder[[ids[y, x] for x, y in edges]]
np.testing.assert_allclose(boundary, boundary.T, atol=1e-10)
root = Path(__file__).resolve().parents[1] / "src"
(root / "boundary_response.f32").write_bytes(
    boundary[np.tril_indices(32)].astype("<f4").tobytes()
)

# Fit a coordinate RBF decoder away from the near-wall singularities.
target = np.zeros((nx * ny, 32))
target[active.ravel()] = decoder
y, x = np.indices((40, 96)).reshape(2, -1).astype(float)
near = (x >= 19) & (x <= 32) & (y >= 14) & (y <= 27)
sources = (
    [(21, j) for j in range(17, 25)]
    + [(30, j) for j in range(17, 25)]
    + [(j, 16) for j in range(22, 30)]
    + [(j, 25) for j in range(22, 30)]
)


def log_strip(dx, dy):
    return np.log(np.maximum(1e-12, np.cosh(np.pi * dx / 40) - np.cos(np.pi * dy / 40)))


features = []
for cx, cy in sources:

    def strip(dx):
        return log_strip(dx, y - cy) + log_strip(dx, y + cy + 1)

    features.append(
        (strip(x - cx) + strip(x + cx + 1) - strip(192 - x - cx) - strip(193 - x + cx))
        / (4 * np.pi)
    )
    dx, dy = x - cx, y - cy
    features.append(
        (dx**4 - 6 * dx**2 * dy**2 + dy**4) / np.maximum(1, dx * dx + dy * dy) ** 3
    )
for i in range(6):
    for j in range(3):
        features.append(((x - 96) / 96) ** i * ((y - 19.5) / 20) ** j)
features = np.stack(features, axis=1)
coef = np.linalg.lstsq(features[~near], target[~near], rcond=1e-11)[0].astype("<f4")
error = np.max(np.abs(features[~near] @ coef - target[~near]))
assert error < 0.0006, error

with (root / "rbf_decoder.f32").open("wb") as f:
    f.write(coef.tobytes())
    f.write(target[near].astype("<f4").tobytes())
