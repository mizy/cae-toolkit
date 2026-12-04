"""Fit one linear neural operator for the span-averaged 12 x 5 pressure residual.
Training targets are manufactured pressure fields on an unobstructed coarse duct.
The fine solver measures the remaining residual on the actual obstacle geometry.
"""
from pathlib import Path
import numpy as np

nx, ny = 12, 5
size = nx * ny
laplace = np.zeros((size, size))
for y in range(ny):
    for x in range(nx):
        i = y * nx + x
        for xx, yy in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
            if xx < 0 or yy < 0 or yy >= ny:
                continue
            laplace[i, i] -= 1
            if xx < nx:
                laplace[i, yy*nx+xx] += 1
rng = np.random.default_rng(2026)
target = rng.normal(size=(size, 8*size))
inputs = laplace @ target
weights = np.linalg.lstsq(inputs.T, target.T, rcond=None)[0].T
assert np.max(np.abs(weights @ laplace - np.eye(size))) < 1e-9
(Path(__file__).resolve().parents[1] / "src/coarse_weights.f32").write_bytes(weights.astype("<f4").tobytes())
