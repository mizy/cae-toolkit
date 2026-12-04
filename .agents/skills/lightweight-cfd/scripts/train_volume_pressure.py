"""Build the rectangular reference inverse and fit a shared linear pressure operator.

The restriction sums over 8 x 8 tiles and averages across the periodic span.
The prolongation is bilinear with a linear taper to the zero outlet ghost.
Each 60 x 60 table maps a restricted residual to a coarse pressure correction.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

NX, NY, NZ = 96, 40, 8
BLOCK = 8
CX, CY = NX // BLOCK, NY // BLOCK
SIZE = CX * CY
Y, X = np.indices((NY, NX))
GROUP = (X // BLOCK + CX * (Y // BLOCK)).ravel()


def prolongation(pressure_ends=False):
    """One row per XY cell, one column per coarse basis pressure."""
    basis = np.zeros((NX * NY, SIZE))
    x = (X + 0.5) / BLOCK - 0.5
    y = (Y + 0.5) / BLOCK - 0.5
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - i, y - j
    taper = np.minimum(1, (NX - X) / (BLOCK / 2 + 0.5))
    if pressure_ends:
        taper = np.minimum(1, np.minimum(X + 0.5, NX - 0.5 - X) / (BLOCK / 2))
    for ix, wx in [(i, 1 - fx), (i + 1, fx)]:
        for iy, wy in [(j, 1 - fy), (j + 1, fy)]:
            col = (np.clip(ix, 0, CX - 1) + CX * np.clip(iy, 0, CY - 1)).ravel()
            basis[np.arange(NX * NY), col] += (wx * wy * taper).ravel()
    return basis


def coarse_matrix(solid, basis, pressure_ends=False):
    """Apply the fine masked Laplacian to each basis, then sum each block.

    Internal fluid-fluid contributions cancel in this restriction. Across a
    block interface, each open face adds equal and opposite signed jumps.
    """
    fluid = ~solid
    matrix = np.zeros((SIZE, SIZE))
    for axis, stride, interface in [
        (2, 1, (X % BLOCK == BLOCK - 1) & (X < NX - 1)),
        (1, NX, (Y % BLOCK == BLOCK - 1) & (Y < NY - 1)),
    ]:
        idx = np.flatnonzero(interface)
        open_fraction = (
            (fluid & np.roll(fluid, -1, axis=axis)).mean(axis=0).ravel()[idx]
        )
        jump = (basis[idx + stride] - basis[idx]) * open_fraction[:, None]
        np.add.at(matrix, GROUP[idx], jump)
        np.add.at(matrix, GROUP[idx + stride], -jump)
    outlet = np.flatnonzero(X == NX - 1)
    np.add.at(
        matrix, GROUP[outlet], -basis[outlet] * fluid[:, :, -1].mean(axis=0)[:, None]
    )
    if pressure_ends:
        # Both end pressures are specified half a cell from the unknown.
        left = np.flatnonzero(X == 0)
        np.add.at(
            matrix, GROUP[left], -2 * basis[left] * fluid[:, :, 0].mean(axis=0)[:, None]
        )
        np.add.at(
            matrix,
            GROUP[outlet],
            -basis[outlet] * fluid[:, :, -1].mean(axis=0)[:, None],
        )
    return matrix


def fit_shared_operator(basis, empty):
    rng = np.random.default_rng(72041)
    z, y, x = np.indices((NZ, NY, NX))
    residuals, corrections = [], []
    for sample in range(64):
        xc, yc, zc = rng.uniform([15, 9, 2.6], [78, 30, 4.4])
        ax, ay, az = rng.uniform([3, 3, 1.3], [11, 7, 3])
        coords = [(x - xc) / ax, (y - yc) / ay, (z - zc) / az]
        if sample % 2:
            body = np.maximum.reduce([abs(a) for a in coords]) < 1
        else:
            body = sum(a * a for a in coords) < 1
        matrix = coarse_matrix(body, basis)
        target = rng.standard_normal((SIZE, 4 * SIZE))
        # Include both smooth/long-range pressure corrections and independent modes.
        target[:, :SIZE] = solve(empty, target[:, :SIZE])
        target /= np.linalg.norm(target, axis=0)
        residuals.append(matrix @ target)
        corrections.append(target)
    rhs = np.concatenate(residuals, axis=1)
    pressure = np.concatenate(corrections, axis=1)
    return np.linalg.lstsq(rhs.T, pressure.T, rcond=None)[0].T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "cases",
        type=Path,
        nargs="*",
        help="optional voxel cases for per-geometry direct inverses",
    )
    parser.add_argument("--refined-reference", action="store_true", help="write only the 5 mm rectangular reference inverse")
    args = parser.parse_args()
    if args.refined_reference:
        global NX, NY, NZ, BLOCK, Y, X, GROUP
        NX, NY, NZ, BLOCK = 192, 80, 16, 16
        Y, X = np.indices((NY, NX))
        GROUP = (X // BLOCK + CX * (Y // BLOCK)).ravel()
        matrix = coarse_matrix(np.zeros((NZ, NY, NX), dtype=bool), prolongation())
        inverse = solve(matrix, np.eye(SIZE))
        assert np.max(abs(inverse @ matrix - np.eye(SIZE))) < 1e-10
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "volume_coarse_refined.f32").write_bytes(inverse.astype("<f4").tobytes())
        return
    args.out.mkdir(parents=True, exist_ok=True)
    basis = prolongation()
    empty = coarse_matrix(np.zeros((NZ, NY, NX), dtype=bool), basis)
    inverse = np.linalg.inv(empty)
    assert np.max(abs(inverse @ empty - np.eye(SIZE))) < 1e-10
    (args.out / "empty.f32").write_bytes(inverse.astype("<f4").tobytes())
    two_ends = coarse_matrix(
        np.zeros((NZ, NY, NX), dtype=bool), prolongation(True), True
    )
    (args.out / "pressure-ends.f32").write_bytes(
        np.linalg.inv(two_ends).astype("<f4").tobytes()
    )
    trained = fit_shared_operator(basis, empty)
    (args.out / "learned.f32").write_bytes(trained.astype("<f4").tobytes())
    for path in args.cases:
        solid = np.zeros(NX * NY * NZ, dtype=bool)
        for start, length in json.loads(path.read_text())["geometry"]["solid_runs"]:
            solid[start : start + length] = True
        matrix = coarse_matrix(solid.reshape(NZ, NY, NX), basis)
        table = np.linalg.inv(matrix)
        (args.out / (path.stem + "-exact.f32")).write_bytes(
            table.astype("<f4").tobytes()
        )


if __name__ == "__main__":
    main()
