"""Independent 2-D CPU reference for span-uniform incompressible flow.
Double precision sparse direct pressure solve. Optional spatial/temporal refinement.
Outputs slice and traction on a smooth held-out change in inflow.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import factorized


class Channel:
    def __init__(self, refinement, obstacle, case=None):
        self.level = r = refinement
        self.nx, self.ny = nx, ny = 96 * r, 40 * r
        case = {} if case is None else case
        self.h = float(np.float32(case.get("cell_size_m", 0.01))) / r
        self.dt = float(np.float32(case.get("time_step_s", 0.0025))) / r
        self.nu = float(np.float32(case.get("kinematic_viscosity_m2_s", 0.0008)))
        self.rho = float(np.float32(case.get("density_kg_m3", 1.0)))
        self.p_out = float(np.float32(case.get("outlet_pressure_pa", 0.0)))
        self.no_slip = case.get("wall") == "no_slip"
        self.parabolic = case.get("inlet") == "parabolic"
        self.velocity_inlet = case.get("inlet") != "pressure"
        self.y, self.x = np.indices((ny, nx))
        self.mask_cache = {}
        geometry = case.get("geometry")
        if geometry is None:
            self.solid = (
                obstacle
                & (self.x >= 22 * r)
                & (self.x < 30 * r)
                & (self.y >= 17 * r)
                & (self.y < 25 * r)
            )
        else:
            self.solid = self.rasterize(geometry)
        self.fluid = ~self.solid
        cols = np.arange(nx * ny).reshape(ny, nx)
        data, rows, columns = [], [], []
        diagonal = np.zeros_like(self.x)
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            x, y = self.x + dx, self.y + dy
            has_neighbor = (
                (x >= 0) & (y >= 0) & (y < ny) & ~self.in_solid(dx, dy) & self.fluid
            )
            diagonal += has_neighbor
            has_neighbor &= x < nx
            rows.extend(cols[has_neighbor])
            columns.extend(cols[y[has_neighbor], x[has_neighbor]])
            data.extend(np.ones(has_neighbor.sum()))
        diagonal[self.solid] = 1
        M = coo_matrix(
            (
                np.r_[data, -diagonal.ravel()],
                (np.r_[rows, cols.ravel()], np.r_[columns, cols.ravel()]),
            ),
            shape=(nx * ny, nx * ny),
        )
        self.solve = factorized(M.tocsc())
        self.u = np.zeros((2, ny, nx))
        self.p = np.zeros((ny, nx))

    def rasterize(self, geometry):
        x, y = (self.x + 0.5) * self.h, (self.y + 0.5) * self.h
        if geometry["type"] == "empty":
            return np.zeros(x.shape, dtype=bool)
        if geometry["type"] == "block":
            return (
                (x >= np.float32(geometry["x_min_m"]))
                & (x < np.float32(geometry["x_max_m"]))
                & (y >= np.float32(geometry["y_min_m"]))
                & (y < np.float32(geometry["y_max_m"]))
            )
        if geometry["type"] != "polygon":
            raise ValueError(f"unsupported geometry: {geometry['type']}")
        vertices = np.array(geometry["vertices_m"], dtype=np.float32).astype(float)
        interior = np.zeros(x.shape, dtype=bool)
        for (x1, y1), (x2, y2) in zip(vertices, np.roll(vertices, -1, axis=0)):
            if y2 != y1:
                interior ^= ((y1 > y) != (y2 > y)) & (
                    x < x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                )
        return interior

    def in_solid(self, dx, dy):
        key = (dx, dy)
        if key not in self.mask_cache:
            x, y = self.x + dx, self.y + dy
            self.mask_cache[key] = (
                (x >= 0)
                & (y >= 0)
                & (x < self.nx)
                & (y < self.ny)
                & self.solid[np.clip(y, 0, self.ny - 1), np.clip(x, 0, self.nx - 1)]
            )
        return self.mask_cache[key]

    def step(self, inlet, face_acceleration=None):
        if not self.velocity_inlet:
            raise ValueError("use PressureChannel for a prescribed pressure inlet")
        nx, ny = self.nx, self.ny
        eta = (np.arange(ny) + 0.5) / ny
        inlet_rows = (
            6.0 * inlet * eta * (1.0 - eta) if self.parabolic else np.full(ny, inlet)
        )
        dirs = [(1, 0), (0, 1)]
        cache = {}

        def vel(axis, dx, dy):
            key = axis, dx, dy
            if key in cache:
                return cache[key]
            x, y = self.x + dx, self.y + dy
            field = self.u[axis, np.clip(y, 0, ny - 1), np.clip(x, 0, nx - 1)]
            if axis == 1:
                field[y < 0] = 0.0
            field[x < 0] = (
                inlet_rows[np.clip(y[x < 0], 0, ny - 1)] if axis == 0 else 0.0
            )
            cache[key] = field
            return field

        def minmod(a, b):
            return np.where(
                a * b > 0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0
            )

        star = self.u.copy()
        for k, (ax, ay) in enumerate(dirs):
            v = self.u[k]
            rate = np.zeros_like(v)
            for d, (dx, dy) in enumerate(dirs):
                hi, lo = vel(k, dx, dy), vel(k, -dx, -dy)
                if d != k:
                    hi = np.where(
                        self.in_solid(dx, dy) & self.in_solid(dx + ax, dy + ay), -v, hi
                    )
                    lo = np.where(
                        self.in_solid(-dx, -dy) & self.in_solid(-dx + ax, -dy + ay),
                        -v,
                        lo,
                    )
                if self.no_slip and k == 0 and d == 1:
                    hi = hi.copy()
                    lo = lo.copy()
                    hi[-1, :] = -v[-1, :]
                    lo[0, :] = -v[0, :]
                high = 0.5 * (vel(d, 0, 0) + vel(d, ax, ay))
                low = 0.5 * (vel(d, -dx, -dy) + vel(d, ax - dx, ay - dy))
                if d == k:
                    high, low = 0.5 * (v + hi), 0.5 * (v + lo)
                s = minmod(v - lo, hi - v)
                sm = minmod(lo - vel(k, -2 * dx, -2 * dy), v - lo)
                sp = minmod(hi - v, vel(k, 2 * dx, 2 * dy) - hi)
                fhi = high * np.where(high >= 0, v + 0.5 * s, hi - 0.5 * sp)
                flo = low * np.where(low >= 0, lo + 0.5 * sm, v - 0.5 * s)
                rate += self.nu * (hi + lo - 2 * v) / self.h**2 - (fhi - flo) / self.h
            if face_acceleration is not None:
                rate += face_acceleration[k]
            star[k] += self.dt * rate
            star[k, self.solid | self.in_solid(ax, ay)] = 0.0
        star[1, -1, :] = 0.0
        div = star[0] - np.column_stack((inlet_rows, star[0, :, :-1]))
        div += star[1] - np.pad(star[1, :-1, :], ((1, 0), (0, 0)))
        div[self.solid] = 0.0
        self.p = self.solve((div * self.h / self.dt).ravel()).reshape(ny, nx)
        for k, (dx, dy) in enumerate(dirs):
            dp = np.roll(self.p, shift=(-dy, -dx), axis=(0, 1)) - self.p
            if k == 0:
                dp[:, -1] = -self.p[:, -1]
            else:
                dp[-1, :] = 0.0
            self.u[k] = star[k] - self.dt / self.h * dp
            self.u[k, self.solid | self.in_solid(dx, dy)] = 0.0
        U = 0.5 * (self.u[0] + np.column_stack((inlet_rows, self.u[0, :, :-1])))
        V = 0.5 * (self.u[1] + np.pad(self.u[1, :-1, :], ((1, 0), (0, 0))))
        traction = (
            self.h * self.p * (self.in_solid(1, 0).astype(float) - self.in_solid(-1, 0))
        )
        traction += (
            2 * self.nu * U * (self.in_solid(0, -1).astype(float) + self.in_solid(0, 1))
        )
        return np.stack(
            [
                self.rho * self.p + self.p_out,
                np.hypot(U, V),
                self.rho * traction * self.fluid,
                self.solid,
            ],
            axis=-1,
        )


def speed(base_step):
    return (
        0.83
        if base_step <= 96
        else 1.19
        if base_step >= 144
        else 0.83 + 0.36 * (base_step - 96) / 48
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case",
        type=Path,
        help="Optional v1 local JSON case; uses its constant inlet target",
    )
    parser.add_argument("--refinement", type=int, default=1)
    parser.add_argument(
        "--save-slices",
        type=Path,
        help="Optional directory for diagnostic float32 snapshots",
    )
    args = parser.parse_args()
    if args.refinement not in (1, 2, 4):
        parser.error("supported refinement levels are 1, 2 and 4")
    if args.save_slices:
        args.save_slices.mkdir(parents=True, exist_ok=True)
    r = args.refinement
    case = json.loads(args.case.read_text()) if args.case else None
    solver = Channel(r, True, case)
    for i in range(1, 241 * r):
        b = i / r
        frame = solver.step(
            (case["inlet_speed_m_s"] if case else speed(b)) * min(b / 60, 1)
        )
        if i in [60 * r, 96 * r, 120 * r, 144 * r, 180 * r, 240 * r]:
            print(i, frame[:, :, 2].sum(), flush=True)
            if args.save_slices:
                frame.astype("<f4").tofile(args.save_slices / f"reference-{int(b)}.bin")
