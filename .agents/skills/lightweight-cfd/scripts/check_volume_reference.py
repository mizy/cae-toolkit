"""Double-precision 3D MAC reference for a voxel_body case on the same grid.

Uses an independently assembled sparse-direct masked Poisson solve. Reports
volume extrema, integrated traction per span, section fluxes and slice means.
"""

import argparse
import json
from functools import cache
from pathlib import Path

import numpy as np
from reference_energy import Energy
from scipy.fft import dct, idct, irfft, rfft
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, cg, factorized

EX, EY, EZ = np.eye(3, dtype=int)
DIRECTIONS = (EX, EY, EZ)


def tapered_block(nx, ny, nz, h):
    """Physical cell-centre classifier for samples/tapered-block-mm.stl."""
    z, y, x = np.ogrid[:nz, :ny, :nx]
    z, y, x = ((a + 0.5) * h for a in (z, y, x))
    f = (z - 0.014) / 0.052
    return (
        (z >= 0.014)
        & (z < 0.066)
        & (x >= 0.200 + 0.030 * f)
        & (x < 0.340 - 0.030 * f)
        & (y >= 0.150 + 0.020 * f)
        & (y < 0.250 - 0.020 * f)
    )


def masked_pressure_solver(mat, wet):
    """Solve the actual masked SPD matrix; precondition with an empty duct.
    The DCT-IV uses a half-cell outlet Dirichlet value in the preconditioner.
    The physical matrix retains its original outlet ghost condition.
    """
    nz, ny, nx = wet.shape
    z = 4 * np.sin(np.pi * np.arange(nz // 2 + 1) / nz) ** 2
    y = 4 * np.sin(np.pi * np.arange(ny) / (2 * ny)) ** 2
    x = 4 * np.sin(np.pi * (np.arange(nx) + 0.5) / (2 * nx)) ** 2
    inverse = 1 / (z[:, None, None] + y[None, :, None] + x[None, None, :])
    rhs = np.zeros(wet.shape)

    def precondition(residual):
        rhs[wet] = residual
        v = dct(rhs, type=4, axis=2, norm="ortho")
        v = dct(v, type=2, axis=1, norm="ortho")
        v = irfft(rfft(v, axis=0) * inverse, n=nz, axis=0)
        v = idct(v, type=2, axis=1, norm="ortho")
        return idct(v, type=4, axis=2, norm="ortho")[wet]

    A = (-mat).tocsr()
    M = LinearOperator(A.shape, matvec=precondition, dtype=float)
    last = np.zeros(A.shape[0])

    def solve(b):
        nonlocal last
        last, info = cg(A, -b, x0=last, M=M, rtol=1e-10, atol=1e-13, maxiter=300)
        if info != 0:
            raise RuntimeError(f"masked pressure CG did not converge (info={info})")
        return last

    return solve


def rollout(
    case,
    checkpoints,
    taper_refinement=None,
    *,
    include_fields=False,
    inlet_changes=None,
):
    r = taper_refinement or 1
    nx, ny, nz = 96 * r, 40 * r, 8 * r
    h, dt = case["cell_size_m"] / r, case["time_step_s"] / r
    rho, nu = case["density_kg_m3"], case["kinematic_viscosity_m2_s"]
    base = np.zeros(96 * 40 * 8, dtype=bool)
    for first, count in case["geometry"]["solid_runs"]:
        base[first : first + count] = True
    if taper_refinement is not None:
        if not np.array_equal(
            tapered_block(96, 40, 8, case["cell_size_m"]).ravel(), base
        ):
            raise ValueError(
                "case occupancy differs from the analytically regenerated tapered-block fixture"
            )
        body = tapered_block(nx, ny, nz, h)
    else:
        body = base.reshape(nz, ny, nx)
    if case["inlet"] == "pressure":
        from reference_pressure_ports import PressureChannel

        if any((inlet_changes or {}).values()):
            raise ValueError("fixed pressure boundaries require zero imposed speed")
        solver = PressureChannel({**case, "cell_size_m": h, "time_step_s": dt}, body)
        wet = ~body
        for step in range(1, r * max(checkpoints) + 1):
            u = solver.step()
            if step % r or step // r not in checkpoints:
                continue
            faces = u[:, :, :, 1:]
            left = np.stack(
                (
                    u[0, :, :, :-1],
                    np.pad(faces[1, :, :-1, :], ((0, 0), (1, 0), (0, 0))),
                    np.roll(faces[2], 1, axis=0),
                )
            )
            center = 0.5 * (faces + left)
            p = solver.q[wet] * rho + case["outlet_pressure_pa"]
            yield {
                "step": step,
                "time_s": step * dt,
                "grid": [nx, ny, nz],
                "solid_cells": int(body.sum()),
                "body_raster_volume_m3": float(body.sum() * h**3),
                "drag_n_per_m": solver.drag_per_span(rho),
                "pressure_min_pa": float(p.min()),
                "pressure_max_pa": float(p.max()),
                "velocity_max_m_s": float(np.linalg.norm(center, axis=0)[wet].max()),
                "pressure_drop_pa": float(
                    rho * (solver.q[:, :, 0] - solver.q[:, :, -1]).mean()
                ),
                "inlet_flow_m2_s": float(u[0, :, :, 0].sum() * h / nz),
                "outlet_flow_m2_s": float(u[0, :, :, -1].sum() * h / nz),
                "max_spanwise_velocity_m_s": float(abs(center[2][wet]).max()),
                "max_divergence_s_inv": float(
                    abs((faces - left).sum(axis=0)[wet]).max() / h
                ),
                **(
                    {"thermal": solver.thermal_metrics}
                    if solver.heat is not None
                    else {}
                ),
                **(
                    {"kinematic": solver.q.copy(), "faces": faces.copy(), "solid": body}
                    if include_fields
                    else {}
                ),
            }
        return
    energy = Energy(case, body, h, dt) if case.get("thermal") is not None else None
    wet = ~body
    _, y, x = np.indices(body.shape)

    @cache
    def indices(dx, dy, dz):
        return np.ix_(
            (np.arange(nz) + dz) % nz,
            np.clip(np.arange(ny) + dy, 0, ny - 1),
            np.clip(np.arange(nx) + dx, 0, nx - 1),
        )

    @cache
    def solid(dx, dy, dz):
        return (
            body[indices(dx, dy, dz)]
            & (x + dx >= 0)
            & (x + dx < nx)
            & (y + dy >= 0)
            & (y + dy < ny)
        )

    ids = np.full(body.shape, -1)
    ids[wet] = np.arange(wet.sum())
    diag = np.zeros_like(ids)
    rows = []
    cols = []
    for d in DIRECTIONS:
        for sign in [-1, 1]:
            sh = sign * d
            face = (
                wet
                & (x + sh[0] >= 0)
                & (y + sh[1] >= 0)
                & (y + sh[1] < ny)
                & ~solid(*sh)
            )
            diag += face
            neighbor = face & (x + sh[0] < nx)
            rows.append(ids[neighbor])
            cols.append(ids[indices(*sh)][neighbor])
    count = sum(len(a) for a in rows)
    mat = coo_matrix(
        (
            np.r_[np.ones(count), -diag[wet]],
            (np.concatenate(rows + [ids[wet]]), np.concatenate(cols + [ids[wet]])),
        )
    ).tocsc()
    solve = masked_pressure_solver(mat, wet) if r > 1 else factorized(mat)
    u = np.zeros((3, nz, ny, nx))
    pressure = np.zeros_like(x, dtype=float)
    profile = np.ones(ny)
    if case["inlet"] == "parabolic":
        eta = (np.arange(ny) + 0.5) / ny
        profile = 6 * eta * (1 - eta)

    def minmod(a, b):
        return np.where(a * b > 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0.0)

    blocked = [body | solid(*d) for d in DIRECTIONS]
    blocked[1][:, -1, :] = True
    target_speed = case["inlet_speed_m_s"]
    inlet_changes = inlet_changes or {}
    for step in range(1, r * max(checkpoints) + 1):
        if (step - 1) % r == 0:
            target_speed = inlet_changes.get((step - 1) // r + 1, target_speed)
        inlet = target_speed * min(1, step / (60 * r)) * profile

        @cache
        def face(k, dx, dy, dz, inlet_rows=inlet):
            v = u[k][indices(dx, dy, dz)]
            if k == 1 and dy < 0:
                v[:, :-dy, :] = 0
            if dx < 0:
                v[:, :, :-dx] = (
                    inlet_rows[np.clip(np.arange(ny) + dy, 0, ny - 1)][None, :, None]
                    if k == 0
                    else 0.0
                )
            return v

        star = np.empty_like(u)
        for k, a in enumerate(DIRECTIONS):
            rate = np.zeros_like(pressure)
            v = u[k]
            for j, e in enumerate(DIRECTIONS):
                hi, lo = face(k, *e), face(k, *-e)
                if k != j:
                    hi = np.where(solid(*e) & solid(*(a + e)), -v, hi)
                    lo = np.where(solid(*-e) & solid(*(a - e)), -v, lo)
                if case["wall"] == "no_slip" and j == 1 and k != 1:
                    hi = np.where(y == ny - 1, -v, hi)
                    lo = np.where(y == 0, -v, lo)
                ah = 0.5 * (u[j] + face(j, *a))
                al = 0.5 * (face(j, *-e) + face(j, *(a - e)))
                if k == j:
                    ah, al = 0.5 * (v + hi), 0.5 * (v + lo)
                s = minmod(v - lo, hi - v)
                sm = minmod(lo - face(k, *(-2 * e)), v - lo)
                sp = minmod(hi - v, face(k, *(2 * e)) - hi)
                fh = ah * np.where(ah >= 0, v + 0.5 * s, hi - 0.5 * sp)
                fl = al * np.where(al >= 0, lo + 0.5 * sm, v - 0.5 * s)
                rate += nu * (hi + lo - 2 * v) / h**2 - (fh - fl) / h
            star[k] = np.where(blocked[k], 0, v + dt * rate)

        if energy is not None:
            acceleration = energy.face_acceleration()
            if acceleration is not None:
                for k in range(3):
                    star[k] += np.where(blocked[k], 0.0, dt * acceleration[k])

        def left_faces(field, inlet_rows):
            faces = [field[k][indices(*-e)] for k, e in enumerate(DIRECTIONS)]
            faces[0][:, :, 0] = inlet_rows[None, :]
            faces[1][:, 0, :] = 0
            return np.stack(faces)

        div = np.sum(star - left_faces(star, inlet), axis=0)
        pressure[wet] = solve(div[wet] * h / dt)
        for k, e in enumerate(DIRECTIONS):
            pn = pressure[indices(*e)]
            if k == 0:
                pn[:, :, -1] = 0
            u[k] = np.where(blocked[k], 0, star[k] - dt / h * (pn - pressure))
        thermal = energy.step(u, inlet) if energy is not None else None
        if step % r == 0 and step // r in checkpoints:
            left = left_faces(u, inlet)
            center = 0.5 * (u + left)
            speed = np.sqrt(np.sum(center**2, axis=0))
            wall_x = pressure * h * (solid(*EX).astype(float) - solid(*-EX))
            for tangent in (EY, EZ):
                wall_x += (
                    2
                    * nu
                    * center[0]
                    * (solid(*tangent).astype(float) + solid(*-tangent))
                )
            p = rho * pressure[wet] + case["outlet_pressure_pa"]
            yield {
                **(
                    {"kinematic": pressure.copy(), "faces": u.copy(), "solid": body}
                    if include_fields
                    else {}
                ),
                **({"thermal": thermal} if thermal is not None else {}),
                "step": step,
                "time_s": step * dt,
                "grid": [nx, ny, nz],
                "solid_cells": int(body.sum()),
                "body_raster_volume_m3": float(body.sum() * h**3),
                "drag_n_per_m": float(rho * wall_x[wet].sum() / nz),
                "pressure_min_pa": float(p.min()),
                "pressure_max_pa": float(p.max()),
                "velocity_max_m_s": float(speed[wet].max()),
                "pressure_drop_pa": float(
                    rho * (pressure[:, :, 0] - pressure[:, :, -1]).mean()
                ),
                "inlet_flow_m2_s": float(inlet.sum() * h),
                "outlet_flow_m2_s": float(u[0, :, :, -1].sum() * h / nz),
                "max_spanwise_velocity_m_s": float(np.abs(center[2][wet]).max()),
                "max_divergence_s_inv": float(
                    abs((u - left).sum(axis=0)[wet]).max() / h
                ),
            }
        face.cache_clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--steps", nargs="+", type=int, default=[1, 16, 60, 96])
    parser.add_argument(
        "--taper-refinement",
        choices=[1, 2],
        type=int,
        help="regenerate the physical tapered STL fixture, retaining the same domain and inlet ramp; checkpoints use base-grid step numbers",
    )
    args = parser.parse_args()
    case = json.loads(args.case.read_text())
    if case["geometry"]["type"] != "voxel_body" or min(args.steps) < 1:
        parser.error("expected a volumetric case with positive checkpoint steps")
    print(
        json.dumps(
            list(rollout(case, set(args.steps), args.taper_refinement)),
            indent=2,
            allow_nan=False,
        )
    )
