"""@entry Independent steady P2/P1 incompressible FEM reference for the finite-span block, SI units."""

import argparse
import json
from pathlib import Path

import ngsolve as ng
import numpy as np
from netgen.occ import Box, OCCGeometry, Pnt


def block_mesh(h, wall_h, y0, y1, clearance):
    shape = Box(Pnt(0, 0, 0), Pnt(0.96, 0.4, 0.04)) - Box(
        Pnt(0.32, y0, clearance), Pnt(0.46, y1, 0.06)
    )
    for face in shape.faces:
        x, y, z = face.center
        if abs(x) < 1e-9:
            face.name = "inlet"
        elif abs(x - 0.96) < 1e-9:
            face.name = "outlet"
        elif min(abs(y), abs(y - 0.4)) < 1e-9:
            face.name = "yside"
        elif min(abs(z), abs(z - 0.04)) < 1e-9:
            face.name = "zside"
        else:
            face.name = "block"
            face.maxh = wall_h
    return ng.Mesh(OCCGeometry(shape).GenerateMesh(maxh=h, grading=0.35))


def solve(mesh):
    velocity = [
        ng.H1(mesh, order=2, dirichlet=bc)
        for bc in ("block|inlet", "block|inlet|yside", "block|inlet|zside")
    ]
    space = ng.FESpace([*velocity, ng.H1(mesh, order=1)])
    ux, uy, uz, p = space.TrialFunction()
    vx, vy, vz, q = space.TestFunction()
    u, v = (ux, uy, uz), (vx, vy, vz)
    div = lambda a: sum(ng.grad(a[i])[i] for i in range(3))
    field = ng.GridFunction(space)
    field.components[0].Set(0.02, definedon=mesh.Boundaries("inlet"))
    bc = field.vec.CreateVector()
    bc.data = field.vec
    old = field.vec.CreateVector()
    convector = ng.CF(tuple(field.components[:3]))
    a = ng.BilinearForm(space)
    a += (
        sum(
            0.002 * ng.grad(ui) * ng.grad(vi) + (ng.grad(ui) * convector) * vi
            for ui, vi in zip(u, v)
        )
        - p * div(v)
        - q * div(u)
    ) * ng.dx
    history = []
    for _ in range(20):
        a.Assemble()
        old.data = field.vec
        inv = a.mat.Inverse(freedofs=space.FreeDofs(), inverse="umfpack")
        field.vec.data = bc - inv * (a.mat * bc)
        del inv
        change = ng.Norm(field.vec - old) / ng.Norm(field.vec)
        print("Picard relative update", change, flush=True)
        history.append(change)
        if change < 1e-8:
            return field, history
    raise RuntimeError(f"Picard iteration did not converge: {history}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("far_h", type=float)
    ap.add_argument("body_h", type=float)
    ap.add_argument(
        "--block-y", nargs=2, type=float, default=(0.16, 0.26), metavar=("LOW", "HIGH")
    )
    ap.add_argument("--span-clearance", type=float, default=0.01)
    args = ap.parse_args()
    y0, y1 = args.block_y
    clearance = args.span_clearance
    if not 0 < y0 < y1 < 0.4 or not 0 < clearance < 0.04:
        ap.error("block must be inside the duct and straddle its spanwise midplane")
    args.out.mkdir(parents=True, exist_ok=True)
    ng.SetNumThreads(2)
    mesh = block_mesh(args.far_h, args.body_h, y0, y1, clearance)
    print("elements", mesh.ne, flush=True)
    field, history = solve(mesh)
    ux, uy, uz, p = field.components
    vel = ng.CF((ux, uy, uz))
    phi = ng.GridFunction(ux.space)
    phi.Set(1, definedon=mesh.Boundaries("block"))
    # Reaction on the solid. Factor two restores the other half of the periodic span.
    drag = -2 * ng.Integrate(
        0.002 * ng.grad(ux) * ng.grad(phi)
        + (ng.grad(ux) * vel) * phi
        - p * ng.grad(phi)[0],
        mesh,
    )
    pressure_drag = 2 * ng.Integrate(
        p * ng.specialcf.normal(3)[0], mesh, definedon=mesh.Boundaries("block")
    )
    data = {
        "block_y_m": [y0, y1],
        "span_clearance_m": clearance,
        "method": "steady Oseen Picard, body-fitted Taylor-Hood P2/P1",
        "ngsolve": ng.__version__,
        "tetrahedra_half_span": mesh.ne,
        "dofs": field.space.ndof,
        "relative_updates": history,
        "far_h_m": args.far_h,
        "body_h_m": args.body_h,
        "drag_n": drag,
        "pressure_drag_n": pressure_drag,
    }

    def evaluate(x, y, z):
        points = mesh(x.ravel(), y.ravel(), np.minimum(z, 0.08 - z).ravel())
        values = np.column_stack([g(points).ravel() for g in field.components])
        values[z.ravel() > 0.04, 2] *= -1
        return values

    for h in [0.01, 0.005]:
        nx, ny, nz = [round(a / h) for a in (0.96, 0.40, 0.08)]
        z, y, x = np.indices((nz, ny, nx), dtype=float) * h + h / 2
        wet = ~(
            (x > 0.32)
            & (x < 0.46)
            & (y > y0)
            & (y < y1)
            & (z > clearance)
            & (z < 0.08 - clearance)
        )
        a = np.full((*x.shape, 4), np.nan)
        a[wet] = evaluate(x[wet], y[wet], z[wet])
        np.save(args.out / f"centers-{round(1000 * h)}mm.npy", a)

    # Identical physical section locations, dense independent midpoint quadrature.
    z, y = (np.indices((32, 160), dtype=float) + 0.5) * 0.0025
    sections = {}
    for x in (0.10, 0.48, 0.86):
        f = evaluate(np.full_like(y, x), y, z)
        sections[str(x)] = {
            "p_pa": float(np.mean(f[:, 3])),
            "flow_m3_s": float(0.0025**2 * f[:, 0].sum()),
            "lower_share": float(f[y.ravel() < 0.20, 0].sum() / f[:, 0].sum()),
        }

    # Flux through both spanwise passages directly alongside the block.
    def passage(zlo, zhi, ylo, yhi):
        nz, ny = [max(1, round(length / 0.0005)) for length in (zhi - zlo, yhi - ylo)]
        z, y = np.indices((nz, ny), dtype=float) + 0.5
        dz, dy = (zhi - zlo) / nz, (yhi - ylo) / ny
        values = evaluate(np.full_like(y, 0.39), ylo + dy * y, zlo + dz * z)
        return float(2 * dz * dy * values[:, 0].sum())

    data["gap_flow_m3_s"] = passage(0, clearance, y0, y1)
    data["lower_passage_m3_s"] = passage(clearance, 0.04, 0, y0)
    data.update(
        sections=sections,
        dp_pa=sections["0.1"]["p_pa"] - sections["0.86"]["p_pa"],
        share=sections["0.48"]["lower_share"],
    )
    (args.out / "results.json").write_text(json.dumps(data, indent=2) + "\n")
    print("dp, share, drag", data["dp_pa"], data["share"], drag, flush=True)


if __name__ == "__main__":
    main()
