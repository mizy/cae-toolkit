"""@entry Generate a body-fitted P2/P1 reference for the two XY obstacle cases."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

# Native steps and the display sampling interval. The reference integrates at
# a separate timestep and samples exactly at the corresponding physical times.
RUNS = {"ramp": (3200, 80, 800, 32000, .001),
        "square": (1600, 40, 400, 12800, .00075)}


def make_mesh(case, max_h):
    import ngsolve as ng
    from netgen.geom2d import SplineGeometry

    (x0, y0), (x1, y1) = case["geometry"]["bounds_m"]
    solid, = case["geometry"]["solids"]
    geo = SplineGeometry()

    def contour(points, names):
        indices = [geo.AppendPoint(*p) for p in points]
        for i, name in enumerate(names):
            geo.Append(["line", indices[i], indices[(i + 1) % len(indices)]],
                       leftdomain=1, rightdomain=0, bc=name,
                       maxh=max_h * .7 if name == "body" else max_h)

    if min(p[1] for p in solid) == y0:
        # The polygon spans both ports along the floor. Retain only its
        # interface with the fluid, ordered from inlet to outlet.
        floor = sorted(p for p in solid if p[1] > y0)
        assert floor[0][0] == x0 and floor[-1][0] == x1
        contour([*floor, [x1, y1], [x0, y1]],
                ["body"] * (len(floor) - 1) + ["outlet", "top", "inlet"])
    else:
        contour([[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                ["bottom", "outlet", "top", "inlet"])
        contour(list(reversed(solid)), ["body"] * len(solid))
    return ng.Mesh(geo.GenerateMesh(maxh=max_h, grading=.35))


def comparison_support(grid):
    # Compare only complete fluid cells. Sample the FEM solution with a
    # tensor-product three-point Gauss rule in each such Cartesian cell.
    cells = sorted((c for c in grid["cells"] if c["value_index"] is not None),
                   key=lambda c: c["value_index"])
    assert [c["value_index"] for c in cells] == list(range(len(cells)))
    support = np.flatnonzero([c["fluid_fraction"] == 1. for c in cells])
    bounds = np.asarray([cells[i]["bounds_m"] for i in support])
    roots, weights = np.polynomial.legendre.leggauss(3)
    offsets = np.stack(np.meshgrid(roots, roots), axis=-1).reshape(9, 2)
    weights = np.outer(weights, weights).ravel() / 4
    points = bounds.mean(1)[:, None, :] + .5 * np.diff(bounds, axis=1) * offsets
    return support, points, weights


def solve(case, mesh, grid, dt, steps, stride):
    import ngsolve as ng

    bc = case["boundary_conditions"]
    fluid = case["fluid"]
    nu, rho = fluid["kinematic_viscosity_m2_s"], fluid["density_kg_m3"]
    assert bc["outlet_pressure_pa"] == 0
    wall_x = "body|inlet" + "".join(f"|{w}" for w in ("bottom", "top") if bc[w] == "no_slip")
    wall_y = "body|inlet|bottom|top"
    space = ng.FESpace([ng.H1(mesh, order=2, dirichlet=wall_x),
                        ng.H1(mesh, order=2, dirichlet=wall_y), ng.H1(mesh, order=1)])
    ux, uy, p = space.TrialFunction()
    vx, vy, q = space.TestFunction()
    div = lambda x, y: ng.grad(x)[0] + ng.grad(y)[1]
    laplace = sum(nu * ng.grad(u) * ng.grad(v) for u, v in [(ux, vx), (uy, vy)])
    stokes = (laplace - p * div(vx, vy) - q * div(ux, uy)) * ng.dx
    mass = (ux * vx + uy * vy) * ng.dx
    mass_op = ng.BilinearForm(space)
    mass_op += mass
    mass_op.Assemble()

    def system(mass_weight):
        op = ng.BilinearForm(space)
        op += stokes
        op += mass_weight * mass
        op.Assemble()
        return op, op.mat.Inverse(space.FreeDofs(), inverse="umfpack")

    field = ng.GridFunction(space)
    inlet = ng.GridFunction(space)
    inlet.components[0].Set(bc["inlet_speed_m_s"], definedon=mesh.Boundaries("inlet"))
    u, v, pressure = field.components
    velocity = ng.CF((u, v))
    convection = ng.LinearForm(space)
    convection += (ng.InnerProduct(velocity, ng.grad(u)) * vx +
                   ng.InnerProduct(velocity, ng.grad(v)) * vy) * ng.dx
    support, points, weights = comparison_support(grid)
    points = mesh(*points.reshape(-1, 2).T)
    normal = ng.specialcf.normal(2)

    def sample():
        values = np.stack([g(points).reshape(-1, 9) @ weights for g in (u, v, rho * pressure)], axis=-1)
        flux_in = -ng.Integrate(velocity * normal, mesh, definedon=mesh.Boundaries("inlet"))
        flux_out = ng.Integrate(velocity * normal, mesh, definedon=mesh.Boundaries("outlet"))
        if not np.isfinite(values).all() or abs(flux_in - flux_out) > 1e-8:
            raise ValueError(f"reference port fluxes {flux_in:g} / {flux_out:g}, "
                             f"sample absmax {np.max(abs(values), axis=0)}")
        return values, flux_in, flux_out

    mac_dt = case["time_step_s"]
    substeps = round(steps * mac_dt / dt)
    sample_every = round(stride * mac_dt / dt)
    assert abs(sample_every * dt - stride * mac_dt) < 1e-12
    assert substeps == steps // stride * sample_every
    last = field.vec.CreateVector()
    last.data = field.vec
    previous_conv = field.vec.CreateVector()
    previous_conv[:] = 0
    rhs = field.vec.CreateVector()
    lift = field.vec.CreateVector()
    be, inv_be = system(1 / dt)
    bdf, inv_bdf = system(1.5 / dt)
    frames = [sample()]
    for i in range(1, substeps + 1):
        convection.Assemble()
        if i == 1:
            matrix, inverse = be.mat, inv_be
            rhs.data = (1 / dt) * (mass_op.mat * field.vec) - convection.vec
        else:
            matrix, inverse = bdf.mat, inv_bdf
            rhs.data = (1 / dt) * (mass_op.mat * (2 * field.vec - .5 * last)) - 2 * convection.vec + previous_conv
        ramp = bc["inlet_ramp_steps"]
        native_step = int(np.floor(i * dt / mac_dt + 1e-8))
        fraction = min(1., max(0, native_step - 1) / ramp) if ramp else 1.
        lift.data = fraction * inlet.vec
        last.data = field.vec
        previous_conv.data = convection.vec
        field.vec.data = lift + inverse * (rhs - matrix * lift)
        if i % sample_every == 0:
            frames.append(sample())

    # Newton on the stationary problem, initialized from the final startup
    # field. Check the free weak equations, including continuity.
    field.vec.data += (1. - fraction) * inlet.vec
    stationary = ng.BilinearForm(space)
    stationary += stokes
    stationary.Assemble()
    jacobian = ng.BilinearForm(space)
    jacobian += stokes
    perturbation = ng.CF((ux, uy))
    jacobian += sum((ng.InnerProduct(velocity, ng.grad(du)) +
                     ng.InnerProduct(perturbation, ng.grad(a))) * test
                    for du, a, test in [(ux, u, vx), (uy, v, vy)]) * ng.dx
    history = []
    for _ in range(20):
        convection.Assemble()
        rhs.data = stationary.mat * field.vec + convection.vec
        jacobian.Assemble()
        inverse = jacobian.mat.Inverse(space.FreeDofs(), inverse="umfpack")
        change = inverse * rhs
        last.data = change
        error = float(ng.Norm(last) / ng.Norm(field.vec))
        history.append(error)
        field.vec.data -= last
        del inverse
        if error < 1e-9:
            break
    else:
        raise RuntimeError(f"stationary FEM did not converge: {history}")
    return support, frames, sample(), history


def main():
    import ngsolve as ng

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=RUNS)
    parser.add_argument("mac_field", type=Path, help="accepted native planar JSON or JSONL with grid")
    parser.add_argument("out", type=Path)
    parser.add_argument("--coarse", action="store_true")
    args = parser.parse_args()
    with args.mac_field.open() as source:
        snapshot = json.loads(source.readline())
    case, grid = snapshot["case"], snapshot["grid"]
    steps, stride, _, _, dt = RUNS[args.case]
    h = .016 if args.coarse else .010
    if not args.coarse:
        dt /= 2
    # Match the native f32 timestep rather than its rounded input spelling.
    mac_dt = case["time_step_s"]
    dt = mac_dt * (stride / round(stride * mac_dt / dt))
    ng.SetNumThreads(2)
    started = time.monotonic()
    mesh = make_mesh(case, h)
    print(f"{args.case}: {mesh.ne} triangles, dt={dt:g}", flush=True)
    support, frames, stationary, history = solve(case, mesh, grid, dt, steps, stride)
    metadata = dict(solver="NGSolve", version=ng.__version__, triangles=mesh.ne, max_h_m=h, dt_s=dt,
                    wall_s=time.monotonic() - started, stationary_newton_relative_updates=history,
                    startup_steps=list(range(0, steps + 1, stride)),
                    startup_port_flux_m2_s=[r[1:] for r in frames], steady_port_flux_m2_s=stationary[1:],
                    case=case)
    np.savez_compressed(args.out, metadata=json.dumps(metadata), support=support,
                        startup=np.stack([frame[0] for frame in frames]), steady=stationary[0])
    print(f"{args.case}: {metadata['wall_s']:.2f}s, Newton last {history[-1]:.3g}", flush=True)


if __name__ == "__main__":
    main()
