"""FP64 MAC reference with a full pressure unknown and Dirichlet data at both x end faces.

The GPU separates a linear pressure lift. Here the predictor has no such force.
The prescribed pressures enter the sparse Poisson RHS and the end-face gradients.
"""

import base64

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import factorized


def physical_mask(case, refinement=1):
    if case["geometry"]["type"] == "voxel_body":
        if refinement != 1:
            raise ValueError("re-rasterize the STL to refine a voxel body")
        mask = np.zeros(96 * 40 * 8, dtype=bool)
        for start, count in case["geometry"]["solid_runs"]:
            mask[start : start + count] = True
        return mask.reshape(8, 40, 96)
    from check_refinement import Channel

    section = Channel(refinement, True, case).solid[None]
    return (
        np.repeat(section, 8 * refinement, axis=0)
        if case["span"] == "full"
        else section
    )


class PressureChannel:
    def __init__(self, case, solid):
        self.solid = np.asarray(solid, dtype=bool)
        self.depth, self.ny, self.nx = self.solid.shape
        self.dims = 3 if self.depth > 1 else 2
        self.h = float(np.float32(case["cell_size_m"]))
        self.dt = float(np.float32(case["time_step_s"]))
        self.nu = float(np.float32(case["kinematic_viscosity_m2_s"]))
        self.no_slip = case["wall"] == "no_slip"
        self.dp = (
            float(np.float32(case["inlet_pressure_pa"]))
            - float(np.float32(case["outlet_pressure_pa"]))
        ) / float(np.float32(case["density_kg_m3"]))
        self.velocity = np.zeros((3, self.depth, self.ny, self.nx + 1))
        self.q = np.zeros_like(self.solid, dtype=float)
        self.dirs = np.eye(3, dtype=int)
        self.ids = np.full(self.solid.shape, -1)
        self.ids[~self.solid] = np.arange((~self.solid).sum())
        diag = np.zeros(self.solid.shape)
        rows = []
        cols = []
        _z, y, x = np.indices(self.solid.shape)
        for direction in self.dirs[: self.dims]:
            for sign in (-1, 1):
                dx, dy, dz = sign * direction
                inside = (
                    (x + dx >= 0)
                    & (x + dx < self.nx)
                    & (y + dy >= 0)
                    & (y + dy < self.ny)
                )
                other = np.roll(self.ids, (-dz, -dy, -dx), (0, 1, 2))
                joined = inside & (self.ids >= 0) & (other >= 0)
                rows.extend(self.ids[joined])
                cols.extend(other[joined])
                diag += joined
        diag[:, :, 0] += 2
        diag[:, :, -1] += 2
        wet = self.ids[~self.solid]
        values = np.r_[np.ones(len(rows)), -diag[~self.solid]]
        matrix = coo_matrix(
            (values, (np.r_[rows, wet], np.r_[cols, wet])), shape=(len(wet), len(wet))
        ).tocsc()
        if len(wet) > 50000 and self.depth > 1:
            from check_volume_reference import masked_pressure_solver

            self.solve = masked_pressure_solver(matrix, ~self.solid)
        else:
            self.solve = factorized(matrix)
        from reference_energy import Energy

        self.heat = (
            Energy(case, self.solid, self.h, self.dt) if case.get("thermal") else None
        )
        self.thermal_metrics = None
        # Predictor columns correspond to positive faces of cells -1 through nx-1.
        self.z, self.y, self.x = np.indices(self.velocity.shape[1:])
        self.x -= 1
        self.coords = {}
        self.mask_cache = {}
        self.free = []
        for k, (dx, dy, dz) in enumerate(self.dirs):
            free = ~(self.solid_at(0, 0, 0) | self.solid_at(dx, dy, dz))
            if k == 1:
                free &= self.y < self.ny - 1
            self.free.append(free)

        if seed := case.get("initial_flow"):
            if (
                self.depth != 1
                or self.h != float(np.float32(seed["cell_size_m"]))
                or (self.ny, self.nx) != (40, 96)
            ):
                raise ValueError(
                    "a recorded initial streamfunction has fixed physical sampling; use the matched lattice"
                )
            raw = base64.b64decode(seed["streamfunction_m2_s_f32le"], validate=True)
            psi = np.frombuffer(raw, dtype="<f4").reshape(self.ny + 1, self.nx + 1)
            self.velocity[0, 0] = np.diff(psi, axis=0) / np.float32(self.h)
            self.velocity[1, 0, :, 1:] = -np.diff(psi[1:], axis=1) / np.float32(self.h)
            self.velocity[1, 0, :, 0] = self.velocity[1, 0, :, 1]

    def locations(self, dx, dy, dz):
        key = (dx, dy, dz)
        if key not in self.coords:
            z = np.arange(self.depth) + dz
            y = np.arange(self.ny) + dy
            x = np.arange(self.nx + 1) + dx
            self.coords[key] = np.ix_(
                z % self.depth, np.clip(y, 0, self.ny - 1), np.clip(x, 0, self.nx)
            )
        return self.coords[key]

    def solid_at(self, dx, dy, dz):
        key = (dx, dy, dz)
        if key not in self.mask_cache:
            x = self.x + dx
            y = self.y + dy
            self.mask_cache[key] = (
                self.solid[
                    (self.z + dz) % self.depth,
                    np.clip(y, 0, self.ny - 1),
                    np.clip(x, 0, self.nx - 1),
                ]
                & (x >= 0)
                & (x < self.nx)
                & (y >= 0)
                & (y < self.ny)
            )
        return self.mask_cache[key]

    def step(self):
        heat = self.heat
        acceleration = heat.face_acceleration() if heat is not None else None
        left_acceleration = None
        if acceleration is not None:
            b = heat.buoyancy
            left_acceleration = (
                -b["expansion_per_k"]
                * b["gravity_m_s2"][0]
                * (heat.theta[:, :, 0] + heat.t0 - b["reference_temperature_k"])
            )

        u = self.velocity
        u[1:, :, :, 0] = u[1:, :, :, 1]  # Tangential zero-gradient exterior states.
        cache = {}

        def face(k, dx, dy, dz):
            key = (k, dx, dy, dz)
            if key not in cache:
                f = u[k][self.locations(dx, dy, dz)]
                if k == 1 and dy < 0:
                    f[:, :-dy, :] = 0.0
                cache[key] = f
            return cache[key]

        def minmod(a, b):
            return np.where(a * b > 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0.0)

        star = np.zeros_like(u)
        for k, a in enumerate(self.dirs[: self.dims]):
            rate = np.zeros_like(u[k])
            v = u[k]
            for j, e in enumerate(self.dirs[: self.dims]):
                hi, lo = face(k, *e), face(k, *-e)
                if k != j:
                    hi = np.where(self.solid_at(*e) & self.solid_at(*(a + e)), -v, hi)
                    lo = np.where(self.solid_at(*-e) & self.solid_at(*(a - e)), -v, lo)
                if self.no_slip and j == 1 and k != 1:
                    hi = hi.copy()
                    lo = lo.copy()
                    hi[:, -1, :] = -v[:, -1, :]
                    lo[:, 0, :] = -v[:, 0, :]
                sh = 0.5 * (face(j, 0, 0, 0) + face(j, *a))
                sl = 0.5 * (face(j, *-e) + face(j, *(a - e)))
                if k == j:
                    sh, sl = 0.5 * (v + hi), 0.5 * (v + lo)
                slope = minmod(v - lo, hi - v)
                hm = minmod(lo - face(k, *(-2 * e)), v - lo)
                hp = minmod(hi - v, face(k, *(2 * e)) - hi)
                high = sh * np.where(sh >= 0, v + 0.5 * slope, hi - 0.5 * hp)
                low = sl * np.where(sl >= 0, lo + 0.5 * hm, v - 0.5 * slope)
                rate += self.nu * (hi + lo - 2 * v) / self.h**2 - (high - low) / self.h
            star[k] = np.where(self.free[k], v + self.dt * rate, 0.0)
        if acceleration is not None:
            for k in range(self.dims):
                star[k, :, :, 1:] += np.where(
                    self.free[k][:, :, 1:], self.dt * acceleration[k], 0.0
                )
            star[0, :, :, 0] += self.dt * left_acceleration
        rhs = np.diff(star[0], axis=2)
        y = star[1, :, :, 1:]
        rhs += y - np.pad(y[:, :-1, :], ((0, 0), (1, 0), (0, 0)))
        w = star[2, :, :, 1:]
        rhs += w - np.roll(w, 1, axis=0)
        rhs *= self.h / self.dt
        rhs[:, :, 0] -= 2 * self.dp
        wet = ~self.solid
        self.q[wet] = self.solve(rhs[wet])
        q = self.q
        gradx = np.concatenate(
            (2 * (q[:, :, :1] - self.dp), np.diff(q, axis=2), -2 * q[:, :, -1:]), axis=2
        )
        u[0] = np.where(self.free[0], star[0] - self.dt / self.h * gradx, 0.0)
        for k, axis in [(1, 1), (2, 0)]:
            grad = np.roll(q, -1, axis=axis) - q
            u[k, :, :, 1:] = np.where(
                self.free[k][:, :, 1:], star[k, :, :, 1:] - self.dt / self.h * grad, 0.0
            )
        if heat is not None:
            self.thermal_metrics = heat.step(u[:, :, :, 1:], u[0, :, :, 0])
        return u

    def drag_per_span(self, rho):
        wet = ~self.solid
        right = np.roll(self.solid, -1, axis=2)
        left = np.roll(self.solid, 1, axis=2)
        traction = self.q * self.h * (right.astype(float) - left)
        center_u = 0.5 * (self.velocity[0, :, :, :-1] + self.velocity[0, :, :, 1:])
        for axis in [1, 0][: self.dims - 1]:
            contact = np.roll(self.solid, -1, axis=axis).astype(float) + np.roll(
                self.solid, 1, axis=axis
            )
            traction += 2 * self.nu * center_u * contact
        return float(rho * traction[wet].sum() / self.depth)


def reference_run(
    case, base_steps, window, refinement=1, include_faces=False, time_substeps=None
):
    """Compute boundary flux, section drop and force in the same physical window."""
    body = physical_mask(case, refinement)
    domain = dict(case)
    domain["cell_size_m"] = case["cell_size_m"] / refinement
    substeps = time_substeps or refinement**2
    domain["time_step_s"] = case["time_step_s"] / substeps
    solver = PressureChannel(domain, body)
    end = base_steps * float(np.float32(case["time_step_s"]))
    force_integral = 0.0
    peak_transport = 0.0
    for i in range(1, base_steps * substeps + 1):
        v = solver.step()
        number = (
            solver.dt
            / solver.h
            * (
                sum(np.max(abs(v[k])) for k in range(solver.dims))
                + 2 * solver.dims * solver.nu / solver.h
            )
        )
        peak_transport = max(peak_transport, number)
        if number > 1:
            raise ArithmeticError(f"reference transport number {number} exceeds one")
        weight = min(solver.dt, max(0.0, i * solver.dt - (end - window)))
        if weight:
            force_integral += weight * solver.drag_per_span(case["density_kg_m3"])
    span = 8 * float(np.float32(case["cell_size_m"]))
    area = solver.h * span / solver.depth
    result = {
        "peak_transport_number": float(peak_transport),
        "nx": solver.nx,
        "ny": solver.ny,
        "nz": solver.depth,
        "dt_s": solver.dt,
        "time_s": end,
        "mean_drag_n_per_m": force_integral / window,
        "mean_drag_n": force_integral / window * span,
        "inlet_flow_m3_s": float(v[0, :, :, 0].sum() * area),
        "outlet_flow_m3_s": float(v[0, :, :, -1].sum() * area),
        "pressure_drop_pa": float(
            case["density_kg_m3"] * (solver.q[:, :, 0] - solver.q[:, :, -1]).mean()
        ),
    }
    if solver.heat is not None:
        result["thermal"] = solver.thermal_metrics
    if include_faces:
        result.update(faces=v, kinematic=solver.q, solid=body)
    return result
