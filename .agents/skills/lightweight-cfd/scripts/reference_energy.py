"""FP64 shared-face thermal update driven by an independent 3-D MAC flow."""

import numpy as np


class Energy:
    def __init__(self, case, solid, dx, dt):
        material = case["thermal"]
        self.h, self.dt = dx, dt
        self.scheme = material.get("advection_scheme", "upwind")
        self.muscl = self.scheme in ("muscl_minmod", "muscl_mc")
        self.solid = solid
        self.t0 = material["initial_temperature_k"]
        self.inlet = material["inlet_temperature_k"] - self.t0
        self.theta = np.zeros(solid.shape)
        if material.get("solid_initial_temperature_k") is not None:
            self.theta[solid] = material["solid_initial_temperature_k"] - self.t0
        self.cf = case["density_kg_m3"] * material["fluid_cp_j_kg_k"]
        self.c = np.where(
            solid,
            material["solid_density_kg_m3"] * material["solid_cp_j_kg_k"],
            self.cf,
        )
        self.k = np.where(
            solid,
            material["solid_conductivity_w_m_k"],
            material["fluid_conductivity_w_m_k"],
        )
        self.src = float(material["solid_heat_source_w_m3"]) * solid
        self.walls = [
            material.get("lower_wall_temperature_k"),
            material.get("upper_wall_temperature_k"),
        ]

        self.pcm = material.get("melting")
        self.liquid = None
        if self.pcm:
            ts, tl = self.pcm["solidus_k"], self.pcm["liquidus_k"]
            absolute = self.t0 + self.theta[self.solid]
            self.liquid = (
                np.clip((absolute - ts) / (tl - ts), 0, 1)
                if tl > ts
                else (absolute > ts)
            ).astype(float)
            self.latent_density = (
                material["solid_density_kg_m3"] * self.pcm["latent_heat_j_kg"]
            )
        self.buoyancy = material.get("buoyancy")
        self.face_coefficients = []
        diagonal = np.zeros(solid.shape)
        for k, axis in enumerate([2, 1, 0]):
            if axis == 0 and solid.shape[0] == 1:
                continue
            right = np.roll(self.k, -1, axis=axis)
            conduct = 2 * self.k * right / (self.k + right)
            fluid_face = ~solid & ~np.roll(solid, -1, axis=axis)
            if axis != 0:
                end = [slice(None)] * 3
                end[axis] = -1
                conduct[tuple(end)] = 0.0
                fluid_face[tuple(end)] = False
            diagonal += conduct + np.roll(conduct, 1, axis=axis)
            sign = solid.astype(float) - np.roll(solid, -1, axis=axis)
            self.face_coefficients.append((k, axis, conduct, fluid_face, sign))
        diagonal[:, :, 0] += 2 * self.k[:, :, 0]
        for row, temp in zip([0, -1], self.walls):
            if temp is not None:
                diagonal[:, row, :] += 2 * self.k[:, row, :]
        self.diffusion_rate = diagonal / (self.c * self.h**2)

    def face_acceleration(self):
        """Gravity feedback on positive MAC faces; callers fix blocked face speeds."""
        if self.buoyancy is None:
            return None
        b = self.buoyancy
        offset = self.theta + (self.t0 - b["reference_temperature_k"])
        accel = []
        for axis, g in zip([2, 1, 0], b["gravity_m_s2"]):
            neighbor = np.roll(offset, -1, axis=axis)
            if axis == 2:
                neighbor[:, :, -1] = offset[:, :, -1]
            accel.append(-0.5 * b["expansion_per_k"] * g * (offset + neighbor))
        return np.stack(accel)

    def reconstructed_faces(self, u, inlet_profile):
        """Unsplit half-step states. Arrays here describe each shared positive face once."""
        q = self.theta
        low, high = q.copy(), q.copy()
        number = self.dt * self.diffusion_rate
        slopes, speeds, positive, negative = [], [], [], []
        for k, axis, _, fluid_face, _ in self.face_coefficients:
            previous_fluid = np.roll(fluid_face, 1, axis)
            right = np.where(fluid_face, np.roll(q, -1, axis), q)
            left = np.where(previous_fluid, np.roll(q, 1, axis), q)
            low = np.minimum(low, np.minimum(left, right))
            high = np.maximum(high, np.maximum(left, right))
            dl, dr = q - left, right - q
            magnitude = np.minimum(abs(dl), abs(dr))
            if self.scheme == "muscl_mc":
                magnitude = np.minimum(2 * magnitude, abs(dl + dr) / 2)
            slopes.append(np.where(dl * dr > 0, np.sign(dl) * magnitude, 0.0))
            ur = u[k] * fluid_face
            ul = np.roll(ur, 1, axis)
            positive.append(np.maximum(ur, 0.0) * self.dt / self.h)
            negative.append(np.maximum(-ul, 0.0) * self.dt / self.h)
            if axis == 2:
                ur[:, :, -1] = u[k, :, :, -1]
                ul[:, :, 0] = inlet_profile
            speeds.append((ur + ul) / 2)
            number += (np.maximum(ur, 0.0) + np.maximum(-ul, 0.0)) * self.dt / self.h
        bias = -0.5 * self.dt / self.h * np.sum(np.array(speeds) * slopes, axis=0)
        plus, minus = bias + 0.5 * np.array(slopes), bias - 0.5 * np.array(slopes)
        scale = np.ones_like(q)
        corr = np.sum(positive * plus + negative * minus, axis=0)
        remaining = np.maximum(1.0 - number, 0.0)
        for amount, budget in [
            (np.maximum(plus, minus).max(axis=0), high - q),
            (-np.minimum(plus, minus).min(axis=0), q - low),
            (corr, remaining * (q - low)),
            (-corr, remaining * (high - q)),
        ]:
            scale = np.minimum(
                scale, np.divide(budget, amount, out=np.ones_like(q), where=amount > 0)
            )
        return q + scale * plus, q + scale * minus

    def step(self, u, inlet_profile):
        h, dt = self.h, self.dt
        q = self.theta
        rate = self.src.copy()
        if self.muscl:
            plus, minus = self.reconstructed_faces(u, inlet_profile)
        transfer = 0.0
        outgoing = np.zeros(q.shape)
        for k, axis, face_k, fluid_face, sign in self.face_coefficients:
            right = np.roll(q, -1, axis=axis)
            conductive = face_k * (q - right) / h
            speed = u[k] * fluid_face
            outgoing += np.maximum(speed, 0) + np.roll(
                np.maximum(-speed, 0), 1, axis=axis
            )
            donor = (
                np.where(speed >= 0, plus[k], np.roll(minus[k], -1, axis))
                if self.muscl
                else np.where(speed >= 0, q, right)
            )
            advective = self.cf * speed * donor
            flux = advective + conductive
            rate += (np.roll(flux, 1, axis=axis) - flux) / h
            transfer += np.sum(conductive * sign)
        left = self.k[:, :, 0] * 2 * (self.inlet - q[:, :, 0]) / h
        inlet_faces = np.broadcast_to(inlet_profile, q[:, :, 0].shape)
        enthalpy_in = (
            self.cf * inlet_faces * np.where(inlet_faces >= 0, self.inlet, q[:, :, 0])
        )
        u_out = u[0, :, :, -1]
        enthalpy_out = self.cf * u_out * np.where(u_out >= 0, q[:, :, -1], self.inlet)
        rate[:, :, 0] += (left + enthalpy_in) / h
        rate[:, :, -1] -= enthalpy_out / h
        boundary = left.sum()
        for row, temp in zip([0, -1], self.walls):
            if temp is not None:
                heat = 2 * self.k[:, row, :] * (temp - self.t0 - q[:, row, :]) / h
                rate[:, row, :] += heat / h
                boundary += heat.sum()
        outgoing[:, :, 0] += np.maximum(-inlet_faces, 0.0)
        outgoing[:, :, -1] += np.maximum(u_out, 0.0)
        number = dt * (self.diffusion_rate + outgoing * self.cf / (h * self.c))
        if number.max() > 1.000001:
            raise ArithmeticError(
                f"thermal transport number {number.max():.5f} exceeds one; reduce the time step"
            )
        theta = q + dt * rate / self.c
        latent_power = 0.0
        if self.pcm:
            m = self.pcm
            ts = m["solidus_k"] - self.t0
            tl = m["liquidus_k"] - self.t0
            c = self.c[self.solid]
            # Specific enthalpy-temperature diagram, constructed per material voxel.
            H = (
                c * q[self.solid]
                + self.latent_density * self.liquid
                + dt * rate[self.solid]
            )
            low = c * ts
            high = c * tl + self.latent_density
            liquid = np.clip((H - low) / (high - low), 0.0, 1.0)
            theta[self.solid] = (H - self.latent_density * liquid) / c
            latent_power = self.latent_density * (liquid - self.liquid) / dt
            self.liquid = liquid
        if not np.isfinite(theta).all() or self.t0 + theta.min() <= 0:
            raise ArithmeticError("unstable energy reference")
        self.theta = theta
        outward = np.maximum(u_out, 0)
        bulk = (
            (outward * theta[:, :, -1]).sum() / outward.sum()
            if outward.sum() > 0
            else theta[:, :, -1].mean()
        )
        area = h / self.solid.shape[0]  # face area per unit span
        cell_weight = h * area
        storage = self.c * (theta - q) / dt
        storage[self.solid] += latent_power
        generated = self.src.sum() * cell_weight
        inward = boundary * area
        exported = np.sum(enthalpy_out - enthalpy_in) * area
        return {
            **(
                {
                    "liquid_fraction_mean": self.liquid.mean(),
                    "latent_storage_rate_w_per_m": latent_power.sum() * cell_weight,
                }
                if self.pcm
                else {}
            ),
            "temperature_min_k": self.t0 + theta.min(),
            "temperature_max_k": self.t0 + theta.max(),
            "outlet_bulk_temperature_k": self.t0 + bulk,
            "solid_source_w_per_m": generated,
            "boundary_conduction_in_w_per_m": inward,
            "advection_net_out_w_per_m": exported,
            "storage_rate_w_per_m": storage.sum() * cell_weight,
            "balance_error_w_per_m": storage.sum() * cell_weight
            - generated
            - inward
            + exported,
            "solid_to_fluid_w_per_m": transfer * area,
            "solid_storage_rate_w_per_m": storage[self.solid].sum() * cell_weight,
        }
