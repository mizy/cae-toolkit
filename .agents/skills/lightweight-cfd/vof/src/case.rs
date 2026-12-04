use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
pub enum Physics {
    #[serde(rename = "vof")]
    Vof,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MomentumScheme {
    Upwind,
    #[default]
    MusclMinmod,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TankCase {
    pub physics: Physics,
    pub grid: [u32; 3],
    pub size_m: [f32; 3],
    pub dt_s: f32,
    pub water_density: f32,
    pub air_density: f32,
    pub water_viscosity_pa_s: f32,
    pub air_viscosity_pa_s: f32,
    pub gravity_y: f32,
    pub water_box_m: [[f32; 3]; 2],
    pub obstacle_m: Option<[[f32; 3]; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vehicle: Option<crate::vehicle::Vehicle>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entrainment: Option<crate::entrainment::Entrainment>,
    pub periodic_xz: bool,
    pub initial_velocity: [f32; 3],
    pub max_div_dt: f32,
    #[serde(default)]
    pub momentum_scheme: MomentumScheme,
}

impl TankCase {
    pub fn validate(&self) -> Result<(), String> {
        if self.grid.iter().any(|&n| !(4..=256).contains(&n))
            || self.grid.iter().product::<u32>() > 1_048_576
            || self.size_m.iter().any(|&x| !x.is_finite() || x <= 0.)
        {
            return Err("invalid tank grid or physical dimensions".into());
        }
        if let Some(e) = &self.entrainment {
            e.validate(self.water_box_m, self.size_m)?;
            if self.obstacle_m.is_some() || self.vehicle.is_some() {
                return Err("degas preset expects an unobstructed tank".into());
            }
        }
        if let Some(v) = &self.vehicle {
            v.validate(self.size_m)?;
            if self.obstacle_m.is_some() || self.periodic_xz {
                return Err("vehicle case requires closed road sides and no tank baffle".into());
            }
        }
        if self.periodic_xz && (self.grid[0] % 2 != 0 || self.grid[2] % 2 != 0) {
            return Err("red-black projection requires even periodic dimensions".into());
        }
        for b in std::iter::once(&self.water_box_m).chain(self.obstacle_m.iter()) {
            for a in 0..3 {
                if !(0. <= b[0][a] && b[0][a] < b[1][a] && b[1][a] <= self.size_m[a]) {
                    return Err("box outside tank or empty extent".into());
                }
            }
        }
        if ![self.water_density, self.air_density, self.dt_s]
            .iter()
            .all(|x| x.is_finite() && *x > 0.)
            || ![self.water_viscosity_pa_s, self.air_viscosity_pa_s]
                .iter()
                .all(|x| x.is_finite() && *x >= 0.)
            || !self.gravity_y.is_finite()
            || !(1e-8..=1e-3).contains(&self.max_div_dt)
            || self.initial_velocity.iter().any(|u| !u.is_finite())
            || self.initial_velocity[1] != 0.
            || (!self.periodic_xz && self.initial_velocity != [0.; 3])
            || (self.obstacle_m.is_some() && self.initial_velocity != [0.; 3])
        {
            return Err("unsupported initial velocity, material, time step or tolerance".into());
        }
        let h = self.spacing();
        // An edge can combine the more viscous material with a light face mass.
        let nu = self.water_viscosity_pa_s.max(self.air_viscosity_pa_s)
            / self.water_density.min(self.air_density);
        if 4. * nu * self.dt_s * h.iter().map(|v| 1. / (v * v)).sum::<f32>() > 0.9 {
            return Err("explicit viscous time step too large".into());
        }
        Ok(())
    }
    pub fn spacing(&self) -> [f32; 3] {
        std::array::from_fn(|i| self.size_m[i] / self.grid[i] as f32)
    }
    pub fn count(&self) -> usize {
        self.grid.iter().product::<u32>() as usize
    }
    pub fn initial(&self) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
        let [nx, ny, nz] = self.grid.map(|x| x as usize);
        let h = self.spacing();
        let mut field = vec![[0.; 4]; self.count()];
        let mut meta = vec![[0.; 4]; self.count()];
        for k in 0..nz {
            for i in 0..nx {
                let mut above_density = 0.;
                let mut pressure = 0.;
                for j in (0..ny).rev() {
                    let id = i + nx * (j + ny * k);
                    let low = [i as f32 * h[0], j as f32 * h[1], k as f32 * h[2]];
                    let solid = self.obstacle_m.is_some_and(|b| {
                        (0..3).all(|a| {
                            let v = low[a] + 0.5 * h[a];
                            v >= b[0][a] && v < b[1][a]
                        })
                    }) || self
                        .vehicle
                        .as_ref()
                        .is_some_and(|v| v.contains(std::array::from_fn(|a| low[a] + 0.5 * h[a])));
                    let mut alpha = 1.;
                    for a in 0..3 {
                        alpha *= ((self.water_box_m[1][a].min(low[a] + h[a])
                            - self.water_box_m[0][a].max(low[a]))
                            / h[a])
                            .clamp(0., 1.);
                    }
                    if let Some(e) = &self.entrainment {
                        alpha = (alpha - e.gas_fraction(low, h)).max(0.);
                    }
                    let rho = self.air_density + (self.water_density - self.air_density) * alpha;
                    pressure -= self.gravity_y * h[1] * 0.5 * (above_density + rho);
                    above_density = rho;
                    field[id] = if solid {
                        [0.; 4]
                    } else {
                        let [u, v, w] = self.initial_velocity;
                        [u, v, w, alpha]
                    };
                    meta[id] = [pressure, f32::from(solid), 0., 0.];
                }
            }
        }
        (field, meta)
    }
}
