//! Axis-aligned finite-volume metric and coarse pressure correction.
use crate::{FlowCase, GRID_FACTOR, NX, NY, NZ};

impl FlowCase {
    pub fn width(&self, axis: usize, index: usize) -> f32 {
        self.cell_edges_m
            .as_ref()
            .map_or(self.cell_size_m, |e| e[axis][index + 1] - e[axis][index])
    }
    pub fn domain_size_m(&self) -> [f32; 3] {
        std::array::from_fn(|a| {
            self.cell_edges_m
                .as_ref()
                .map_or([NX, NY, NZ][a] as f32 * self.cell_size_m, |e| {
                    *e[a].last().unwrap()
                })
        })
    }
    pub(crate) fn validate_metric(&self) -> Result<(), String> {
        let Some(edges) = &self.cell_edges_m else {
            return Ok(());
        };
        if !(self.is_volumetric()
            && self.span == crate::Span::Full
            && self.thermal.is_none()
            && self.initial_flow.is_none()
            && self.source_mesh.is_none()
            && self.inlet == crate::Inlet::Uniform
            && self.pressure == crate::Pressure::Learned)
        {
            return Err("rectilinear flow requires a full isothermal voxel mask, uniform inlet and coarse pressure inverse".into());
        }
        for (axis, e) in edges.iter().enumerate() {
            if e.len() != [NX, NY, NZ][axis] as usize + 1
                || e[0] != 0.
                || e.windows(2)
                    .any(|w| !w[1].is_finite() || w[1] - w[0] < self.cell_size_m * (1. - 1e-5))
            {
                return Err(
                    "rectilinear edges must start at zero and increase by at least cell_size_m"
                        .into(),
                );
            }
        }
        Ok(())
    }
}

// R A P on the empty rectangular tunnel. Masked fine sweeps resolve the body.
// R sums cells per coarse tile and averages over span, as in restrict_residual.
pub(crate) fn pressure_table(case: &FlowCase) -> Result<Vec<u8>, String> {
    const N: usize = 60;
    let nx = NX as usize;
    let ny = NY as usize;
    let block = (8 * GRID_FACTOR) as usize;
    let hz = f64::from(case.domain_size_m()[2]) / f64::from(NZ);
    let scale = hz / f64::from(case.cell_size_m);
    let mut basis = vec![[0f64; N]; nx * ny];
    for y in 0..ny {
        for x in 0..nx {
            let u = (x as f64 + 0.5) / block as f64 - 0.5;
            let v = (y as f64 + 0.5) / block as f64 - 0.5;
            let taper = ((nx - x) as f64 / (block as f64 / 2. + 0.5)).min(1.);
            for (i, wx) in [(0, 1. - (u - u.floor())), (1, u - u.floor())] {
                for (j, wy) in [(0, 1. - (v - v.floor())), (1, v - v.floor())] {
                    let k = (u.floor() as i32 + i).clamp(0, 11)
                        + 12 * (v.floor() as i32 + j).clamp(0, 4);
                    basis[x + nx * y][k as usize] += wx * wy * taper;
                }
            }
        }
    }
    let mut m = vec![[0f64; 2 * N]; N];
    for y in 0..ny {
        for x in 0..nx {
            let i = x + nx * y;
            let g = x / block + 12 * (y / block);
            let hx = f64::from(case.width(0, x));
            let hy = f64::from(case.width(1, y));
            for (enabled, j, side, area, dist) in [
                (
                    (x + 1) % block == 0 && x + 1 < nx,
                    i + 1,
                    1,
                    hy,
                    (hx + f64::from(case.width(0, (x + 1).min(nx - 1)))) * 0.5,
                ),
                (
                    (y + 1) % block == 0 && y + 1 < ny,
                    i + nx,
                    12,
                    hx,
                    (hy + f64::from(case.width(1, (y + 1).min(ny - 1)))) * 0.5,
                ),
            ] {
                if enabled {
                    for k in 0..N {
                        let flux = (basis[j][k] - basis[i][k]) * scale * area / dist;
                        m[g][k] += flux;
                        m[g + side][k] -= flux;
                    }
                }
            }
            if x + 1 == nx {
                for k in 0..N {
                    m[g][k] -= basis[i][k] * scale * hy / hx;
                }
            }
        }
    }
    for i in 0..N {
        m[i][N + i] = 1.;
    }
    for k in 0..N {
        let pivot = (k..N)
            .max_by(|&a, &b| m[a][k].abs().total_cmp(&m[b][k].abs()))
            .unwrap();
        m.swap(k, pivot);
        let d = m[k][k];
        if d.abs() < 1e-12 {
            return Err("singular rectilinear coarse pressure operator".into());
        }
        for x in &mut m[k] {
            *x /= d;
        }
        let row = m[k];
        for (j, r) in m.iter_mut().enumerate() {
            if j != k {
                let f = r[k];
                for i in 0..2 * N {
                    r[i] -= f * row[i];
                }
            }
        }
    }
    let mut table: Vec<f32> = m
        .iter()
        .flat_map(|r| r[N..].iter().map(|x| *x as f32))
        .collect();
    for (a, n) in [nx, ny, NZ as usize].into_iter().enumerate() {
        for i in 0..n {
            table.push(case.width(a, i));
        }
    }
    Ok(bytemuck::cast_slice(&table).to_vec())
}
