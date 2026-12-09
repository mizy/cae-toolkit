use crate::{FlowCase, Inlet, NX, NY, NZ};

/// Complete x-normal MAC faces in x-fast order, including the prescribed inlet.
pub(super) fn streamwise_faces(raw: &[f32], case: &FlowCase, inlet: f32, depth: usize) -> Vec<f32> {
    let (nx, ny, nz) = (NX as usize, NY as usize, NZ as usize);
    let mut x = Vec::with_capacity((nx + 1) * ny * nz);
    for k in 0..nz {
        for j in 0..ny {
            x.push(match (&case.axial_inlet_profile, case.inlet) {
                (Some(profile), _) => inlet * profile[j + ny * k],
                (None, Inlet::Pressure) => raw[4 * nx * (j + ny * (k % depth)) + 3],
                (None, Inlet::Uniform) => inlet,
                (None, Inlet::Parabolic) => case.parabolic_inlet_speed(j, inlet),
            });
            x.extend((0..nx).map(|i| raw[4 * (i + nx * (j + ny * (k % depth)))]));
        }
    }
    x
}

/// Complete staggered faces including physical boundary normals.
pub(super) struct FaceGrid {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub z: Vec<f32>,
}

impl FaceGrid {
    pub(super) fn cell_values(
        &self,
        c: usize,
        case: &FlowCase,
        cut: Option<&crate::cut_geometry::PreparedCutGeometry>,
    ) -> ([f32; 3], f32) {
        let (nx, ny, nz) = (NX as usize, NY as usize, NZ as usize);
        let (i, j, k) = (c % nx, (c / nx) % ny, c / (nx * ny));
        let x = i + (nx + 1) * (j + ny * k);
        let y = i + nx * (j + (ny + 1) * k);
        let center = [
            0.5 * (self.x[x + 1] + self.x[x]),
            0.5 * (self.y[y + nx] + self.y[y]),
            0.5 * (self.z[c + nx * ny] + self.z[c]),
        ];
        if let Some(mesh) = cut {
            let [ax, ay, az, volume] = mesh.packed[c];
            if volume == 0. {
                return (center, 0.);
            }
            let plane = nx * ny;
            let mx = if i == 0 {
                mesh.packed[plane * nz + j + ny * k][0]
            } else {
                mesh.packed[c - 1][0]
            };
            let my = if j == 0 { 0. } else { mesh.packed[c - nx][1] };
            let mz = mesh.packed[(c + plane * (nz - 1)) % (plane * nz)][2];
            let flux_rate = (ax * self.x[x + 1] - mx * self.x[x]) / case.width(0, i)
                + (ay * self.y[y + nx] - my * self.y[y]) / case.width(1, j)
                + (az * self.z[c + plane] - mz * self.z[c]) / case.width(2, k);
            return (center, flux_rate / volume);
        }
        if case.cell_edges_m.is_some() {
            return (
                center,
                (self.x[x + 1] - self.x[x]) / case.width(0, i)
                    + (self.y[y + nx] - self.y[y]) / case.width(1, j)
                    + (self.z[c + nx * ny] - self.z[c]) / case.width(2, k),
            );
        }
        let dx = case.cell_size_m;
        let divergence = (self.x[x + 1] - self.x[x]
            + (self.y[y + nx] - self.y[y])
            + (self.z[c + nx * ny] - self.z[c]))
            / dx;
        (center, divergence)
    }

    pub fn from_gpu(raw: &[f32], case: &FlowCase, inlet: f32, depth: usize) -> Self {
        let (nx, ny, nz) = (NX as usize, NY as usize, NZ as usize);
        let face = |i, j, k: usize, a| raw[4 * (i + nx * (j + ny * (k % depth))) + a];
        let x = streamwise_faces(raw, case, inlet, depth);
        let mut y = Vec::with_capacity(nx * (ny + 1) * nz);
        let mut z = Vec::with_capacity(nx * ny * (nz + 1));
        for k in 0..nz {
            y.extend(std::iter::repeat_n(0., nx));
            for j in 0..ny {
                y.extend((0..nx).map(|i| face(i, j, k, 1)));
            }
        }
        for k in 0..=nz {
            if k == 0 && case.wind_tunnel.is_some() {
                z.extend(std::iter::repeat_n(0., nx * ny));
                continue;
            }
            let previous = (k + nz - 1) % nz;
            for j in 0..ny {
                z.extend((0..nx).map(|i| face(i, j, previous, 2)));
            }
        }
        Self { x, y, z }
    }
}
