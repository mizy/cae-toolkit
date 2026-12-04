use crate::{FlowCase, Inlet, NX, NY, NZ};

/// Complete x-normal MAC faces in x-fast order, including the prescribed inlet.
pub(super) fn streamwise_faces(raw: &[f32], case: &FlowCase, inlet: f32, depth: usize) -> Vec<f32> {
    let (nx, ny, nz) = (NX as usize, NY as usize, NZ as usize);
    let mut x = Vec::with_capacity((nx + 1) * ny * nz);
    for k in 0..nz {
        for j in 0..ny {
            let eta = (j as f32 + 0.5) / ny as f32;
            x.push(match case.inlet {
                Inlet::Pressure => raw[4 * nx * (j + ny * (k % depth)) + 3],
                Inlet::Uniform => inlet,
                Inlet::Parabolic => 6. * inlet * eta * (1. - eta),
            });
            x.extend((0..nx).map(|i| raw[4 * (i + nx * (j + ny * (k % depth)))]));
        }
    }
    x
}

/// Complete staggered faces including prescribed normals and both periodic endpoints.
pub(super) struct FaceGrid {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub z: Vec<f32>,
}

impl FaceGrid {
    pub(super) fn cell_values(&self, c: usize, case: &FlowCase) -> ([f32; 3], f32) {
        let (nx, ny) = (NX as usize, NY as usize);
        let (i, j, k) = (c % nx, (c / nx) % ny, c / (nx * ny));
        let x = i + (nx + 1) * (j + ny * k);
        let y = i + nx * (j + (ny + 1) * k);
        let center = [
            0.5 * (self.x[x + 1] + self.x[x]),
            0.5 * (self.y[y + nx] + self.y[y]),
            0.5 * (self.z[c + nx * ny] + self.z[c]),
        ];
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
            let previous = (k + nz - 1) % nz;
            for j in 0..ny {
                z.extend((0..nx).map(|i| face(i, j, previous, 2)));
            }
        }
        Self { x, y, z }
    }
}
