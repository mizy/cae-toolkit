//! Geometry-dependent Neumann correction for an extruded voxel obstacle.
//! A duct spectral solution has a pressure mismatch on each blocked link.
//! Superposition of the masked Green responses cancels those mismatches.
use super::{NX, NY};
const X: usize = NX as usize;
const Y: usize = NY as usize;
const CELLS: usize = X * Y;
// Limits host preprocessing and the uploaded f32 spatial table to 1.875 MiB.
const MAX_LINKS: usize = 128;

pub fn links(mask: &[u32]) -> Vec<(usize, usize)> {
    let mut links = Vec::new();
    for (s, &solid) in mask.iter().enumerate() {
        if solid == 0 {
            continue;
        }
        // Validated obstacles have one fluid-cell clearance at all exterior patches.
        for f in [s - 1, s + 1, s - X, s + X] {
            if mask[f] == 0 {
                links.push((f, s));
                if links.len() > MAX_LINKS {
                    return Vec::new();
                }
            }
        }
    }
    links
}

/// Unit-grid Green responses depend on the raster and pressure boundary stencil.
struct CachedResponse {
    mask: Vec<u32>,
    bytes: Vec<u8>,
}
thread_local! {
    static LAST:std::cell::RefCell<Option<CachedResponse>>=const {std::cell::RefCell::new(None)};
}
pub struct Pending {
    pub offset: u64,
    pub mask: Vec<u32>,
    pub links: Vec<(usize, usize)>,
}
impl Pending {
    pub fn upload(self, queue: &wgpu::Queue, dest: &wgpu::Buffer) {
        LAST.with(|state| {
            let mut cache = state.borrow_mut();
            if let Some(hit) = cache.as_ref().filter(|hit| hit.mask == self.mask) {
                queue.write_buffer(dest, self.offset, &hit.bytes);
                return;
            }
            let mut bytes = Vec::with_capacity(self.links.len() * (CELLS + 2) * 4);
            append(&mut bytes, &self.mask, &self.links);
            queue.write_buffer(dest, self.offset, &bytes);
            *cache = Some(CachedResponse {
                mask: self.mask,
                bytes,
            });
        });
    }
}
fn band_index(i: usize) -> usize {
    (i % X) * Y + i / X
}

/// Cholesky of the discrete negative fluid Laplacian in x-major order. Its
/// half-bandwidth is Y. Solid rows are isolated identities. At the outlet a
/// Dirichlet ghost contributes +1 to the diagonal. Other exterior links have
/// zero normal pressure gradient.
fn factor(mask: &[u32]) -> Vec<[f64; Y + 1]> {
    let mut lower = vec![[0.; Y + 1]; CELLS];
    for row in 0..CELLS {
        let x = row / Y;
        let y = row % Y;
        let i = y * X + x;
        if mask[i] != 0 {
            lower[row][0] = 1.;
            continue;
        }
        let mut diagonal = if x == X - 1 { 1. } else { 0. };
        if y > 0 && mask[i - X] == 0 {
            diagonal += 1.;
            lower[row][1] = -1.;
        }
        if x > 0 && mask[i - 1] == 0 {
            diagonal += 1.;
            lower[row][Y] = -1.;
        }
        if y + 1 < Y && mask[i + X] == 0 {
            diagonal += 1.;
        }
        if x + 1 < X && mask[i + 1] == 0 {
            diagonal += 1.;
        }
        let begin = row.saturating_sub(Y);
        for col in begin..row {
            let mut v = lower[row][row - col];
            for j in begin..col {
                v -= lower[row][row - j] * lower[col][col - j];
            }
            v *= lower[col][0];
            lower[row][row - col] = v;
            diagonal -= v * v;
        }
        lower[row][0] = 1. / f64::sqrt(diagonal);
    }
    lower
}

/// Append one field of A^-1 e_fluid per boundary link, followed by (fluid,
/// solid) cell indices. A is the negative-semidefinite sign convention used
/// by the pressure shader, with the outlet pressure fixed.
pub fn append(out: &mut Vec<u8>, mask: &[u32], links: &[(usize, usize)]) {
    let lower = factor(mask);
    let mut rhs = vec![0.; CELLS];
    for &(fluid, _) in links {
        rhs.fill(0.);
        rhs[band_index(fluid)] = -1.;
        for i in 0..CELLS {
            let mut value = rhs[i];
            for d in 1..=i.min(Y) {
                value -= lower[i][d] * rhs[i - d];
            }
            rhs[i] = value * lower[i][0];
        }
        for i in (0..CELLS).rev() {
            let mut value = rhs[i];
            for d in 1..=(CELLS - 1 - i).min(Y) {
                value -= lower[i + d][d] * rhs[i + d];
            }
            rhs[i] = value * lower[i][0];
        }
        for i in 0..CELLS {
            out.extend_from_slice(&(rhs[band_index(i)] as f32).to_le_bytes());
        }
    }
    for &(f, s) in links {
        out.extend_from_slice(&(f as f32).to_le_bytes());
        out.extend_from_slice(&(s as f32).to_le_bytes());
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn raster_interface_green_fields_have_unit_fluid_sources() {
        let mut mask = vec![0; CELLS];
        // Concave shape, multiple links sharing a fluid cell.
        for y in 12..21 {
            for x in 15..23 {
                if x < 18 || y < 15 {
                    mask[y * X + x] = 1;
                }
            }
        }
        let links = links(&mask);
        let mut bytes = vec![];
        append(&mut bytes, &mask, &links);
        let fields = bytes
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()) as f64)
            .collect::<Vec<_>>();
        for (j, &(source, _)) in links.iter().enumerate() {
            let p = &fields[j * CELLS..(j + 1) * CELLS];
            for i in (0..CELLS).filter(|&i| mask[i] == 0) {
                let (x, y) = (i % X, i / X);
                let mut lap = if x == X - 1 { -p[i] } else { 0. };
                for n in [
                    i.checked_sub(X),
                    (y + 1 < Y).then_some(i + X),
                    (x > 0).then(|| i - 1),
                    (x + 1 < X).then_some(i + 1),
                ]
                .into_iter()
                .flatten()
                {
                    if mask[n] == 0 {
                        lap += p[n] - p[i];
                    }
                }
                let target = if i == source { 1. } else { 0. };
                assert!(
                    (lap - target).abs() < 3e-6,
                    "link {j}, cell {i}, laplacian {lap:e}"
                );
            }
        }
    }
}
