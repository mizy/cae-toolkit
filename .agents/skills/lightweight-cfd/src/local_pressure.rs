//! A geometry-only Gaussian coarse space for the local MAC pressure potential.
use crate::local_mesh::{LocalMacCase, LocalMesh, EXTERIOR};
use std::collections::VecDeque;

pub(super) const COUNT: usize = 32;
type Entry = (usize, f32);
type Matrix = [[f64; COUNT]; COUNT];

/// @entry Pack the two sparse basis views and the FP64-built coarse inverse for WGSL.
pub(super) fn build(case: &LocalMacCase, mesh: &LocalMesh) -> Result<Vec<u32>, String> {
    let domain = case
        .cell_edges_m
        .each_ref()
        .map(|e| [f64::from(e[0]), f64::from(e[e.len() - 1])]);
    let body = mesh.report.cut.bounds_m;
    let local = std::array::from_fn(|d| {
        let [lo, hi] = domain[d];
        let pad = (hi - lo) * 0.12;
        [(body[0][d] - pad).max(lo), (body[1][d] + pad).min(hi)]
    });
    let mut by_kernel = Vec::with_capacity(COUNT);
    let mut by_cell = vec![Vec::new(); mesh.cells.len()];
    for (bounds, scales) in [(domain, [0.17, 0.30, 0.30]), (local, [0.23, 0.29, 0.29])] {
        let width: [f64; 3] = std::array::from_fn(|d| bounds[d][1] - bounds[d][0]);
        let sigma = std::array::from_fn(|d| width[d] * scales[d]);
        for x in 0..4 {
            for y in 0..2 {
                for z in 0..2 {
                    let fraction = [
                        (x as f64 + 0.5) / 4.,
                        (y as f64 + 0.5) / 2.,
                        (z as f64 + 0.5) / 2.,
                    ];
                    let center = std::array::from_fn(|d| bounds[d][0] + width[d] * fraction[d]);
                    let row = connected_kernel(mesh, center, sigma);
                    for &(cell, weight) in &row {
                        by_cell[cell].push((by_kernel.len(), weight));
                    }
                    by_kernel.push(row);
                }
            }
        }
    }
    let inverse = coarse_inverse(mesh, &by_cell)?;
    let offsets = COUNT + 1 + mesh.cells.len() + 1;
    let mut words = vec![0; offsets];
    words.extend(inverse.iter().flatten().map(|&w| (w as f32).to_bits()));
    for (start, rows) in [(0, &by_kernel), (COUNT + 1, &by_cell)] {
        for (i, row) in rows.iter().enumerate() {
            words[start + i] =
                u32::try_from(words.len()).map_err(|_| "Gaussian table exceeds GPU indexing")?;
            words.extend(
                row.iter()
                    .flat_map(|&(index, weight)| [index as u32, weight.to_bits()]),
            );
        }
        words[start + rows.len()] =
            u32::try_from(words.len()).map_err(|_| "Gaussian table exceeds GPU indexing")?;
    }
    Ok(words)
}

fn connected_kernel(mesh: &LocalMesh, center: [f64; 3], sigma: [f64; 3]) -> Vec<Entry> {
    const RADIUS_SQUARED: f64 = 6.25;
    let distance: Vec<_> = mesh
        .cells
        .iter()
        .map(|cell| {
            (0..3)
                .map(|d| ((f64::from(cell.center_volume[d]) - center[d]) / sigma[d]).powi(2))
                .sum::<f64>()
        })
        .collect();
    let Some((seed, _)) = distance
        .iter()
        .enumerate()
        .filter(|(_, d)| **d < RADIUS_SQUARED)
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
    else {
        return Vec::new();
    };
    let mut pending = VecDeque::from([seed]);
    let mut seen = vec![false; distance.len()];
    seen[seed] = true;
    let mut row = Vec::new();
    let cutoff = (-0.5 * RADIUS_SQUARED).exp();
    while let Some(cell) = pending.pop_front() {
        row.push((cell, ((-0.5 * distance[cell]).exp() - cutoff) as f32));
        let [start, count, ..] = mesh.cells[cell].links;
        for &id in &mesh.links[start as usize..(start + count) as usize] {
            let [a, b, ..] = mesh.faces[id as usize].incidence;
            let neighbor = if a as usize == cell { b } else { a };
            if neighbor == EXTERIOR {
                continue;
            }
            let neighbor = neighbor as usize;
            if !seen[neighbor] && distance[neighbor] < RADIUS_SQUARED {
                seen[neighbor] = true;
                pending.push_back(neighbor);
            }
        }
    }
    row.sort_unstable_by_key(|entry| entry.0);
    row
}

fn coarse_inverse(mesh: &LocalMesh, basis: &[Vec<Entry>]) -> Result<Matrix, String> {
    let mut matrix = [[0.; COUNT]; COUNT];
    // Each open pressure face contributes (area / distance) times the outer
    // product of the basis jump. Inlet velocity is prescribed, outlet potential is zero.
    for face in &mesh.faces {
        let [a, b, ..] = face.incidence;
        if a == EXTERIOR {
            continue;
        }
        let mut jump = [0.; COUNT];
        for &(k, w) in &basis[a as usize] {
            jump[k] = f64::from(w);
        }
        if b != EXTERIOR {
            for &(k, w) in &basis[b as usize] {
                jump[k] -= f64::from(w);
            }
        }
        let conductance = f64::from(face.measure[0] * face.measure[1]);
        for (i, &weight) in jump.iter().enumerate().filter(|(_, w)| **w != 0.) {
            for (j, &other) in jump[..=i].iter().enumerate() {
                matrix[i][j] += conductance * weight * other;
            }
        }
    }
    let scale = (0..COUNT).map(|i| matrix[i][i]).fold(0., f64::max);
    // Cholesky factorization in place. Reject empty or near-dependent kernels.
    for i in 0..COUNT {
        for j in 0..=i {
            let value = matrix[i][j] - (0..j).map(|k| matrix[i][k] * matrix[j][k]).sum::<f64>();
            matrix[i][j] = if i == j {
                if !value.is_finite() || value <= 1e-7 * scale {
                    return Err("Gaussian pressure basis is rank deficient for this mesh".into());
                }
                value.sqrt()
            } else {
                value / matrix[j][j]
            };
        }
    }
    let mut inverse = [[0.; COUNT]; COUNT];
    for column in 0..COUNT {
        let mut x = [0.; COUNT];
        for i in 0..COUNT {
            let rhs = f64::from(u32::from(i == column));
            x[i] = (rhs - (0..i).map(|j| matrix[i][j] * x[j]).sum::<f64>()) / matrix[i][i];
        }
        for i in (0..COUNT).rev() {
            x[i] = (x[i] - (i + 1..COUNT).map(|j| matrix[j][i] * x[j]).sum::<f64>()) / matrix[i][i];
            inverse[i][column] = x[i];
        }
    }
    if inverse.iter().flatten().any(|&w| !(w as f32).is_finite()) {
        return Err("Gaussian pressure inverse exceeds GPU precision range".into());
    }
    Ok(inverse)
}
