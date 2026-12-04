//! Expand learned boundary-to-boundary responses into the GPU tables once.
//! For A = fluid Laplacian, G = A^-1, and B selecting the 32 fluid faces,
//! G B is harmonic away from those faces. Its symmetric trace B^T G B
//! and the known right hand sides determine all its volume entries.
use std::f64::consts::PI;

const X: usize = 96;
const Y: usize = 40;
const FACES: usize = 32;
const CELLS: usize = X * Y;

fn interface(face: usize) -> (usize, usize) {
    let n = face % 8;
    match face / 8 {
        0 => ((17 + n) * X + 21, (17 + n) * X + 22),
        1 => ((17 + n) * X + 30, (17 + n) * X + 29),
        2 => (16 * X + 22 + n, 17 * X + 22 + n),
        _ => (25 * X + 22 + n, 24 * X + 22 + n),
    }
}

fn push_f32(out: &mut Vec<u8>, value: f64) {
    out.extend_from_slice(&(value as f32).to_le_bytes());
}

pub fn append_duct(out: &mut Vec<u8>) -> ([[f64; Y]; Y], [f64; Y]) {
    let mut cy = [[0.; Y]; Y];
    let mut ky = [0.; Y];
    let mut kx = [0.; X];
    for (i, lam) in kx.iter_mut().enumerate() {
        let k = (2 * i + 1) as f64 * PI / (2 * X + 1) as f64;
        *lam = 4. * (k / 2.).sin().powi(2);
        for x in 0..X {
            push_f32(
                out,
                (k * (x as f64 + 0.5)).cos() * (4. / (2 * X + 1) as f64).sqrt(),
            );
        }
    }
    for m in 0..Y {
        let k = m as f64 * PI / Y as f64;
        ky[m] = 4. * (k / 2.).sin().powi(2);
        let norm = (if m == 0 { 1. } else { 2. } / Y as f64).sqrt();
        for (y, basis) in cy[m].iter_mut().enumerate() {
            *basis = (k * (y as f64 + 0.5)).cos() * norm;
            push_f32(out, *basis);
        }
    }
    for ly in ky {
        for lx in kx {
            push_f32(out, -1. / (lx + ly));
        }
    }

    (cy, ky)
}

/// Append cosine bases, inverse eigenvalues and the 32 spatial response fields.
pub fn append(out: &mut Vec<u8>) {
    let packed = include_bytes!("boundary_response.f32");
    let mut trace = [[0.; FACES]; FACES];
    for (i, row) in trace.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            let k = i.max(j);
            let offset = 4 * (k * (k + 1) / 2 + i.min(j));
            *value = f32::from_le_bytes(packed[offset..offset + 4].try_into().unwrap()) as f64;
        }
    }
    let (cy, ky) = append_duct(out);
    let mut response = vec![0.; CELLS * FACES];
    for (m, &ly) in ky.iter().enumerate() {
        // Unit jump at the trained face. Extending the pressure by zero inside
        // the solid adds equal and opposite sources across each blocked face.
        let mut rhs = [[0.; FACES]; X];
        for (face, response_row) in trace.iter().enumerate() {
            let (fluid, solid) = interface(face);
            rhs[fluid % X][face] += cy[m][fluid / X];
            for (source, &coefficient) in response_row.iter().enumerate() {
                rhs[fluid % X][source] -= cy[m][fluid / X] * coefficient;
                rhs[solid % X][source] += cy[m][solid / X] * coefficient;
            }
        }
        // Neumann inlet, zero ghost pressure at the outlet. Cosine transform
        // in y decouples the empty-duct Laplacian into tridiagonal x systems.
        let mut inv = [0.; X];
        inv[0] = 1. / (-1. - ly);
        for x in 1..X {
            inv[x] = 1. / (-2. - ly - inv[x - 1]);
            let previous = rhs[x - 1];
            for (value, prev) in rhs[x].iter_mut().zip(previous) {
                *value -= inv[x - 1] * prev;
            }
        }
        let mut next = [0.; FACES];
        for (row, &factor) in rhs.iter_mut().zip(&inv).rev() {
            for (value, n) in row.iter_mut().zip(&mut next) {
                *value = (*value - *n) * factor;
                *n = *value;
            }
        }
        for (y, &basis) in cy[m].iter().enumerate() {
            for (x, row) in rhs.iter().enumerate() {
                if (17..25).contains(&y) && (22..30).contains(&x) {
                    continue;
                }
                let base = (y * X + x) * FACES;
                for j in 0..FACES {
                    response[base + j] += basis * row[j];
                }
            }
        }
    }
    // Face-major order gives adjacent GPU threads contiguous reads.
    for face in 0..FACES {
        for cell in response.chunks_exact(FACES) {
            push_f32(out, cell[face]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decoded_lift_matches_the_fluid_poisson_equation() {
        let mut table = vec![];
        append(&mut table);
        let floats: Vec<_> = table
            .chunks_exact(4)
            .map(|v| f64::from(f32::from_le_bytes(v.try_into().unwrap())))
            .collect();
        let coef = X * X + Y * Y + CELLS;
        let fluid = |i: usize| !((22..30).contains(&(i % X)) && (17..25).contains(&(i / X)));
        let weight = |i: usize, j: usize| floats[coef + j * CELLS + i];
        for j in 0..FACES {
            let (source, _) = interface(j);
            for i in (0..CELLS).filter(|&i| fluid(i)) {
                let x = i % X;
                let y = i / X;
                let c = weight(i, j);
                let mut laplace = 0.;
                let ns = [
                    (x.checked_sub(1).map(|x| y * X + x)),
                    (x + 1 < X).then_some(i + 1),
                    y.checked_sub(1).map(|y| y * X + x),
                    (y + 1 < Y).then_some(i + X),
                ];
                for n in ns.into_iter().flatten().filter(|&n| fluid(n)) {
                    laplace += weight(n, j) - c;
                }
                if x == X - 1 {
                    laplace -= c;
                }
                assert!(
                    (laplace - if i == source { 1. } else { 0. }).abs() < 1e-5,
                    "cell {i} source {j}"
                );
            }
        }
    }
}
