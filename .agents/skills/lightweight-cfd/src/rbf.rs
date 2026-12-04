// Geometry-conditioned radial basis decoder of the square's 32 pressure
// influence fields. Evaluate once at device creation, then use the existing
// face-major GPU table for every time step.
use std::f64::consts::PI;
const COEFFS: usize = 82 * 32;

pub fn expanded_decoder() -> Vec<f32> {
    let data = include_bytes!("rbf_decoder.f32");
    let read_f32 = |i: usize| f32::from_le_bytes(data[4 * i..4 * i + 4].try_into().unwrap());
    let weights: Vec<f64> = (0..COEFFS).map(|i| f64::from(read_f32(i))).collect();

    // cos(pi*dy/40) has period 80 and cosh is even. Cache expensive operations.
    let mut table = vec![0.; 224 * 41];
    for a in 0..224 {
        for b in 0..41 {
            table[a * 41 + b] = ((PI * a as f64 / 40.).cosh() - (PI * b as f64 / 40.).cos())
                .max(1e-12)
                .ln();
        }
    }
    let log_strip = |a: i32, b: i32| {
        let j = b.rem_euclid(80);
        table[a.unsigned_abs() as usize * 41 + j.min(80 - j) as usize]
    };
    let mut field = vec![0.; 3840 * 32];
    for y in 0i32..40 {
        for x in 0i32..96 {
            if (19..33).contains(&x) && (14..28).contains(&y) {
                let j = ((y - 14) * 14 + x - 19) as usize;
                for source in 0..32 {
                    field[source * 3840 + (y * 96 + x) as usize] =
                        read_f32(COEFFS + j * 32 + source);
                }
                continue;
            }
            let mut features = [0f64; 82];
            for j in 0..32 {
                let k = (j % 8) as i32;
                let (cx, cy) = match j / 8 {
                    0 => (21, 17 + k),
                    1 => (30, 17 + k),
                    2 => (22 + k, 16),
                    _ => (22 + k, 25),
                };
                let strip = |a| log_strip(a, y - cy) + log_strip(a, y + cy + 1);
                let dx = f64::from(x - cx);
                let dy = f64::from(y - cy);
                features[2 * j] =
                    (strip(x - cx) + strip(x + cx + 1) - strip(192 - x - cx) - strip(193 - x + cx))
                        / (4. * PI);
                features[2 * j + 1] = (dx.powi(4) - 6. * dx * dx * dy * dy + dy.powi(4))
                    / (dx * dx + dy * dy).powi(3);
            }
            let xn = f64::from(x - 96) / 96.;
            let yn = (f64::from(y) - 19.5) / 20.;
            for i in 0..6 {
                for j in 0..3 {
                    features[64 + 3 * i + j] = xn.powi(i as i32) * yn.powi(j as i32);
                }
            }
            let mut response = [0f64; 32];
            for (f, coefficients) in features.iter().zip(weights.chunks_exact(32)) {
                for (v, k) in response.iter_mut().zip(coefficients) {
                    *v += k * f;
                }
            }
            for (source, value) in response.iter().enumerate() {
                field[source * 3840 + (y * 96 + x) as usize] = *value as f32;
            }
        }
    }
    field
}
