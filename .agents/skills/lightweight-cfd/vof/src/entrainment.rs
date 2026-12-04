//! Resolved initial gas pockets and a fixed lower-tank gas inventory.
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AirPocket {
    pub center_m: [f32; 3],
    pub radius_m: f32,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entrainment {
    pub air_pockets: Vec<AirPocket>,
    pub monitor_height_m: f32,
}

impl Entrainment {
    pub fn validate(&self, water: [[f32; 3]; 2], size: [f32; 3]) -> Result<(), String> {
        if self.air_pockets.is_empty()
            || !self.monitor_height_m.is_finite()
            || !(0. < self.monitor_height_m && self.monitor_height_m <= water[1][1])
        {
            return Err("gas inventory requires pockets and a positive monitor height within the initial water depth".into());
        }
        if water[0] != [0.; 3]
            || water[1][0] != size[0]
            || water[1][2] != size[2]
            || water[1][1] >= size[1]
        {
            return Err("degas tank requires a level water fill and an air headspace".into());
        }
        for (i, p) in self.air_pockets.iter().enumerate() {
            let r = p.radius_m;
            if !(r.is_finite() && r > 0.)
                || (0..3).any(|a| {
                    !(p.center_m[a] - r >= water[0][a] && p.center_m[a] + r <= water[1][a])
                })
            {
                return Err("air pocket must fit inside the initial water box".into());
            }
            if self.air_pockets[..i].iter().any(|q| {
                (0..3)
                    .map(|a| (q.center_m[a] - p.center_m[a]).powi(2))
                    .sum::<f32>()
                    < (r + q.radius_m).powi(2)
            }) {
                return Err("initial gas spheres overlap".into());
            }
        }
        Ok(())
    }
    pub fn gas_fraction(&self, low: [f32; 3], h: [f32; 3]) -> f32 {
        let mut fraction = 0.;
        for p in &self.air_pockets {
            let d: [f32; 3] = std::array::from_fn(|a| (p.center_m[a] - low[a] - 0.5 * h[a]).abs());
            let min_dist = (0..3)
                .map(|a| (d[a] - 0.5 * h[a]).max(0.).powi(2))
                .sum::<f32>();
            let r2 = p.radius_m * p.radius_m;
            if min_dist >= r2 {
                continue;
            }
            if (0..3).map(|a| (d[a] + 0.5 * h[a]).powi(2)).sum::<f32>() <= r2 {
                return 1.;
            }
            // Subcell quadrature only in cells intersected by the sphere boundary.
            let mut inside = 0;
            for k in 0..6 {
                for j in 0..6 {
                    for i in 0..6 {
                        let d2 = [i, j, k]
                            .iter()
                            .enumerate()
                            .map(|(a, &s)| {
                                let v = low[a] + (s as f32 + 0.5) * h[a] / 6. - p.center_m[a];
                                v * v
                            })
                            .sum::<f32>();
                        if d2 < r2 {
                            inside += 1;
                        }
                    }
                }
            }
            fraction += inside as f32 / 216.;
        }
        fraction
    }
}
