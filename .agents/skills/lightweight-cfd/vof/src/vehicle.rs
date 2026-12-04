//! Fixed, voxelized hatchback for incoming-water tests on a stationary road.
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Vehicle {
    pub center_z_m: f32,
    /// Longitudinal sections [x, underbody y, roof y, half width], metres.
    pub sections_m: Vec<[f32; 4]>,
    pub axles_x_m: [f32; 2],
    pub track_m: f32,
    pub tire_radius_m: f32,
    pub tire_width_m: f32,
}

impl Vehicle {
    pub fn validate(&self, size: [f32; 3]) -> Result<(), String> {
        let [length, height, width] = size;
        let r = self.tire_radius_m;
        let half_track = self.track_m * 0.5;
        let side_room = self.center_z_m.min(width - self.center_z_m);
        if !self.center_z_m.is_finite()
            || !r.is_finite()
            || !(0. < 2. * r && 2. * r < height)
            || !(self.tire_width_m > 0.
                && self.tire_width_m < self.track_m
                && half_track + self.tire_width_m * 0.5 < side_room)
            || self.sections_m.len() < 2
            || self.sections_m.iter().any(|&[x, lo, hi, half]| {
                !(0. < x
                    && x < length
                    && 0. < lo
                    && lo < hi
                    && hi < height
                    && 0. < half
                    && half < side_room)
            })
            || self.sections_m.windows(2).any(|w| w[0][0] >= w[1][0])
        {
            return Err("invalid vehicle sections, domain clearance or tire dimensions".into());
        }
        let [front, rear] = self.axles_x_m;
        if !(front - r > self.sections_m[0][0]
            && rear + r < self.sections_m.last().unwrap()[0]
            && front + r < rear - r)
        {
            return Err("vehicle axles must fit inside the body length".into());
        }
        Ok(())
    }

    pub fn contains(&self, [x, y, z]: [f32; 3]) -> bool {
        let side = (z - self.center_z_m).abs();
        let r = self.tire_radius_m;
        let axle_distance = (x - self.axles_x_m[0])
            .abs()
            .min((x - self.axles_x_m[1]).abs());
        let radial_sq = axle_distance.powi(2) + (y - r).powi(2);
        let inner_side = 0.5 * (self.track_m - self.tire_width_m);
        if side >= inner_side {
            if radial_sq <= r * r && side <= inner_side + self.tire_width_m {
                return true;
            }
            if radial_sq < (1.22 * r).powi(2) {
                return false;
            }
        }
        let section = self
            .sections_m
            .windows(2)
            .find(|s| s[0][0] <= x && x < s[1][0]);
        let Some(s) = section else {
            return false;
        };
        let t = (x - s[0][0]) / (s[1][0] - s[0][0]);
        let at = |i: usize| s[0][i] + t * (s[1][i] - s[0][i]);
        let (floor, roof, half) = (at(1), at(2), at(3));
        // Sloped cabin sides narrow above the belt line.
        let cabin = ((y - 2.5 * r) / r).clamp(0., 2.);
        y >= floor && y <= roof && side <= half * (1. - 0.12 * cabin)
    }
}
