//! A single reproducible, span-invariant vortex in the initial velocity field.
use crate::{FlowCase, Inlet, Span, NX, NY, NZ};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WakePulse {
    pub center_xy_m: [f32; 2],
    pub radius_m: f32,
    /// Signed maximum tangential speed of the continuous pulse.
    pub peak_speed_m_s: f32,
}

impl WakePulse {
    // @entry Discrete curl of a compact streamfunction on MAC cell corners.
    pub(crate) fn faces(&self, case: &FlowCase) -> Result<Vec<f32>, String> {
        if !case.is_volumetric()
            || case.span != Span::Full
            || case.cell_edges_m.is_some()
            || case.inlet != Inlet::Uniform
            || case.initial_flow.is_some()
            || case.thermal.is_some()
        {
            return Err("wake_pulse requires a uniform isothermal voxel case with a velocity inlet and no other initial field".into());
        }
        let h = f64::from(case.cell_size_m);
        let [cx, cy] = self.center_xy_m.map(f64::from);
        let r = f64::from(self.radius_m);
        let speed = f64::from(self.peak_speed_m_s);
        if !(r >= 2. * h
            && cx - r >= h
            && cy - r >= h
            && cx + r <= (NX - 1) as f64 * h
            && cy + r <= (NY - 1) as f64 * h
            && speed.abs() > 0.
            && speed.abs() * 2. <= f64::from(case.max_inlet_speed()))
        {
            return Err("wake_pulse must fit inside the tunnel, span at least two cell widths in radius, and satisfy the explicit transport limit".into());
        }
        let psi = |i: u32, j: u32| {
            let d2 = ((i as f64 * h - cx) / r).powi(2) + ((j as f64 * h - cy) / r).powi(2);
            // max 6 s (1-s²)² occurs at s = 1/sqrt(5).
            25. * 5_f64.sqrt() / 96. * speed * r * (1. - d2).max(0.).powi(3)
        };
        let mut plane = Vec::with_capacity((NX * NY * 4) as usize);
        for j in 0..NY {
            for i in 0..NX {
                let corner = psi(i + 1, j + 1);
                plane.extend([
                    ((corner - psi(i + 1, j)) / h) as f32,
                    ((psi(i, j + 1) - corner) / h) as f32,
                    0.,
                    0.,
                ]);
            }
        }
        let mask = case.volume_mask();
        let xy = (NX * NY) as usize;
        for (c, &solid) in mask.iter().enumerate() {
            if solid != 0 {
                let i = c % xy;
                if plane[4 * i] != 0.
                    || plane[4 * i + 1] != 0.
                    || (i % NX as usize > 0 && plane[4 * (i - 1)] != 0.)
                    || (i >= NX as usize && plane[4 * (i - NX as usize) + 1] != 0.)
                {
                    return Err("wake_pulse overlaps a solid voxel; move it into the fluid".into());
                }
            }
        }
        Ok(plane.repeat(NZ as usize))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Geometry;

    #[test]
    fn discrete_curl_has_no_mass_source_or_solid_flux() {
        let case = FlowCase {
            geometry: Geometry::VoxelBody {
                solid_runs: vec![[NX * 10 + 10, 1]],
            },
            span: Span::Full,
            ..FlowCase::default()
        };
        let h = case.cell_size_m;
        let pulse = WakePulse {
            center_xy_m: [20. * h, 21. * h],
            radius_m: 4. * h,
            peak_speed_m_s: 0.05,
        };
        let faces = pulse.faces(&case).unwrap();
        let at = |i, j, d: usize| faces[4 * (i + j * NX as usize) + d];
        let mut max_speed = 0f32;
        for j in 1..NY as usize {
            for i in 1..NX as usize {
                let divergence =
                    (at(i, j, 0) - at(i - 1, j, 0) + at(i, j, 1) - at(i, j - 1, 1)) / h;
                assert!(divergence.abs() < 2e-6);
                max_speed = max_speed.max(at(i, j, 0).abs().max(at(i, j, 1).abs()));
            }
        }
        assert!(max_speed > 0.03 && max_speed <= pulse.peak_speed_m_s);
        assert_eq!(at(10, 10, 0), 0.);
        let overlapping = WakePulse {
            center_xy_m: [10. * h, 10. * h],
            ..pulse
        };
        assert!(overlapping.faces(&case).unwrap_err().contains("solid"));
    }
}
