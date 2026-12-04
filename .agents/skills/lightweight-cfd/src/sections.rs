//! Signed volume flux through connected fluid openings on the physical x-normal MAC faces.
use crate::{mac_faces::streamwise_faces, ReplayPlan, Solver, Span, NX, NY, NZ};
use serde::Serialize;

#[derive(Default, Serialize)]
struct Opening {
    id: u16,
    face_count: usize,
    area_m2: f64,
    forward_flow_m3_s: f64,
    reverse_flow_m3_s: f64,
    net_flow_m3_s: f64,
    net_mass_flow_kg_s: f64,
    forward_fraction: Option<f64>,
}

#[derive(Serialize)]
struct Section {
    face_x: usize,
    x_m: f64,
    net_flow_m3_s: f64,
    forward_flow_m3_s: f64,
    reverse_flow_m3_s: f64,
    openings: Vec<Opening>,
    // y-fast, then z. A zero marks a closed face.
    opening_ids: Vec<u16>,
}

fn section(x: usize, mask: &[u32], faces: &[f32], h: f64, density: f64) -> Section {
    let (nx, ny, nz) = (NX as usize, NY as usize, NZ as usize);
    let unseen = u16::MAX;
    let mut ids: Vec<u16> = (0..ny * nz)
        .map(|p| {
            let row = p * nx;
            let open = (x == 0 || mask[row + x - 1] == 0) && (x == nx || mask[row + x] == 0);
            if open {
                unseen
            } else {
                0
            }
        })
        .collect();
    let mut openings = Vec::new();
    let mut stack = Vec::new();
    for seed in 0..ids.len() {
        if ids[seed] != unseen {
            continue;
        }
        let id = (openings.len() + 1) as u16;
        let mut opening = Opening {
            id,
            ..Default::default()
        };
        stack.push(seed);
        ids[seed] = id;
        while let Some(p) = stack.pop() {
            let y = p % ny;
            let z = p / ny;
            let flux = f64::from(faces[x + (nx + 1) * p]) * h * h;
            opening.face_count += 1;
            opening.forward_flow_m3_s += flux.max(0.);
            opening.reverse_flow_m3_s += (-flux).max(0.);
            // Edge neighbours in the section. Only the span direction is periodic.
            let neighbours = [
                y.saturating_sub(1) + ny * z,
                (y + 1).min(ny - 1) + ny * z,
                y + ny * ((z + nz - 1) % nz),
                y + ny * ((z + 1) % nz),
            ];
            for neighbour in neighbours {
                if ids[neighbour] == unseen {
                    ids[neighbour] = id;
                    stack.push(neighbour);
                }
            }
        }
        opening.area_m2 = opening.face_count as f64 * h * h;
        opening.net_flow_m3_s = opening.forward_flow_m3_s - opening.reverse_flow_m3_s;
        opening.net_mass_flow_kg_s = density * opening.net_flow_m3_s;
        openings.push(opening);
    }
    let forward = openings.iter().map(|p| p.forward_flow_m3_s).sum::<f64>();
    let reverse = openings.iter().map(|p| p.reverse_flow_m3_s).sum::<f64>();
    if forward > 0. {
        for p in &mut openings {
            p.forward_fraction = Some(p.forward_flow_m3_s / forward);
        }
    }
    Section {
        face_x: x,
        x_m: x as f64 * h,
        net_flow_m3_s: forward - reverse,
        forward_flow_m3_s: forward,
        reverse_flow_m3_s: reverse,
        openings,
        opening_ids: ids,
    }
}

// Start inspection at the middle of the longest interval with a constant
// opening count of two or more. The slider still exposes every station.
fn suggested_face(sections: &[Section]) -> usize {
    let mut start = 0;
    let mut longest = 0;
    let mut selected = sections.len() / 2;
    while start < sections.len() {
        let count = sections[start].openings.len();
        let mut end = start + 1;
        while end < sections.len() && sections[end].openings.len() == count {
            end += 1;
        }
        if count > 1 && end - start > longest {
            longest = end - start;
            selected = start + (longest - 1) / 2;
        }
        start = end;
    }
    selected
}

#[derive(Serialize)]
struct Profile {
    format: &'static str,
    axis: &'static str,
    sampling: &'static str,
    face_grid_yz: [u32; 2],
    midplane_solid_mask: Vec<u8>,
    suggested_face_x: usize,
    time_s: f64,
    max_abs_net_minus_inlet_m3_s: f64,
    stations: Vec<Section>,
}

#[derive(Serialize)]
struct SectionRun {
    #[serde(flatten)]
    inputs: serde_json::Value,
    device: String,
    accepted_batches_fnv1a64: String,
    streamwise_sections: Profile,
}

impl Solver {
    /// @entry Sample all streamwise sections once from an accepted state.
    pub async fn flow_sections_json(&self, plan: ReplayPlan) -> Result<String, String> {
        if self.case.cell_edges_m.is_some() {
            return Err("section reports currently require a uniform lattice".into());
        }
        let plan = self.checked_snapshot_plan(plan)?;
        let size = self.velocity.size();
        let read = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("section velocity readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.velocity, 0, &read, 0, size);
        self.queue.submit([enc.finish()]);
        let raw = self.download_floats(&read, size).await?;
        let depth = if self.case.span == Span::Full {
            NZ as usize
        } else {
            1
        };
        let faces = streamwise_faces(&raw, &self.case, self.display_inlet, depth);
        if faces.iter().any(|u| !u.is_finite()) {
            return Err("nonfinite streamwise face velocity".into());
        }
        let mask = self.case.volume_mask();
        let sections: Vec<_> = (0..=NX as usize)
            .map(|x| {
                section(
                    x,
                    &mask,
                    &faces,
                    f64::from(self.case.cell_size_m),
                    f64::from(self.case.density_kg_m3),
                )
            })
            .collect();
        let inlet = sections[0].net_flow_m3_s;
        let drift = sections
            .iter()
            .map(|s| (s.net_flow_m3_s - inlet).abs())
            .fold(0., f64::max);
        let mut inputs = serde_json::to_value(&plan).map_err(|e| e.to_string())?;
        inputs["solver_revision"] = crate::solver_revision().into();
        let profile = Profile {
            format: "lightweight-cfd-streamwise-sections-v1",
            axis: "+x",
            sampling: "instantaneous",
            face_grid_yz: [NY, NZ],
            midplane_solid_mask: mask
                .chunks_exact((NX * NY) as usize)
                .nth((NZ / 2) as usize)
                .unwrap()
                .iter()
                .map(|&cell| cell as u8)
                .collect(),
            suggested_face_x: suggested_face(&sections),
            time_s: f64::from(self.step) * f64::from(self.case.time_step_s),
            max_abs_net_minus_inlet_m3_s: drift,
            stations: sections,
        };
        serde_json::to_string(&SectionRun {
            inputs,
            device: self.device_description(),
            accepted_batches_fnv1a64: format!("{:016x}", self.accepted_batches_hash),
            streamwise_sections: profile,
        })
        .map_err(|e| e.to_string())
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
impl Solver {
    pub async fn export_flow_sections(&self, run: &str) -> Result<String, String> {
        self.flow_sections_json(ReplayPlan::parse(run)?).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_seam_face_adjacency_and_reverse_flow_are_resolved() {
        let (nx, ny, nz) = (NX as usize, NY as usize, NZ as usize);
        let mut mask = vec![1; nx * ny * nz];
        let mut faces = vec![0.; (nx + 1) * ny * nz];
        for (y, z, u) in [(2, 0, 2.), (2, nz - 1, -1.), (3, 1, 4.)] {
            for x in [7, 8] {
                mask[x + nx * (y + ny * z)] = 0;
            }
            faces[8 + (nx + 1) * (y + ny * z)] = u;
        }
        // A single wet cell against a solid cell cannot carry a through flux.
        mask[7 + nx * 5] = 0;
        faces[8 + (nx + 1) * 5] = 9.;
        let s = section(8, &mask, &faces, 1., 1.2);
        assert_eq!(s.openings.len(), 2);
        let a = &s.openings[0];
        assert_eq!(
            (
                a.face_count,
                a.forward_flow_m3_s,
                a.reverse_flow_m3_s,
                a.net_flow_m3_s
            ),
            (2, 2., 1., 1.)
        );
        assert_eq!(a.net_mass_flow_kg_s, 1.2);
        assert_eq!(a.forward_fraction, Some(1. / 3.));
        assert_eq!(s.net_flow_m3_s, 5.);
        faces.fill(-1.);
        let reverse = section(8, &mask, &faces, 1., 1.);
        assert!(reverse
            .openings
            .iter()
            .all(|opening| opening.forward_fraction.is_none()));
    }
}
