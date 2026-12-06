//! One-way dilute monodisperse Stokes point particles on an accepted CFD replay.
use super::{FlowCase, Inlet, Pressure, ReplayCursor, ReplayPlan, Solver, Span, Wall, NX, NY, NZ};
use serde::{Deserialize, Serialize};
use wgpu::util::DeviceExt;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Seed {
    position_m: [f32; 3],
    velocity_m_s: [f32; 3],
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Cloud {
    diameter_m: f32,
    density_kg_m3: f32,
    gravity_m_s2: [f32; 3],
    sample_interval_steps: u32,
    seeds: Vec<Seed>,
}
impl Cloud {
    fn validate(&self, case: &FlowCase) -> Result<(f32, [f32; 3]), String> {
        if self.seeds.is_empty() || self.seeds.len() > 65536 || self.sample_interval_steps == 0 {
            return Err("provide 1–65536 seeds and a positive sample interval".into());
        }
        let d = self.diameter_m;
        if !(d > 0.
            && d < case.cell_size_m
            && self.density_kg_m3 > 0.
            && self.density_kg_m3.is_finite())
            || !self.gravity_m_s2.iter().all(|x| x.is_finite())
        {
            return Err("point particles require finite positive density and diameter smaller than one cell".into());
        }
        let tau = (f64::from(self.density_kg_m3) * f64::from(d).powi(2)
            / (18. * f64::from(case.density_kg_m3) * f64::from(case.kinematic_viscosity_m2_s)))
            as f32;
        let g = self
            .gravity_m_s2
            .map(|v| v * (1. - case.density_kg_m3 / self.density_kg_m3));
        if !(tau > 0. && tau.is_normal())
            || !g.iter().all(|v| v.is_finite() && (v * tau).is_finite())
        {
            return Err("particle response time or acceleration outside GPU precision".into());
        }
        let mask = case.volume_mask();
        for (i, seed) in self.seeds.iter().enumerate() {
            if !seed.velocity_m_s.iter().all(|v| v.is_finite()) {
                return Err(format!("invalid seed {i} velocity"));
            }
            let mut cell = [0; 3];
            for (a, n) in [NX, NY, NZ].into_iter().enumerate() {
                let x = seed.position_m[a] / case.cell_size_m;
                if !(x > 0. && x < n as f32) {
                    return Err(format!("seed {i} is outside the open domain"));
                }
                cell[a] = x.floor() as u32;
            }
            if mask[(cell[0] + NX * (cell[1] + NY * cell[2])) as usize] != 0 {
                return Err(format!("seed {i} lies in a solid voxel"));
            }
        }
        Ok((tau, g))
    }
}

pub(super) struct Particles {
    state: wgpu::Buffer,
    saved: wgpu::Buffer,
    read: wgpu::Buffer,
    bind: wgpu::BindGroup,
    pipeline: wgpu::ComputePipeline,
    count: u32,
}
impl Particles {
    async fn new(s: &Solver, c: &Cloud, tau: f32, g: [f32; 3]) -> Result<Self, String> {
        let case = &s.case;
        let depth = if case.span == Span::Full { NZ } else { 1 };
        let shader = format!(
            "const H:f32={dx:e}; const DT:f32={dt:e}; const DEPTH:i32={depth};
             const PRESSURE_PORTS:bool={ports};const VOLUME:bool={volume}; const PARABOLIC:bool={parabolic}; const NO_SLIP:bool={no_slip};
             const NU:f32={nu:e}; const DIAMETER:f32={diameter:e}; const TAU:f32={tau:e};
             const ACCEL=vec3f({gx:e},{gy:e},{gz:e}); const MASK_SIZE:u32={mask_size}u;
             const nx={NX}; const ny={NY}; const nz={NZ};
             {kernel}",
            dx = case.cell_size_m, dt = case.time_step_s, volume = case.is_volumetric(),
            ports=case.inlet==Inlet::Pressure,parabolic = case.inlet == Inlet::Parabolic, no_slip = case.wall == Wall::NoSlip,
            nu = case.kinematic_viscosity_m2_s, diameter = c.diameter_m,
            gx = g[0], gy = g[1], gz = g[2], mask_size = s.mask_buffer.size()/16,
            kernel = include_str!("particles.wgsl"),
        );
        let errors = s.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = s.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dispersed phase"),
            source: wgpu::ShaderSource::Wgsl(shader.into()),
        });
        let pipeline = s
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Stokes transport"),
                layout: None,
                module: &module,
                entry_point: Some("transport"),
                compilation_options: Default::default(),
                cache: None,
            });
        if let Some(e) = errors.pop().await {
            return Err(e.to_string());
        }
        let mut initial = Vec::with_capacity(c.seeds.len() * 8);
        for (i, seed) in c.seeds.iter().enumerate() {
            let [vx, vy, vz] = seed.velocity_m_s.map(f64::from);
            let re = vx.hypot(vy).hypot(vz) * f64::from(c.diameter_m)
                / f64::from(case.kinematic_viscosity_m2_s);
            if !case.has_initial_velocity() && re > 1. {
                return Err(format!(
                    "seed {i}: Stokes regime exceeded at release (Re_p = {re})"
                ));
            }
            initial.extend(seed.position_m);
            initial.push(if case.has_initial_velocity() { -1. } else { 0. });
            initial.extend(seed.velocity_m_s);
            initial.push(re as f32);
        }
        let errors = s.device.push_error_scope(wgpu::ErrorFilter::Validation);
        use wgpu::BufferUsages as U;
        let state = s
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("particle state"),
                contents: bytemuck::cast_slice(&initial),
                usage: U::STORAGE | U::COPY_SRC | U::COPY_DST,
            });
        let alloc = |label, usage| {
            s.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: state.size(),
                usage,
                mapped_at_creation: false,
            })
        };
        let saved = alloc("particle checkpoint", U::COPY_DST | U::COPY_SRC);
        let read = alloc("particle snapshot", U::COPY_DST | U::MAP_READ);
        let entries: Vec<_> = [&state, &s.velocity, &s.params, &s.mask_buffer]
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bind = s.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        if let Some(e) = errors.pop().await {
            return Err(e.to_string());
        }
        let particles = Self {
            state,
            saved,
            read,
            bind,
            pipeline,
            count: c.seeds.len() as u32,
        };
        if case.has_initial_velocity() {
            let mut enc = s.device.create_command_encoder(&Default::default());
            particles.step(&mut enc);
            s.queue.submit([enc.finish()]);
        }
        Ok(particles)
    }
    pub(super) fn step(&self, enc: &mut wgpu::CommandEncoder) {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.dispatch_workgroups(self.count.div_ceil(64), 1, 1);
    }
    pub(super) fn checkpoint(&self, enc: &mut wgpu::CommandEncoder, restore: bool) {
        let (a, b) = if restore {
            (&self.saved, &self.state)
        } else {
            (&self.state, &self.saved)
        };
        enc.copy_buffer_to_buffer(a, 0, b, 0, a.size());
    }
    async fn snapshot(&self, s: &Solver) -> Result<Vec<[f32; 8]>, String> {
        let mut e = s.device.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(&self.state, 0, &self.read, 0, self.state.size());
        s.queue.submit([e.finish()]);
        let values = s.download_floats(&self.read, self.read.size()).await?;
        let mut rows = Vec::with_capacity(self.count as usize);
        for (i, row) in values.chunks_exact(8).enumerate() {
            if !row.iter().all(|v| v.is_finite()) || row[3] >= 4. {
                return Err(format!(
                    "particle {i}: {} (peak relative Reynolds {})",
                    if row[3] == 4. {
                        "Stokes regime exceeded (Re_p > 1)"
                    } else {
                        "nonfinite transport or substep budget exhausted"
                    },
                    row[7]
                ));
            }
            rows.push(row.try_into().unwrap());
        }
        Ok(rows)
    }
}

#[derive(Serialize)]
struct Snapshot {
    step: u32,
    particles: Vec<[f32; 8]>,
}
#[derive(Serialize)]
struct Report<'a> {
    format: &'static str,
    solver_revision: String,
    device: String,
    carrier_run: &'a ReplayPlan,
    cloud: Cloud,
    response_time_s: f32,
    grid: [u32; 3],
    // x-fast cells occupied by a solid at any depth, for the XY projection.
    projected_solid_cells: Vec<usize>,
    columns: [&'static str; 8],
    status_labels: [&'static str; 4],
    counts: [usize; 4],
    snapshots: Vec<Snapshot>,
}
/// @entry Replay original carrier batches and sample equal-weight particle trajectories.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen::prelude::wasm_bindgen)]
pub async fn dispersed_run_json(run: &str, cloud: &str) -> Result<String, String> {
    let plan = ReplayPlan::parse(run)?;
    let cloud: Cloud = serde_json::from_str(cloud).map_err(|e| e.to_string())?;
    if plan.case().cell_edges_m.is_some() {
        return Err("dispersed-phase tracking currently require a uniform lattice".into());
    }
    let (tau, g) = cloud.validate(plan.case())?;
    let requested = 2 + u64::from(plan.steps() / cloud.sample_interval_steps);
    if requested * cloud.seeds.len() as u64 > 1_000_000 {
        return Err("trajectory report exceeds one million particle samples; increase sample_interval_steps".into());
    }
    let mut s = Solver::from_case(plan.case()).await?;
    s.particles = Some(Particles::new(&s, &cloud, tau, g).await?);
    let mut samples = vec![Snapshot {
        step: 0,
        particles: s.particles.as_ref().unwrap().snapshot(&s).await?,
    }];
    let mut cursor = ReplayCursor::new(plan);
    let mut step = 0;
    loop {
        let count = cursor.next_count();
        if count == 0 {
            break;
        }
        let mode = cursor.pressure();
        s.select_rbf(mode == Pressure::Rbf)?;
        s.advance_batch(cursor.speed(), 4, mode != Pressure::Baseline, count)
            .await?;
        step += count;
        if step == cursor.plan().steps()
            || step - samples.last().unwrap().step >= cloud.sample_interval_steps
        {
            let particles = s
                .particles
                .as_ref()
                .unwrap()
                .snapshot(&s)
                .await
                .map_err(|e| format!("snapshot at step {step}: {e}"))?;
            samples.push(Snapshot { step, particles });
        }
    }
    let mut counts = [0; 4];
    for p in &samples.last().unwrap().particles {
        counts[p[3] as usize] += 1;
    }
    let plane_size = (NX * NY) as usize;
    let mask = cursor.plan().case().volume_mask();
    let projected_solid_cells = (0..plane_size)
        .filter(|&i| mask.chunks_exact(plane_size).any(|plane| plane[i] != 0))
        .collect();
    serde_json::to_string(&Report {
        format: "lightweight-cfd-stokes-cloud-v1",
        solver_revision: crate::solver_revision(),
        device: s.device_description(),
        carrier_run: cursor.plan(),
        cloud,
        response_time_s: tau,
        grid: [NX, NY, NZ],
        projected_solid_cells,
        columns: [
            "x_m",
            "y_m",
            "z_m",
            "status",
            "vx_m_s",
            "vy_m_s",
            "vz_m_s",
            "peak_relative_re",
        ],
        status_labels: ["suspended", "outlet", "deposited", "upstream_exit"],
        counts,
        snapshots: samples,
    })
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_span_samples_all_staggered_components_at_the_particle() {
        pollster::block_on(async {
            let case = FlowCase {
                geometry: crate::Geometry::Empty,
                span: Span::Full,
                ..Default::default()
            };
            let solver = Solver::from_case(&case).await.unwrap();
            let pos = [0.3132, 0.1426, 0.0581];
            let cloud = Cloud {
                diameter_m: 0.0002,
                density_kg_m3: 2000.,
                gravity_m_s2: [0.; 3],
                sample_interval_steps: 1,
                seeds: vec![Seed {
                    position_m: pos,
                    velocity_m_s: [0.; 3],
                }],
            };
            let (tau, g) = cloud.validate(&case).unwrap();
            let tracker = Particles::new(&solver, &cloud, tau, g).await.unwrap();
            let field = |[x, y, z]: [f32; 3]| [x - y + z, 0.5 * x + y - z, -x + y + 2. * z];
            let mut faces = Vec::new();
            for k in 0..NZ {
                for j in 0..NY {
                    for i in 0..NX {
                        let center = [i, j, k].map(|n| (n as f32 + 0.5) * case.cell_size_m);
                        let mut row = [0.; 4];
                        for (axis, component) in row[..3].iter_mut().enumerate() {
                            let mut location = center;
                            location[axis] += 0.5 * case.cell_size_m;
                            *component = field(location)[axis];
                        }
                        faces.push(row);
                    }
                }
            }
            solver
                .queue
                .write_buffer(&solver.velocity, 0, bytemuck::cast_slice(&faces));
            let mut enc = solver.device.create_command_encoder(&Default::default());
            tracker.step(&mut enc);
            solver.queue.submit([enc.finish()]);
            let rows = tracker.snapshot(&solver).await.unwrap();
            let b = -(-case.time_step_s / tau).exp_m1();
            for (axis, u) in field(pos).into_iter().enumerate() {
                assert!((rows[0][4 + axis] - u * b).abs() < 1e-6);
                assert!(
                    (rows[0][axis] - pos[axis] - u * (case.time_step_s - tau * b)).abs() < 1e-6
                );
            }
        });
    }

    #[test]
    fn rejected_carrier_batch_restores_particle_state() {
        pollster::block_on(async {
            let case = FlowCase {
                density_kg_m3: 1e37,
                ..Default::default()
            };
            let cloud = Cloud {
                diameter_m: 0.00032,
                density_kg_m3: case.density_kg_m3,
                gravity_m_s2: [0.; 3],
                sample_interval_steps: 1,
                seeds: vec![Seed {
                    position_m: [0.1, 0.2, 0.04],
                    velocity_m_s: [0.2, 0., 0.],
                }],
            };
            let mut solver = Solver::from_case(&case).await.unwrap();
            let (tau, g) = cloud.validate(&case).unwrap();
            solver.particles = Some(Particles::new(&solver, &cloud, tau, g).await.unwrap());
            solver.step = 60;
            solver.advance_batch(0.0001, 4, true, 1).await.unwrap();
            let before = solver
                .particles
                .as_ref()
                .unwrap()
                .snapshot(&solver)
                .await
                .unwrap();
            solver.advance_batch(1.5, 4, true, 4).await.unwrap_err();
            let restored = solver
                .particles
                .as_ref()
                .unwrap()
                .snapshot(&solver)
                .await
                .unwrap();
            assert_eq!(before, restored);
            solver.advance_batch(0.0001, 4, true, 1).await.unwrap();
            let retry = solver
                .particles
                .as_ref()
                .unwrap()
                .snapshot(&solver)
                .await
                .unwrap();
            assert!(retry[0][0] > restored[0][0]);
        });
    }
}
