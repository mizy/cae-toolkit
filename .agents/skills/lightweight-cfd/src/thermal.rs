//! Optional conservative energy transport and fixed-region latent heat on the flow grid.
use super::{FlowCase, Inlet, ThermalCase, NX, NY};
use wgpu::{util::DeviceExt, BufferUsages as U};

pub(super) const METRICS: usize = 12;
pub(super) const EXTRA: usize = METRICS + 1;
pub(super) const LIMIT: f32 = 1.000001;

pub(super) struct Thermal {
    pub(super) current: wgpu::Buffer,
    candidate: wgpu::Buffer,
    checkpoint: wgpu::Buffer,
    pub slice: wgpu::Buffer,
    metrics: wgpu::Buffer,
    bind: wgpu::BindGroup,
    reconstruct: Option<wgpu::ComputePipeline>,
    transport: wgpu::ComputePipeline,
    buoyancy: Option<wgpu::ComputePipeline>,
    reduce: wgpu::ComputePipeline,
    display: wgpu::ComputePipeline,
    depth: u32,
}

impl Thermal {
    pub(super) fn new(
        device: &wgpu::Device,
        case: &FlowCase,
        t: &ThermalCase,
        depth: u32,
        velocity_fields: [&wgpu::Buffer; 2],
        flow_params: &wgpu::Buffer,
        mask_and_cells: (&wgpu::Buffer, &[u32]),
    ) -> Self {
        let (mask, cells) = mask_and_cells;
        let [velocity, predictor] = velocity_fields;
        let fluid_c = case.density_kg_m3 as f64 * t.fluid_cp_j_kg_k as f64;
        let solid_c = t.solid_density_kg_m3 as f64 * t.solid_cp_j_kg_k as f64;
        let kf = t.fluid_conductivity_w_m_k;
        let ks = t.solid_conductivity_w_m_k;
        let ki = 2. / (1. / f64::from(kf) + 1. / f64::from(ks));
        let zero = t.initial_temperature_k;
        let low = t.lower_wall_temperature_k;
        let high = t.upper_wall_temperature_k;
        let mut defs=format!("const PRESSURE_PORTS:bool={};const DEPTH:i32={depth};const MASK_VECS:u32={}u;const VOLUMETRIC:bool={};const PARABOLIC:bool={};const LOWER_FIXED:bool={};const UPPER_FIXED:bool={};\n",
            case.inlet==Inlet::Pressure,mask.size()/16,case.is_volumetric(),case.inlet==Inlet::Parabolic,low.is_some(),high.is_some());
        for (key, value) in [
            ("CF", fluid_c),
            ("CS", solid_c),
            ("KF", kf as f64),
            ("KS", ks as f64),
            ("K_INTERFACE", ki),
            ("DX", case.cell_size_m as f64),
            ("DT", case.time_step_s as f64),
            ("T0", zero as f64),
            ("TIN", f64::from(t.inlet_temperature_k - zero)),
            ("TLOW", f64::from(low.unwrap_or(zero) - zero)),
            ("THIGH", f64::from(high.unwrap_or(zero) - zero)),
            ("S", f64::from(t.solid_heat_source_w_m3)),
        ] {
            defs += &format!("const {key}:f32={value:e};\n");
        }
        let (beta, reference, g) = t.buoyancy.as_ref().map_or((0., zero, [0.; 3]), |b| {
            (b.expansion_per_k, b.reference_temperature_k, b.gravity_m_s2)
        });
        defs+=&format!("const BUOYANT:bool={};const BETA:f32={beta:e};const BASE_OFFSET:f32={:e};const GRAVITY=vec3f({:e},{:e},{:e});\n",
            t.buoyancy.is_some(),zero-reference,g[0],g[1],g[2]);
        let (ts, interval, latent, f0) = t.melting.as_ref().map_or((zero, 0., 1., 0.), |m| {
            (
                m.solidus_k,
                m.liquidus_k - m.solidus_k,
                m.latent_heat_j_kg / t.solid_cp_j_kg_k,
                m.initial_fraction(t.solid_initial_temperature_k.unwrap_or(zero)),
            )
        });
        let occupied = cells
            .iter()
            .cycle()
            .take((NX * NY * depth) as usize)
            .filter(|&&v| v != 0)
            .count()
            .max(1);
        defs+=&format!("const PCM:bool={};const TS:f32={:e};const INTERVAL:f32={interval:e};const LATENT_EQ:f32={latent:e};const F0:f32={f0:e};const PCM_COUNT:f32={occupied}.0;\n",t.melting.is_some(),ts-zero);
        let muscl = t.advection_scheme != super::ThermalAdvection::Upwind;
        let mc = t.advection_scheme == super::ThermalAdvection::MusclMc;
        defs += &format!("const MUSCL:bool={muscl}; const MC_LIMITER:bool={mc};\n");
        defs.push_str(include_str!("thermal.wgsl"));
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cell energy transport"),
            source: wgpu::ShaderSource::Wgsl(defs.into()),
        });
        let bytes = u64::from(NX * NY * depth) * 4;
        let slice_bytes = u64::from(NX * NY) * 4 * if t.melting.is_some() { 2 } else { 1 };
        let alloc = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let io = U::COPY_SRC | U::COPY_DST;
        let solid_initial = t.solid_initial_temperature_k.unwrap_or(zero);
        let current = if solid_initial != zero {
            let initial: Vec<f32> = cells
                .iter()
                .cycle()
                .take((bytes / 4) as usize)
                .map(|&solid| if solid != 0 { solid_initial - zero } else { 0. })
                .collect();
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("initial fluid and solid relative temperature"),
                contents: bytemuck::cast_slice(&initial),
                usage: U::STORAGE | io,
            })
        } else {
            alloc("accepted relative temperature", bytes, U::STORAGE | io)
        };
        let candidate = alloc(
            "trial relative temperature",
            bytes,
            U::STORAGE | U::COPY_SRC,
        );
        let checkpoint = alloc("thermal recovery point", bytes + slice_bytes, io);
        let slice = alloc("temperature slice (K)", slice_bytes, U::STORAGE | io);
        let partial = alloc(
            "thermal balance reductions",
            64 * u64::from(120 * depth),
            U::STORAGE,
        );
        let metrics = alloc(
            "thermal output and stability number",
            4 * EXTRA as u64,
            U::COPY_SRC | U::STORAGE,
        );
        let slopes = alloc(
            "thermal slopes and half-step predictor",
            if muscl { 4 * bytes } else { 16 },
            U::STORAGE,
        );
        let mut buffers = vec![
            &current,
            &candidate,
            velocity,
            flow_params,
            mask,
            &slice,
            &partial,
            &metrics,
            &slopes,
        ];
        if t.buoyancy.is_some() {
            buffers.push(predictor);
        }
        let entries: Vec<_> = (0..buffers.len() as u32)
            .map(|i| wgpu::BindGroupLayoutEntry {
                binding: i,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if i == 3 || i == 4 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage {
                            read_only: i == 0 || i == 2,
                        }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("thermal"),
            entries: &entries,
        });
        let bl: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("thermal"),
            layout: &layout,
            entries: &bl,
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let compile = |name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                module: &module,
                layout: Some(&pl),
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            current,
            candidate,
            checkpoint,
            slice,
            metrics,
            bind,
            reconstruct: muscl.then(|| compile("reconstruct")),
            transport: compile("transport"),
            buoyancy: t.buoyancy.as_ref().map(|_| compile("buoyant_predictor")),
            reduce: compile("summarize_heat"),
            display: compile("display_heat"),
            depth,
        }
    }
    pub(super) fn apply_buoyancy(&self, p: &mut wgpu::ComputePass, flow_bind: &wgpu::BindGroup) {
        if let Some(pipe) = &self.buoyancy {
            p.set_bind_group(0, &self.bind, &[]);
            p.set_pipeline(pipe);
            p.dispatch_workgroups(NX / 8, NY / 4, self.depth);
            p.set_bind_group(0, flow_bind, &[]);
        }
    }
    pub(super) fn trial(
        &self,
        enc: &mut wgpu::CommandEncoder,
        read: &wgpu::Buffer,
        offset: u64,
        advecting: bool,
    ) {
        let mut p = enc.begin_compute_pass(&Default::default());
        p.set_bind_group(0, &self.bind, &[]);
        if let Some(pipe) = self.reconstruct.as_ref().filter(|_| advecting) {
            p.set_pipeline(pipe);
            p.dispatch_workgroups(NX / 8, NY / 4, self.depth);
        }
        p.set_pipeline(&self.transport);
        p.dispatch_workgroups(NX / 8, NY / 4, self.depth);
        p.set_pipeline(&self.reduce);
        p.dispatch_workgroups(1, 1, 1);
        drop(p);
        enc.copy_buffer_to_buffer(&self.metrics, 0, read, offset, 4 * EXTRA as u64);
    }
    pub(super) fn commit(&self, enc: &mut wgpu::CommandEncoder) {
        enc.copy_buffer_to_buffer(&self.candidate, 0, &self.current, 0, self.current.size());
    }
    pub(super) fn display(&self, enc: &mut wgpu::CommandEncoder) {
        let mut p = enc.begin_compute_pass(&Default::default());
        p.set_bind_group(0, &self.bind, &[]);
        p.set_pipeline(&self.display);
        p.dispatch_workgroups(NX / 8, NY / 4, 1);
    }
    pub(super) fn save_or_restore(&self, enc: &mut wgpu::CommandEncoder, restore: bool) {
        let mut offset = 0;
        for b in [&self.current, &self.slice] {
            if restore {
                enc.copy_buffer_to_buffer(&self.checkpoint, offset, b, 0, b.size());
            } else {
                enc.copy_buffer_to_buffer(b, 0, &self.checkpoint, offset, b.size());
            }
            offset += b.size();
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::{Geometry, Solver};
    fn config(source: f32) -> FlowCase {
        FlowCase {
            thermal: Some(ThermalCase {
                advection_scheme: crate::ThermalAdvection::MusclMinmod,
                melting: None,
                buoyancy: None,
                initial_temperature_k: 300.,
                solid_initial_temperature_k: None,
                inlet_temperature_k: 300.,
                fluid_cp_j_kg_k: 1.,
                fluid_conductivity_w_m_k: 0.0001,
                solid_density_kg_m3: 1.,
                solid_cp_j_kg_k: 1.,
                solid_conductivity_w_m_k: 0.0001,
                solid_heat_source_w_m3: source,
                lower_wall_temperature_k: None,
                upper_wall_temperature_k: None,
            }),
            ..Default::default()
        }
    }

    async fn snapshot(solver: &Solver) -> Vec<f32> {
        let thermal = solver.thermal.as_ref().unwrap();
        let size = thermal.current.size() + thermal.slice.size();
        let read = solver.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: U::COPY_DST | U::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = solver.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&thermal.current, 0, &read, 0, thermal.current.size());
        enc.copy_buffer_to_buffer(
            &thermal.slice,
            0,
            &read,
            thermal.current.size(),
            thermal.slice.size(),
        );
        solver.queue.submit([enc.finish()]);
        solver.download_floats(&read, size).await.unwrap()
    }

    // warm-front.json is authored for the default 96x40x8 lattice.
    #[cfg(not(feature = "wide-span"))]
    #[test]
    fn bounded_warm_front_is_sharper_at_the_same_physical_time() {
        pollster::block_on(async {
            let mut case = FlowCase::parse(include_str!("../web/samples/warm-front.json")).unwrap();
            for (scheme, width_range) in [
                (crate::ThermalAdvection::Upwind, 13.5..15.5),
                (crate::ThermalAdvection::MusclMinmod, 6.5..8.0),
                (crate::ThermalAdvection::MusclMc, 4.3..5.1),
            ] {
                case.thermal.as_mut().unwrap().advection_scheme = scheme;
                let mut solver = Solver::from_case(&case).await.unwrap();
                for _ in 0..10 {
                    solver.advance_batch(1., 0, true, 20).await.unwrap();
                }
                let state = snapshot(&solver).await;
                let profile = &state[..NX as usize]; // kelvin above 300 K
                assert!(profile.iter().all(|&v| (-1e-4..=20.0001).contains(&v)));
                assert!(profile.windows(2).all(|v| v[1] <= v[0] + 1e-4));
                let crossing = |q: f32| {
                    let (i, v) = profile
                        .windows(2)
                        .enumerate()
                        .find(|(_, v)| v[0] >= q && v[1] < q)
                        .unwrap();
                    i as f32 + 0.5 + (v[0] - q) / (v[0] - v[1])
                };
                // 1 cm cells. Independent refined transport gives centre 42.71 cm at 0.5 s.
                assert!((crossing(10.) - 42.71).abs() < 0.25);
                assert!(width_range.contains(&(crossing(2.) - crossing(18.))));
                assert!(solver.thermal_metrics()[7].abs() < 0.15);
            }
        });
    }

    #[test]
    fn isothermal_front_tracks_the_stefan_contact_solution() {
        pollster::block_on(async {
            let mut case = config(0.);
            case.inlet_speed_m_s = 0.;
            case.geometry = Geometry::Block {
                x_min_m: 0.32,
                x_max_m: 0.80,
                y_min_m: 0.01,
                y_max_m: 0.39,
            };
            let heat = case.thermal.as_mut().unwrap();
            heat.initial_temperature_k = 306.;
            heat.inlet_temperature_k = 306.;
            heat.solid_initial_temperature_k = Some(300.);
            heat.fluid_cp_j_kg_k = 1000.;
            heat.solid_cp_j_kg_k = 1000.;
            heat.fluid_conductivity_w_m_k = 1.;
            heat.solid_conductivity_w_m_k = 1.;
            heat.melting = Some(crate::MeltingCase {
                solidus_k: 300.,
                liquidus_k: 300.,
                latent_heat_j_kg: 1000.,
            });
            let mut solver = Solver::from_case(&case).await.unwrap();
            // A hot semi-infinite medium contacts PCM initially at its melting
            // point. Equal conductivities and heat capacities give the root of
            // lambda*exp(lambda²)*(1+erf(lambda)) = Ste/sqrt(pi), Ste = 6.
            // Sample the slab centreline before heat from its distant ends matters.
            let lambda = 0.877635870364957_f64;
            let mut step = 0;
            for target in [250, 490] {
                while step < target {
                    let count = (target - step).min(32);
                    solver.advance_batch(0., 0, true, count).await.unwrap();
                    step += count;
                }
                let data = snapshot(&solver).await;
                let n = (NX * NY) as usize;
                let start = 2 * n + 20 * NX as usize + 32;
                let melted = 0.01
                    * data[start..start + 24]
                        .iter()
                        .map(|&f| f64::from(f))
                        .sum::<f64>();
                let expected = 2. * lambda * (0.001 * step as f64 * 0.0025).sqrt();
                eprintln!("Stefan contact at step {step}: volume-equivalent front {melted:.7} m, analytical {expected:.7} m");
                assert!(
                    (melted - expected).abs() < 0.01,
                    "front discrepancy exceeds one cell"
                );
            }
        });
    }
    #[test]
    fn conduction_fast_path_matches_full_flow_and_preserves_start_stop_history() {
        pollster::block_on(async {
            let mut case = config(10.);
            case.inlet_speed_m_s = 0.;
            case.outlet_pressure_pa = 42.;
            let mut quick = Solver::from_case(&case).await.unwrap();
            let mut ordinary = Solver::from_case(&case).await.unwrap();
            ordinary.quiescent = false; // exercise original flow and thermal operators as the numerical reference
            assert_eq!(quick.pressure_path(true), "quiescent-conduction");
            for (speed, count, layer) in [(0., 1, 2), (0., 8, 4), (0.5, 4, 1), (0., 6, 7)] {
                let plan = quick.pressure_path_for(true, speed);
                let a = quick
                    .advance_batch(speed, layer, true, count)
                    .await
                    .unwrap();
                let b = ordinary
                    .advance_batch(speed, layer, true, count)
                    .await
                    .unwrap();
                assert_eq!(quick.pressure_path(true), plan);
                assert_eq!(quick.thermal_metrics(), ordinary.thermal_metrics());
                assert_eq!(quick.flow_metrics(), ordinary.flow_metrics());
                assert_eq!(snapshot(&quick).await, snapshot(&ordinary).await);
                if quick.step <= 9 {
                    assert_eq!(plan, "quiescent-conduction");
                    assert!(a
                        .chunks_exact(crate::FRAME_FLOATS)
                        .all(|m| m == [0., 42., 42., 0., 0., 0., 0., 0.]));
                } else {
                    assert_ne!(plan, "quiescent-conduction");
                    assert_eq!(a, b);
                }
            }
            assert!(quick.thermal_metrics()[1] > 300.);
        });
    }

    #[test]
    fn failed_conduction_preserves_gauge_and_last_heat_state() {
        pollster::block_on(async {
            let mut case = config(-10000.);
            case.inlet_speed_m_s = 0.;
            let mut s = Solver::from_case(&case).await.unwrap();
            s.advance_batch(0., 3, false, 3).await.unwrap();
            let old = snapshot(&s).await;
            let diagnostics = s.thermal_metrics();
            assert!(s
                .advance_batch(0., 1, true, 16)
                .await
                .unwrap_err()
                .contains("thermal update rejected"));
            assert_eq!(s.step, 3);
            assert_eq!(s.pressure_path(false), "quiescent-conduction");
            assert_eq!(s.thermal_metrics(), diagnostics);
            assert_eq!(snapshot(&s).await, old);
        });
    }

    #[test]
    fn open_warm_slip_duct_recovers_buoyant_pressure_head() {
        pollster::block_on(async {
            let mut case = config(0.);
            case.geometry = Geometry::Empty;
            let t = case.thermal.as_mut().unwrap();
            t.initial_temperature_k = 310.;
            t.inlet_temperature_k = 310.;
            let mut passive = Solver::from_case(&case).await.unwrap();
            let beta = 0.003f32;
            let gx = -9.81f32;
            case.thermal.as_mut().unwrap().buoyancy = Some(crate::BuoyancyCase {
                expansion_per_k: beta,
                reference_temperature_k: 300.,
                gravity_m_s2: [gx, 0., 0.],
            });
            let mut active = Solver::from_case(&case).await.unwrap();
            for _ in 0..12 {
                let a = passive.advance_batch(1., 4, true, 8).await.unwrap();
                let b = active.advance_batch(1., 4, true, 8).await.unwrap();
                for (u, v) in a
                    .chunks_exact(crate::FRAME_FLOATS)
                    .zip(b.chunks_exact(crate::FRAME_FLOATS))
                {
                    assert!((u[3] - v[3]).abs() < 0.0001);
                }
            }
            let a = passive.flow_metrics();
            let b = active.flow_metrics();
            let accel = -beta * 10. * gx;
            let head = -case.density_kg_m3 * accel * (NX - 1) as f32 * case.cell_size_m;
            assert!(
                ((b[0] - a[0]) - head).abs() < 0.0001,
                "observed {}, expected {head}",
                b[0] - a[0]
            );
            assert!((b[1] - a[1]).abs() < 1e-5 && (b[2] - a[2]).abs() < 1e-5);
        });
    }

    #[test]
    fn buoyancy_density_check_applies_only_to_fluid_and_rolls_back_the_batch() {
        pollster::block_on(async {
            let mut case = config(10000.);
            case.thermal.as_mut().unwrap().buoyancy = Some(crate::BuoyancyCase {
                expansion_per_k: 0.5,
                reference_temperature_k: 300.,
                gravity_m_s2: [0.0001, 0., 0.],
            });
            let mut s = Solver::from_case(&case).await.unwrap();
            s.advance(1., 4, true).await.unwrap();
            let before = s.thermal_metrics();
            let slice = snapshot(&s).await;
            // The heated solid already exceeds the formal fluid density limit.
            assert!(before[1] > 302.);
            let err = s.advance_batch(1., 4, true, 32).await.unwrap_err();
            assert!(err.contains("Boussinesq linearized fluid density"), "{err}");
            assert_eq!(s.step, 1);
            assert_eq!(before, s.thermal_metrics());
            assert_eq!(snapshot(&s).await, slice);
        });
    }
    #[test]
    fn late_thermal_failure_restores_accepted_flow_temperature_metrics_and_slice() {
        pollster::block_on(async {
            let case = config(-10000.);
            let mut s = Solver::from_case(&case).await.unwrap();
            s.advance_batch(1., 4, true, 4).await.unwrap();
            let before = snapshot(&s).await;
            let heat = s.thermal_metrics();
            let flow = s.flow_metrics();
            let err = s.advance_batch(1., 1, true, 16).await.unwrap_err();
            assert!(err.contains("thermal update rejected"), "{err}");
            assert_eq!(s.step, 4);
            assert_eq!(heat, s.thermal_metrics());
            assert_eq!(flow, s.flow_metrics());
            assert_eq!(before, snapshot(&s).await);
            let a = s.advance_batch(1., 4, true, 4).await.unwrap();
            let mut ref_run = Solver::from_case(&case).await.unwrap();
            ref_run.advance_batch(1., 4, true, 4).await.unwrap();
            let b = ref_run.advance_batch(1., 4, true, 4).await.unwrap();
            assert_eq!(a, b);
            assert_eq!(s.thermal_metrics(), ref_run.thermal_metrics());
        });
    }

    #[test]
    fn projection_can_pass_while_actual_thermal_transport_bound_rejects() {
        pollster::block_on(async {
            let mut case = config(0.);
            case.geometry = Geometry::Empty;
            case.thermal.as_mut().unwrap().fluid_conductivity_w_m_k = 0.006;
            let mut s = Solver::from_case(&case).await.unwrap();
            s.step = 60;
            let err = s.advance(1.5, 0, true).await.unwrap_err();
            assert!(err.contains("thermal update rejected"), "{err}");
            assert_eq!(s.step, 60);
            // A slower flow on exactly the same grid remains usable after rollback.
            s.advance(0.1, 0, true).await.unwrap();
            assert_eq!(s.thermal_metrics()[1], 300.);
        });
    }
}
