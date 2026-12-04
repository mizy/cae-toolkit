#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;
use wgpu::util::DeviceExt;
mod field_export;
mod mac_faces;
mod particles;
mod sections;
mod steady;
mod warm;
pub use particles::dispersed_run_json;
pub use steady::SteadyRun;
pub use warm::{predicted_case_json, warm_case_json, InitialFlow, InitialFlowAudit};
mod acoustics;
mod boundary_model;
pub use acoustics::{axial_sound_json, pressure_welch_psd};
mod case;
mod thermal_config;
pub use case::{
    compare_rasters_json, FlowCase, Geometry, Inlet, MeshSource, Pressure, Span, Wall, WallFlux,
};
pub use thermal_config::{BuoyancyCase, MeltingCase, ThermalAdvection, ThermalCase};
mod stl;
mod thermal;
pub use stl::{voxelize_stl, voxelize_stl_centered, StlRaster};
mod channel_check;
mod provenance;
mod raster_lift;
mod rbf;
mod rectilinear;
mod replay;
pub use channel_check::plane_channel;
pub use provenance::solver_revision;
pub use replay::{parse_replay_json, ReplayCursor, ReplayPlan, REPLAY_FORMAT};

pub const GRID_FACTOR: u32 = if cfg!(feature = "refined-volume") {
    2
} else {
    1
};
pub const NX: u32 = 96 * GRID_FACTOR;
pub const NY: u32 = 40 * GRID_FACTOR;
pub const NZ: u32 = if cfg!(feature = "wide-span") {
    64
} else {
    8 * GRID_FACTOR
};
pub const DT: f32 = 0.0025 / GRID_FACTOR as f32;
const SLICE_BYTES: u64 = (NX * NY * 16) as u64;
// Bound the per-step fractional volume imbalance; report its rate in 1/s.
const DIV_TOL: f32 = 0.08;
const SWEEPS: usize = 6;
const MAX_SWEEPS: usize = 600;
pub const MAX_BATCH: u32 = 32;
const METRIC_FLOATS: usize = 9;
const METRIC_BYTES: u64 = (METRIC_FLOATS * 4) as u64;

#[derive(Clone, Copy)]
#[repr(usize)]
enum Kernel {
    Predict,
    Rhs,
    Red,
    Black,
    Project,
    Slice,
    Restrict,
    Infer,
    Prolong,
    CoarseIterate,
    Summarize,
    CheckDivergence,
    TransformX,
    TransformYSolve,
    InverseY,
    InverseX,
    BoundaryJumps,
    ApplyLift,
    RefineRhs,
}

const ENTRY_POINTS: [&str; 19] = [
    "predict",
    "rhs",
    "red",
    "black",
    "project",
    "slice_field",
    "restrict_residual",
    "infer",
    "prolong",
    "coarse_iterate",
    "summarize",
    "check_divergence",
    "transform_x",
    "transform_y_solve",
    "inverse_y",
    "inverse_x",
    "boundary_jumps",
    "apply_lift",
    "refine_rhs",
];

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct Solver {
    device: wgpu::Device,
    device_description: String,
    queue: wgpu::Queue,
    bind: wgpu::BindGroup,
    kernels: Vec<wgpu::ComputePipeline>,
    weights: wgpu::Buffer,
    using_rbf: bool,
    params: wgpu::Buffer,
    batch_params: wgpu::Buffer,
    pixels: wgpu::Buffer,
    error: wgpu::Buffer,
    read: wgpu::Buffer,
    step: u32,
    accepted_batches_hash: u64,
    obstacle: bool,
    invariant_initial_velocity: bool,
    initial_flow_audit: Option<InitialFlowAudit>,
    reference_square: bool,
    raster_lift: bool,
    pending_lift: Option<raster_lift::Pending>,
    last_flow_metrics: [f32; 3],
    last_momentum_transport: f32,
    thermal: Option<thermal::Thermal>,
    last_thermal: Option<[f32; thermal::METRICS]>,
    display_inlet: f32,
    display_layer: u32,
    quiescent: bool,
    particles: Option<particles::Particles>,
    steady: Option<steady::Probe>,
    mask_buffer: wgpu::Buffer,
    span_groups: u32,
    case: FlowCase,
    velocity: wgpu::Buffer,
    pressure: wgpu::Buffer,
    checkpoint: wgpu::Buffer,
    last_sweeps: usize,
}

impl Solver {
    /// @entry Shared WebGPU/Metal device, fields and projection kernels.
    pub async fn new() -> Result<Self, String> {
        Self::with_full_span(false).await
    }

    /// A full span resolves all eight periodic planes for comparison. The square,
    /// inlet and initial data are span invariant, so one plane suffices by default.
    pub async fn with_full_span(full_span: bool) -> Result<Self, String> {
        Self::create_domain(full_span, false).await
    }

    async fn create_domain(full_span: bool, plane_channel: bool) -> Result<Self, String> {
        let mut case = FlowCase {
            span: if full_span { Span::Full } else { Span::Plane },
            ..Default::default()
        };
        if plane_channel {
            case.geometry = Geometry::Empty;
            case.inlet = Inlet::Parabolic;
            case.wall = Wall::NoSlip;
        }
        Self::from_case(&case).await
    }

    /// @entry Materialize a validated case on the selected GPU.
    pub async fn from_case(case: &FlowCase) -> Result<Self, String> {
        case.validate()?;
        let full_span = case.span == Span::Full;
        let obstacle = !matches!(case.geometry, Geometry::Empty);
        let reference_square = case.is_reference_square();
        let volumetric = case.is_volumetric();
        let no_slip = case.wall == Wall::NoSlip;
        let ports = case.inlet == Inlet::Pressure;
        let drive_drop = case.kinematic_drive_drop();
        let parabolic = case.inlet == Inlet::Parabolic;
        let density = case.density_kg_m3;
        let nu = case.kinematic_viscosity_m2_s;
        let p_out = case.outlet_pressure_pa;
        let dx = case.cell_size_m;
        let dt = case.time_step_s;
        let depth = if full_span { NZ } else { 1 };
        let workgroup_z = if full_span { 2 } else { 1 };
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&Default::default())
            .await
            .map_err(|e| e.to_string())?;
        let info = adapter.get_info();
        let device_description = format!(
            "{:?} · {}",
            info.backend,
            if info.name.is_empty() {
                "GPU"
            } else {
                &info.name
            }
        );
        let (device, queue) = adapter
            .request_device(&Default::default())
            .await
            .map_err(|e| e.to_string())?;
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        use wgpu::BufferUsages as U;
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let n = u64::from(NX * NY * depth);
        let checkpoint_usage = U::COPY_SRC | U::COPY_DST;
        let velocity = buffer("MAC face velocities", 16 * n, U::STORAGE | checkpoint_usage);
        // A volumetric case also reduces each spanwise column to integrated
        // traction and volume extrema. Displayed slice selection stays independent.
        let pixel_bytes = SLICE_BYTES + 32 + if volumetric { SLICE_BYTES } else { 0 };
        let checkpoint = buffer(
            "batch recovery point",
            20 * n + pixel_bytes,
            checkpoint_usage,
        );
        let inlet_faces = if ports { u64::from(NY * depth) } else { 0 };
        let predicted = buffer(
            "predicted face velocities",
            16 * (n + inlet_faces),
            U::STORAGE,
        );
        let pressure = buffer("kinematic pressure", 4 * n, U::STORAGE | checkpoint_usage);
        let divergence = buffer("Poisson RHS", 4 * n, U::STORAGE);
        let pixels = buffer(
            "slice and surface traction",
            pixel_bytes,
            U::STORAGE | checkpoint_usage,
        );
        let params = buffer(
            "flow conditions",
            16,
            U::UNIFORM | U::COPY_DST | U::COPY_SRC,
        );
        let batch_params = buffer(
            "per-step flow conditions",
            16 * u64::from(MAX_BATCH),
            U::COPY_SRC | U::COPY_DST,
        );
        let error = buffer(
            "divergence and face speed bounds",
            16,
            U::STORAGE | U::COPY_DST | U::COPY_SRC,
        );
        let raster = if volumetric {
            case.volume_mask()
        } else {
            case.solid_mask()
        };
        let custom_links = if !ports && !full_span && obstacle && !reference_square {
            raster_lift::links(&raster)
        } else {
            vec![]
        };
        let raster_lift = !custom_links.is_empty();
        let face_count = if reference_square {
            32
        } else {
            custom_links.len()
        };
        let coarse = buffer(
            "pressure operator workspace",
            if full_span || ports {
                480
            } else {
                (3840 + face_count.max(32) as u64) * 4
            },
            U::STORAGE,
        );
        // Volumetric masks use the coarse inverse for our actual restriction,
        // bilinear prolongation and fixed outlet ghost. Fine stencils retain the body.
        let mut model = if case.cell_edges_m.is_some() {
            rectilinear::pressure_table(case)?
        } else if ports {
            include_bytes!("pressure_ends.f32").to_vec()
        } else if volumetric {
            if cfg!(feature = "refined-volume") {
                include_bytes!("volume_coarse_refined.f32").to_vec()
            } else {
                include_bytes!("volume_coarse.f32").to_vec()
            }
        } else {
            include_bytes!("coarse_weights.f32").to_vec()
        };
        if !ports && !full_span {
            if reference_square {
                boundary_model::append(&mut model);
            } else if !obstacle || raster_lift {
                boundary_model::append_duct(&mut model);
            }
        }
        let extra = custom_links.len() * (NX as usize * NY as usize + 2) * 4;
        let weights = buffer(
            "pressure response tables",
            (model.len() + extra) as u64,
            U::STORAGE | U::COPY_DST,
        );
        queue.write_buffer(&weights, 0, &model);
        let read = buffer(
            "display readback",
            (METRIC_BYTES
                + if case.thermal.is_some() {
                    4 * thermal::EXTRA as u64
                } else {
                    0
                })
                * u64::from(MAX_BATCH),
            U::COPY_DST | U::MAP_READ,
        );
        // One vec4<u32> describes 128 cells in the uniform mask buffer.
        let mask_vecs = raster.len().div_ceil(128);
        let mut mask = vec![0u32; 4 * mask_vecs];
        for (index, label) in raster.iter().copied().enumerate() {
            if label != 0 {
                mask[index / 32] |= 1u32 << (index % 32);
            }
        }
        let mask_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("solid mask packed by cell"),
            contents: bytemuck::cast_slice(&mask),
            usage: U::UNIFORM,
        });
        let buffers = [
            &velocity,
            &predicted,
            &pressure,
            &divergence,
            &pixels,
            &params,
            &error,
            &coarse,
            &weights,
            &mask_buffer,
        ];
        let entries: Vec<_> = (0..buffers.len())
            .map(|i| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if i == 5 || i == 9 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage { read_only: i == 8 }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &entries,
        });
        let bind_entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &bind_entries,
        });
        let pipeline = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let refine = case.refine_projection();
        let rect = case.cell_edges_m.is_some();
        let quadratic_wall = case.wall_flux == WallFlux::Quadratic;
        let diffusion_factor = case.diffusion_number_factor();
        let [_, height, span] = case.domain_size_m();
        let ground = case.wall == Wall::Ground;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("square cylinder"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "const QUADRATIC_WALL:bool={quadratic_wall};const DIFFUSION_FACTOR:f32={diffusion_factor:e};const RECT:bool={rect};const GROUND:bool={ground};const HEIGHT:f32={height:e};const SPAN:f32={span:e};const GRID_X:u32={NX}u; const GRID_Y:u32={NY}u; const BLOCK:u32=8u*{GRID_FACTOR}u; const PRESSURE_PORTS:bool={ports}; const drive_drop:f32={drive_drop:e}; const REFINE:bool={refine}; const MASK_VECS:u32={mask_vecs}u; const VOLUMETRIC:bool={volumetric}; const FACE_COUNT:u32={face_count}u; const REFERENCE_SQUARE:bool={reference_square}; const NO_SLIP:bool={no_slip}; const PARABOLIC:bool={parabolic}; const rho:f32={density:e}; const nu:f32={nu:e}; const p_out:f32={p_out:e}; const dx:f32={dx:e}; const dt:f32={dt:e}; const DEPTH:i32={depth}; const WORKGROUP_Z:u32={workgroup_z};\n{}",
                    concat!(
                        include_str!("flow.wgsl"),
                        "\n",
                        include_str!("spectral.wgsl")
                    ),
                )
                .into(),
            ),
        });
        let kernels = ENTRY_POINTS
            .iter()
            .take(if refine {
                ENTRY_POINTS.len()
            } else {
                Kernel::RefineRhs as usize
            })
            .map(|entry| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline),
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        let thermal = case.thermal.as_ref().map(|t| {
            thermal::Thermal::new(
                &device,
                case,
                t,
                depth,
                [&velocity, &predicted],
                &params,
                (&mask_buffer, &raster),
            )
        });
        let last_thermal = case.thermal.as_ref().map(|t| {
            let solid_initial = if obstacle {
                t.solid_initial_temperature_k
                    .unwrap_or(t.initial_temperature_k)
            } else {
                t.initial_temperature_k
            };
            [
                t.initial_temperature_k.min(solid_initial),
                t.initial_temperature_k.max(solid_initial),
                t.initial_temperature_k,
                0.,
                0.,
                0.,
                0.,
                0.,
                0.,
                0.,
                t.melting
                    .as_ref()
                    .map_or(0., |m| m.initial_fraction(solid_initial)),
                0.,
            ]
        });
        if let Some(err) = validation.pop().await {
            return Err(err.to_string());
        }
        let mut solver = Self {
            device,
            device_description,
            queue,
            bind,
            kernels,
            params,
            batch_params,
            weights,
            using_rbf: false,
            pixels,
            error,
            read,
            step: 0,
            accepted_batches_hash: replay::EMPTY_BATCH_HASH,
            obstacle,
            reference_square,
            raster_lift,
            pending_lift: raster_lift.then_some(raster_lift::Pending {
                mask: raster,
                links: custom_links,
                offset: model.len() as u64,
            }),
            last_flow_metrics: [0.; 3],
            last_momentum_transport: 0.,
            thermal,
            last_thermal,
            display_inlet: 0.,
            display_layer: 0,
            invariant_initial_velocity: true,
            initial_flow_audit: None,
            particles: None,
            steady: None,
            mask_buffer,
            quiescent: !ports && case.thermal.as_ref().is_some_and(|t| t.buoyancy.is_none()),
            span_groups: depth / workgroup_z,
            case: case.clone(),
            velocity,
            pressure,
            checkpoint,
            last_sweeps: SWEEPS,
        };
        if let Some(initial) = &case.initial_flow {
            let faces = initial.faces(case)?;
            solver.invariant_initial_velocity = faces.chunks_exact(4 * NX as usize).all(|row| {
                row[3] == row[0]
                    && row
                        .chunks_exact(4)
                        .all(|face| face[0] == row[0] && face[1] == 0. && face[2] == 0.)
            });
            solver
                .queue
                .write_buffer(&solver.velocity, 0, bytemuck::cast_slice(&faces));
            solver.display_inlet = (0..NY as usize)
                .map(|j| f64::from(faces[4 * j * NX as usize + 3]))
                .sum::<f64>() as f32
                / NY as f32;
        }
        if !solver.conduction_only(case.inlet_speed_m_s) {
            solver.prepare_lift(case.pressure != Pressure::Baseline);
        }
        solver.select_rbf(case.pressure == Pressure::Rbf)?;
        if ports || solver.thermal.is_some() {
            solver.select_slice(0)?;
        }
        if case.initial_flow.is_some() {
            let mut e = solver.device.create_command_encoder(&Default::default());
            e.clear_buffer(&solver.error, 0, None);
            {
                let mut pass = e.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, &solver.bind, &[]);
                solver.dispatch(&mut pass, Kernel::CheckDivergence);
                solver.dispatch(&mut pass, Kernel::Summarize);
            }
            e.copy_buffer_to_buffer(&solver.error, 0, &solver.read, 0, 4);
            e.copy_buffer_to_buffer(&solver.pixels, SLICE_BYTES + 16, &solver.read, 4, 16);
            solver.queue.submit([e.finish()]);
            let check = solver.read_floats(20).await?;
            if !check.iter().all(|v| v.is_finite())
                || check[0] > case.divergence_tolerance_per_s()
                || check[4] > 1.
            {
                return Err(format!(
                    "GPU rejected initial flow: divergence {} s^-1, transport number {}",
                    check[0], check[4]
                ));
            }
            solver.last_flow_metrics.copy_from_slice(&check[1..4]);
            solver.last_momentum_transport = check[4];
            solver.initial_flow_audit = Some(InitialFlowAudit {
                max_divergence_per_s: check[0],
                tolerance_per_s: case.divergence_tolerance_per_s(),
                momentum_transport_number: check[4],
            });
        }
        Ok(solver)
    }

    pub fn initial_flow_audit(&self) -> Option<InitialFlowAudit> {
        self.initial_flow_audit
    }
    /// Change the boundary-response weights while retaining the physical state.
    pub fn select_rbf(&mut self, enabled: bool) -> Result<(), String> {
        if enabled == self.using_rbf {
            return Ok(());
        }
        if self.span_groups != 1 || !self.reference_square || self.case.inlet == Inlet::Pressure {
            return Err("the radial basis model requires the span-invariant square".into());
        }
        let base = include_bytes!("coarse_weights.f32").len() as u64;
        if enabled {
            let table = rbf::expanded_decoder();
            let offset = 4 * u64::from(NX * NX + NY * NY + NX * NY);
            self.queue
                .write_buffer(&self.weights, base + offset, bytemuck::cast_slice(&table));
        } else {
            let mut table = Vec::new();
            boundary_model::append(&mut table);
            self.queue.write_buffer(&self.weights, base, &table);
        }
        self.using_rbf = enabled;
        Ok(())
    }
    fn dispatch(&self, pass: &mut wgpu::ComputePass, k: Kernel) {
        pass.set_pipeline(&self.kernels[k as usize]);
        let (x, y, z) = match k {
            Kernel::TransformX
            | Kernel::TransformYSolve
            | Kernel::InverseY
            | Kernel::InverseX
            | Kernel::ApplyLift => (NX / 8, NY / 8, 1),
            Kernel::BoundaryJumps => (1, 1, 1),
            Kernel::Slice => (NX / 8, NY / 4, 1),
            Kernel::Restrict => (NX / (8 * GRID_FACTOR), NY / (8 * GRID_FACTOR), 1),
            Kernel::Infer | Kernel::CoarseIterate | Kernel::Summarize => (1, 1, 1),
            _ => (NX / 8, NY / 4, self.span_groups),
        };
        pass.dispatch_workgroups(x, y, z);
    }
    async fn read_floats(&self, size: u64) -> Result<Vec<f32>, String> {
        self.download_floats(&self.read, size).await
    }
    async fn download_floats(&self, buffer: &wgpu::Buffer, size: u64) -> Result<Vec<f32>, String> {
        let slice = buffer.slice(0..size);
        let (tx, rx) = futures_channel::oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| e.to_string())?;
        rx.await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let mapped = slice.get_mapped_range().map_err(|e| e.to_string())?;
        let values = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        buffer.unmap();
        Ok(values)
    }
    fn validate_step(&self, speed: f32, layer: u32) -> Result<(), String> {
        self.case.validate_speed(speed)?;
        if layer >= NZ {
            return Err("slice outside physical span".into());
        }
        Ok(())
    }
    fn parameters(&self, speed: f32, layer: u32, step: u32, accelerated: bool) -> [u32; 4] {
        let inlet = speed * (step as f32 / (60 * GRID_FACTOR) as f32).min(1.);
        [
            inlet.to_bits(),
            layer,
            self.obstacle as u32,
            u32::from(
                accelerated && (self.case.is_volumetric() || self.case.inlet == Inlet::Pressure),
            ),
        ]
    }
    fn prepare_lift(&mut self, enabled: bool) {
        if enabled {
            if let Some(model) = self.pending_lift.take() {
                model.upload(&self.queue, &self.weights);
            }
        }
    }
    // From rest in a straight duct the driven axial velocity is x/span invariant;
    // the residual pressure is zero. The measured divergence gate still applies.
    fn invariant_pressure_duct(&self, accelerated: bool) -> bool {
        accelerated
            && self.case.inlet == Inlet::Pressure
            && !self.obstacle
            && self.invariant_initial_velocity
            && self
                .case
                .thermal
                .as_ref()
                .is_none_or(|t| t.buoyancy.is_none())
    }
    fn spectral(&self, learned: bool) -> bool {
        learned
            && self.case.inlet != Inlet::Pressure
            && self.span_groups == 1
            && (!self.obstacle || self.reference_square || self.raster_lift)
    }
    fn encode(
        &self,
        enc: &mut wgpu::CommandEncoder,
        first_cycle: bool,
        learned: bool,
        cycles: usize,
        offset: u64,
    ) -> usize {
        let direct = first_cycle && self.spectral(learned);
        let relaxations = if direct || (first_cycle && self.invariant_pressure_duct(learned)) {
            0
        } else {
            cycles
        };
        enc.clear_buffer(&self.error, 0, None);
        {
            let mut p = enc.begin_compute_pass(&Default::default());
            p.set_bind_group(0, &self.bind, &[]);
            if first_cycle {
                self.dispatch(&mut p, Kernel::Predict);
                if let Some(t) = &self.thermal {
                    t.apply_buoyancy(&mut p, &self.bind);
                }
                self.dispatch(&mut p, Kernel::Rhs);
            } else if self.case.refine_projection() {
                self.dispatch(&mut p, Kernel::RefineRhs);
            }
            if direct {
                for k in [
                    Kernel::TransformX,
                    Kernel::TransformYSolve,
                    Kernel::InverseY,
                    Kernel::InverseX,
                    Kernel::BoundaryJumps,
                    Kernel::ApplyLift,
                ] {
                    self.dispatch(&mut p, k);
                }
            }
            for cycle in 0..relaxations {
                if cycle > 0 && self.case.refine_projection() {
                    self.dispatch(&mut p, Kernel::Project);
                    self.dispatch(&mut p, Kernel::RefineRhs);
                }
                for k in [
                    Kernel::Restrict,
                    if learned
                        && (!self.obstacle
                            || self.reference_square
                            || self.case.is_volumetric()
                            || self.case.inlet == Inlet::Pressure)
                    {
                        Kernel::Infer
                    } else {
                        Kernel::CoarseIterate
                    },
                    Kernel::Prolong,
                ] {
                    self.dispatch(&mut p, k);
                }
                for _ in 0..SWEEPS {
                    self.dispatch(&mut p, Kernel::Red);
                    self.dispatch(&mut p, Kernel::Black);
                }
            }
            self.dispatch(&mut p, Kernel::Project);
            self.dispatch(&mut p, Kernel::CheckDivergence);
            self.dispatch(&mut p, Kernel::Slice);
            self.dispatch(&mut p, Kernel::Summarize);
        }
        enc.copy_buffer_to_buffer(&self.pixels, SLICE_BYTES, &self.read, offset, 16);
        enc.copy_buffer_to_buffer(&self.error, 0, &self.read, offset + 16, 4);
        enc.copy_buffer_to_buffer(&self.pixels, SLICE_BYTES + 16, &self.read, offset + 20, 16);
        relaxations * SWEEPS
    }
    fn metric_width(&self) -> usize {
        METRIC_FLOATS
            + if self.thermal.is_some() {
                thermal::EXTRA
            } else {
                0
            }
    }
    fn metric_bytes(&self) -> u64 {
        self.metric_width() as u64 * 4
    }
    fn check_energy(raw: &[f32]) -> Result<(), String> {
        let number = raw[thermal::METRICS];
        if number == -2. {
            return Err("thermal update rejected: Boussinesq linearized fluid density became nonpositive; check source, thermal expansion and reference temperature".into());
        }
        if number < 0. || !raw.iter().all(|x| x.is_finite()) {
            return Err("thermal update rejected: non-positive absolute temperature or non-finite energy update; check heat inputs and time step".into());
        }
        if number > thermal::LIMIT {
            return Err(format!("thermal update rejected: actual advective plus diffusive transport number {number} exceeds 1; reduce time_step_s"));
        }
        Ok(())
    }
    fn thermal_accepted(&self, m: &[f32]) -> bool {
        self.thermal.is_none() || Self::check_energy(&m[METRIC_FLOATS..]).is_ok()
    }
    fn conduction_only(&self, speed: f32) -> bool {
        self.quiescent && speed == 0.
    }
    fn measured_inlet(&self, flow_per_span: f32, imposed: f32) -> f32 {
        if self.case.inlet == Inlet::Pressure {
            flow_per_span / (NY as f32 * self.case.cell_size_m)
        } else {
            imposed
        }
    }
    fn record_metrics(&mut self, m: &[f32]) {
        self.last_flow_metrics.copy_from_slice(&m[5..8]);
        self.last_momentum_transport = m[8];
        if let Some(last) = &mut self.last_thermal {
            last.copy_from_slice(&m[METRIC_FLOATS..METRIC_FLOATS + thermal::METRICS]);
        }
    }
    fn save_or_restore(&self, enc: &mut wgpu::CommandEncoder, restore: bool) {
        if let Some(probe) = &self.steady {
            probe.checkpoint(enc, restore);
        }
        if let Some(p) = &self.particles {
            p.checkpoint(enc, restore);
        }
        if let Some(t) = &self.thermal {
            t.save_or_restore(enc, restore);
        }
        let mut offset = 0;
        for field in [&self.velocity, &self.pressure, &self.pixels] {
            if restore {
                enc.copy_buffer_to_buffer(&self.checkpoint, offset, field, 0, field.size());
            } else {
                enc.copy_buffer_to_buffer(field, 0, &self.checkpoint, offset, field.size());
            }
            offset += field.size();
        }
    }
    /// Amortize GPU/host synchronization over an interactive frame. Every
    /// speculative step must pass the same check; otherwise replay from the
    /// saved physical state with the ordinary adaptive solver.
    pub async fn advance_batch(
        &mut self,
        speed: f32,
        layer: u32,
        learned: bool,
        count: u32,
    ) -> Result<Vec<f32>, String> {
        self.validate_step(speed, layer)?;
        if count == 0 || count > MAX_BATCH {
            return Err("invalid batch size".into());
        }
        self.step
            .checked_add(count)
            .ok_or("step counter exhausted")?;
        let conduction_only = self.conduction_only(speed);
        if !conduction_only {
            self.prepare_lift(learned);
        }
        let checkpoint = (
            self.step,
            self.last_sweeps,
            self.last_flow_metrics,
            self.last_momentum_transport,
            self.last_thermal,
        );
        let result = if conduction_only {
            self.advance_conduction(layer, count).await
        } else {
            self.advance_validated_batch(speed, layer, learned, count)
                .await
        };
        if let Err(error) = result {
            let mut restore = self.device.create_command_encoder(&Default::default());
            self.save_or_restore(&mut restore, true);
            self.queue.submit([restore.finish()]);
            (
                self.step,
                self.last_sweeps,
                self.last_flow_metrics,
                self.last_momentum_transport,
                self.last_thermal,
            ) = checkpoint;
            return Err(format!(
                "step {} was the last accepted step: {error}",
                self.step
            ));
        }
        let mode = if !learned {
            Pressure::Baseline
        } else if self.using_rbf {
            Pressure::Rbf
        } else {
            Pressure::Learned
        };
        self.accepted_batches_hash =
            replay::batch_hash(self.accepted_batches_hash, count, speed, mode);
        self.display_inlet = self.measured_inlet(
            self.last_flow_metrics[1],
            f32::from_bits(self.parameters(speed, layer, self.step, learned)[0]),
        );
        self.display_layer = layer;
        if speed > 0. {
            self.quiescent = false;
        }
        result
    }

    /// From rest, zero applied inflow and no body force leave every face velocity
    /// exactly zero and every kinematic pressure unknown at zero. Only the heat
    /// step has dynamics. Speculative heat states retain ordinary batch rollback.
    async fn advance_conduction(&mut self, layer: u32, count: u32) -> Result<Vec<f32>, String> {
        let thermal = self
            .thermal
            .as_ref()
            .expect("quiescence requires thermal transport");
        self.queue.write_buffer(
            &self.params,
            0,
            bytemuck::cast_slice(&[0u32, layer, self.obstacle as u32, 0]),
        );
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.save_or_restore(&mut enc, false);
        if layer != self.display_layer {
            let mut p = enc.begin_compute_pass(&Default::default());
            p.set_bind_group(0, &self.bind, &[]);
            self.dispatch(&mut p, Kernel::Slice);
        }
        let stride = (thermal::EXTRA * 4) as u64;
        for i in 0..count {
            thermal.trial(&mut enc, &self.read, stride * u64::from(i), false);
            thermal.commit(&mut enc);
            if let Some(probe) = &self.steady {
                probe.observe(&mut enc);
            }
            if let Some(p) = &self.particles {
                p.step(&mut enc);
            }
        }
        self.queue.submit([enc.finish()]);
        let values = self.read_floats(stride * u64::from(count)).await?;
        for row in values.chunks_exact(thermal::EXTRA) {
            Self::check_energy(row)?;
        }
        let tail = &values[values.len() - thermal::EXTRA..];
        self.last_thermal
            .as_mut()
            .unwrap()
            .copy_from_slice(&tail[..thermal::METRICS]);
        self.step += count;
        let p = self.case.outlet_pressure_pa;
        Ok([0., p, p, 0., 0., 0., 0.].repeat(count as usize))
    }

    async fn advance_validated_batch(
        &mut self,
        speed: f32,
        layer: u32,
        learned: bool,
        count: u32,
    ) -> Result<Vec<f32>, String> {
        if count > 1 {
            let max_cycles = if self.case.refine_projection() { 8 } else { 4 };
            let cycles = self.last_sweeps.div_ceil(SWEEPS).clamp(1, max_cycles);
            let params: Vec<_> = (1..=count)
                .map(|i| self.parameters(speed, layer, self.step + i, learned))
                .collect();
            self.queue
                .write_buffer(&self.batch_params, 0, bytemuck::cast_slice(&params));
            let mut enc = self.device.create_command_encoder(&Default::default());
            self.save_or_restore(&mut enc, false);
            let mut fine_sweeps = 0;
            for i in 0..count {
                enc.copy_buffer_to_buffer(
                    &self.batch_params,
                    u64::from(i) * 16,
                    &self.params,
                    0,
                    16,
                );
                fine_sweeps = self.encode(
                    &mut enc,
                    true,
                    learned,
                    cycles,
                    u64::from(i) * self.metric_bytes(),
                );
                if let Some(p) = &self.particles {
                    p.step(&mut enc);
                }
                if let Some(t) = &self.thermal {
                    t.trial(
                        &mut enc,
                        &self.read,
                        u64::from(i) * self.metric_bytes() + METRIC_BYTES,
                        true,
                    );
                    t.commit(&mut enc);
                }
                if let Some(probe) = &self.steady {
                    probe.observe(&mut enc);
                }
            }
            self.queue.submit([enc.finish()]);
            let metrics = self
                .read_floats(u64::from(count) * self.metric_bytes())
                .await?;
            if metrics.chunks_exact(self.metric_width()).all(|m| {
                m.iter().all(|v| v.is_finite())
                    && m[4] <= self.divergence_tolerance_per_s()
                    && m[8] <= 1.
                    && self.thermal_accepted(m)
            }) {
                self.step += count;
                // Probe a smaller budget next batch if all residuals are low.
                if metrics
                    .chunks_exact(self.metric_width())
                    .all(|m| m[4] < self.divergence_tolerance_per_s() / 4.)
                {
                    self.last_sweeps = self.last_sweeps.saturating_sub(SWEEPS).max(SWEEPS);
                }
                let mut result = Vec::with_capacity(count as usize * 7);
                for (m, step_params) in metrics.chunks_exact(self.metric_width()).zip(&params) {
                    self.record_metrics(m);
                    result.extend(&m[..5]);
                    result.extend([
                        fine_sweeps as f32,
                        self.measured_inlet(m[6], f32::from_bits(step_params[0])),
                    ]);
                }
                return Ok(result);
            }
            let mut restore = self.device.create_command_encoder(&Default::default());
            self.save_or_restore(&mut restore, true);
            self.queue.submit([restore.finish()]);
        }
        let mut result = Vec::with_capacity(count as usize * 7);
        let mut peak = SWEEPS;
        for _ in 0..count {
            result.extend(
                self.adaptive_step(speed, layer, learned, count == 1)
                    .await?,
            );
            peak = peak.max(self.last_sweeps);
        }
        self.last_sweeps = peak;
        Ok(result)
    }
    /// @entry Advance one physical step; keep the slice on GPU; return force, field ranges and convergence metrics.
    pub async fn advance(
        &mut self,
        speed: f32,
        layer: u32,
        learned: bool,
    ) -> Result<Vec<f32>, String> {
        self.advance_batch(speed, layer, learned, 1).await
    }
    async fn adaptive_step(
        &mut self,
        speed: f32,
        layer: u32,
        learned: bool,
        save: bool,
    ) -> Result<Vec<f32>, String> {
        let params = self.parameters(speed, layer, self.step + 1, learned);
        let inlet = f32::from_bits(params[0]);
        self.queue
            .write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
        let mut sweeps = 0;
        let mut cycles = 1;
        let mut first = true;
        loop {
            let mut enc = self.device.create_command_encoder(&Default::default());
            if first && save {
                self.save_or_restore(&mut enc, false);
            }
            sweeps += self.encode(&mut enc, first, learned, cycles, 0);
            if let Some(t) = &self.thermal {
                t.trial(&mut enc, &self.read, METRIC_BYTES, true);
            }
            first = false;
            self.queue.submit([enc.finish()]);
            let mut values = self.read_floats(self.metric_bytes()).await?;
            let err = values[4];
            if !err.is_finite() {
                return Err("non-finite divergence".into());
            }
            if sweeps >= MAX_SWEEPS && err > self.divergence_tolerance_per_s() {
                return Err(format!(
                    "projection at step {} exceeded {sweeps} sweeps: divergence {err} s^-1, tolerance {} s^-1", self.step+1,self.divergence_tolerance_per_s()
                ));
            }
            if err <= self.divergence_tolerance_per_s() {
                if !values[..METRIC_FLOATS].iter().all(|x| x.is_finite()) {
                    return Err("non-finite flow field".into());
                }
                if values[8] > 1. {
                    return Err(format!("momentum transport limit exceeded at step {}: CFL plus diffusion = {}; reduce time_step_s",self.step+1,values[8]));
                }
                if let Some(t) = &self.thermal {
                    Self::check_energy(&values[METRIC_FLOATS..])?;
                    let mut enc = self.device.create_command_encoder(&Default::default());
                    t.commit(&mut enc);
                    self.queue.submit([enc.finish()]);
                }
                if let Some(p) = &self.particles {
                    let mut e = self.device.create_command_encoder(&Default::default());
                    p.step(&mut e);
                    self.queue.submit([e.finish()]);
                }
                let inlet = self.measured_inlet(values[6], inlet);
                if let Some(probe) = &self.steady {
                    let mut enc = self.device.create_command_encoder(&Default::default());
                    probe.observe(&mut enc);
                    self.queue.submit([enc.finish()]);
                }
                self.record_metrics(&values);
                values.truncate(5);
                values.extend([sweeps as f32, inlet]);
                self.last_sweeps = sweeps;
                self.step += 1;
                return Ok(values);
            }
            // Group strict residual corrections before synchronizing with the host.
            // Near the target, check each cycle again to avoid excess sweeps.
            if self.case.refine_projection() {
                let next = if err > 4. * self.divergence_tolerance_per_s() {
                    (cycles * 2).min(8)
                } else {
                    1
                };
                cycles = next.min((MAX_SWEEPS - sweeps) / SWEEPS);
            }
        }
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl Solver {
    /// Refresh the displayed x-y plane from the accepted fields. The physical
    /// step, solver state, diagnostic scales and replay history stay intact.
    pub fn select_slice(&mut self, layer: u32) -> Result<(), String> {
        if layer >= NZ {
            return Err("slice outside physical span".into());
        }
        let params = [self.display_inlet.to_bits(), layer, self.obstacle as u32, 0];
        self.queue
            .write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &self.bind, &[]);
            self.dispatch(&mut pass, Kernel::Slice);
        }
        if let Some(t) = &self.thermal {
            t.display(&mut enc);
        }
        self.queue.submit([enc.finish()]);
        self.display_layer = layer;
        Ok(())
    }
    /// Global Kelvin extrema, flow-weighted outlet Kelvin, then source,
    /// inward boundary conduction, net outward advection, stored power and
    /// imbalance, solid-to-fluid conduction and solid storage (all W/m).
    pub fn thermal_metrics(&self) -> Vec<f32> {
        self.last_thermal.as_ref().map_or_else(Vec::new, |v| {
            if self
                .case
                .thermal
                .as_ref()
                .is_some_and(|t| t.melting.is_some())
            {
                v.to_vec()
            } else {
                v[..10].to_vec()
            }
        })
    }
    pub fn device_description(&self) -> String {
        self.device_description.clone()
    }
    pub fn cell_size_m(&self) -> f32 {
        self.case.cell_size_m
    }
    pub fn time_step_s(&self) -> f32 {
        self.case.time_step_s
    }
    pub fn momentum_transport_number(&self) -> f32 {
        self.last_momentum_transport
    }
    pub fn divergence_tolerance_per_s(&self) -> f32 {
        self.case.divergence_tolerance_per_s()
    }
    /// Latest accepted step: static section pressure drop (Pa), inlet and outlet
    /// volume flux per unit span (m²/s). Positive flux points downstream.
    pub fn flow_metrics(&self) -> Vec<f32> {
        self.last_flow_metrics.to_vec()
    }
    pub fn pressure_path(&self, learned: bool) -> String {
        self.pressure_path_for(
            learned,
            if self.step == 0 {
                self.case.inlet_speed_m_s
            } else {
                self.display_inlet
            },
        )
    }
    pub fn pressure_path_for(&self, learned: bool, speed: f32) -> String {
        if self.conduction_only(speed) {
            "quiescent-conduction"
        } else if self.spectral(learned) {
            if !self.obstacle {
                "empty-channel-spectral"
            } else if self.raster_lift {
                "raster-green-spectral"
            } else if self.using_rbf {
                "rbf-square-lift"
            } else {
                "learned-square-lift"
            }
        } else if self.invariant_pressure_duct(learned) {
            "pressure-invariant-channel"
        } else if learned && self.case.inlet == Inlet::Pressure {
            "pressure-ports-coarse-inverse"
        } else if learned && self.case.is_volumetric() {
            "volume-coarse-inverse"
        } else if learned && (!self.obstacle || self.reference_square) {
            "learned-coarse-iterative"
        } else {
            "numerical-iterative"
        }
        .into()
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Solver {
    pub fn thermal_slice_buffer(&self) -> Option<&wgpu::Buffer> {
        self.thermal.as_ref().map(|t| &t.slice)
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl Solver {
    pub fn validate_case_json(json: &str) -> Result<String, JsValue> {
        let case = FlowCase::parse(json).map_err(|e| JsValue::from_str(&e))?;
        serde_json::to_string(&case).map_err(|e| JsValue::from_str(&e.to_string()))
    }
    pub async fn from_case_json(json: &str) -> Result<Solver, JsValue> {
        let case = FlowCase::parse(json).map_err(|e| JsValue::from_str(&e))?;
        Solver::from_case(&case)
            .await
            .map_err(|e| JsValue::from_str(&e))
    }
    pub fn use_rbf(&mut self, enabled: bool) -> Result<(), JsValue> {
        self.select_rbf(enabled).map_err(|e| JsValue::from_str(&e))
    }
    pub fn gpu_device(&self) -> JsValue {
        self.device.as_webgpu().unwrap().clone().into()
    }
    pub fn thermal_slice_buffer(&self) -> JsValue {
        self.thermal.as_ref().map_or(JsValue::NULL, |t| {
            t.slice.as_webgpu().unwrap().clone().into()
        })
    }
    pub fn slice_buffer(&self) -> JsValue {
        self.pixels.as_webgpu().unwrap().clone().into()
    }
    pub async fn create() -> Result<Solver, JsValue> {
        Solver::new().await.map_err(|e| JsValue::from_str(&e))
    }
    pub async fn create_full_span() -> Result<Solver, JsValue> {
        Solver::with_full_span(true)
            .await
            .map_err(|e| JsValue::from_str(&e))
    }
    pub async fn frames(
        &mut self,
        speed: f32,
        layer: u32,
        learned: bool,
        count: u32,
    ) -> Result<Vec<f32>, JsValue> {
        self.advance_batch(speed, layer, learned, count)
            .await
            .map_err(|e| JsValue::from_str(&e))
    }
    pub async fn frame(
        &mut self,
        speed: f32,
        layer: u32,
        learned: bool,
    ) -> Result<Vec<f32>, JsValue> {
        self.advance(speed, layer, learned)
            .await
            .map_err(|e| JsValue::from_str(&e))
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    async fn snapshot(solver: &Solver) -> Vec<[f32; 4]> {
        let read = solver.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test slice"),
            size: SLICE_BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = solver.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&solver.pixels, 0, &read, 0, SLICE_BYTES);
        solver.queue.submit([encoder.finish()]);
        let slice = read.slice(..);
        let (tx, rx) = futures_channel::oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        solver
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        rx.await.unwrap().unwrap();
        let data = slice.get_mapped_range().unwrap();
        bytemuck::cast_slice(&data).to_vec()
    }

    #[test]
    fn failed_projection_preserves_last_accepted_fields_and_time() {
        pollster::block_on(async {
            let case = FlowCase {
                density_kg_m3: 1e37,
                ..Default::default()
            };
            let mut solver = Solver::from_case(&case).await.unwrap();
            solver.step = 60;
            solver.advance(0.0001, 4, true).await.unwrap();
            let prior = snapshot(&solver).await;
            let metrics = solver.flow_metrics();
            // The sudden imposed acceleration overflows the displayed pressure
            // in Pa. This exercises a failure after dispatch, not input validation.
            let message = solver.advance_batch(1.5, 4, true, 4).await.unwrap_err();
            assert!(message.contains("last accepted step"));
            assert_eq!(solver.step, 61);
            assert_eq!(metrics, solver.flow_metrics());
            assert_eq!(prior, snapshot(&solver).await);
            solver.advance(0.0001, 4, true).await.unwrap();
        });
    }
    #[test]
    fn span_reduction_matches_3d_speed_and_pressure() {
        pollster::block_on(async {
            let mut plane = Solver::new().await.unwrap();
            let mut full = Solver::with_full_span(true).await.unwrap();
            let mut drag = [0.; 2];
            for _ in 0..240 {
                drag[0] = plane.advance(1., 4, true).await.unwrap()[0];
                drag[1] = full.advance(1., 4, true).await.unwrap()[0];
            }
            assert!(
                (drag[0] - drag[1]).abs() < 0.001 * drag[1].abs(),
                "{drag:?}"
            );
            let a = snapshot(&plane).await;
            let b = snapshot(&full).await;
            for channel in [0, 1] {
                let squared_error: f64 = a
                    .iter()
                    .zip(&b)
                    .map(|(a, b)| f64::from(a[channel] - b[channel]).powi(2))
                    .sum();
                let ref_energy: f64 = b.iter().map(|p| f64::from(p[channel]).powi(2)).sum();
                let relative = (squared_error / ref_energy).sqrt();
                eprintln!("channel {channel} rel L2 {relative} drag {drag:?}");
                assert!(relative < 0.01);
            }
        });
    }
    // The block occupies five x cells, four y cells and three of eight z layers.
    fn block_3d() -> FlowCase {
        let mut solid_runs = vec![];
        for z in 2..5 {
            for y in 17..21 {
                solid_runs.push([(z * NY + y) * NX + 25, 5]);
            }
        }
        FlowCase {
            geometry: Geometry::VoxelBody { solid_runs },
            span: Span::Full,
            ..Default::default()
        }
    }

    #[test]
    fn finite_span_block_has_slice_dependent_fields_and_slice_independent_forces() {
        pollster::block_on(async {
            let case = block_3d();
            let mut outer = Solver::from_case(&case).await.unwrap();
            let mut inner = Solver::from_case(&case).await.unwrap();
            assert_eq!(outer.pressure_path(true), "volume-coarse-inverse");
            assert_eq!(outer.pressure_path(false), "numerical-iterative");
            assert!(outer.select_rbf(true).is_err());
            for _ in 0..4 {
                let a = outer.advance_batch(0.7, 0, true, 4).await.unwrap();
                let b = inner.advance_batch(0.7, 3, true, 4).await.unwrap();
                for (u, v) in a.chunks_exact(7).zip(b.chunks_exact(7)) {
                    for j in 0..4 {
                        assert!(
                            (u[j] - v[j]).abs() < 3e-6,
                            "global metric {j} varies by slice"
                        );
                    }
                    assert!(u[4] <= outer.divergence_tolerance_per_s());
                }
            }
            let a = snapshot(&outer).await;
            let b = snapshot(&inner).await;
            assert!(a.iter().all(|c| c[3] == 0.));
            assert_eq!(b.iter().filter(|c| c[3] == 1.).count(), 20);
            let difference = a
                .iter()
                .zip(&b)
                .filter(|(_, p)| p[3] == 0.)
                .map(|(p, q)| (p[1] - q[1]).abs())
                .fold(0., f32::max);
            assert!(difference > 1e-4, "span layers have identical flow fields");
            let step = outer.step;
            let before = outer.flow_metrics();
            outer.select_slice(3).unwrap();
            assert_eq!(step, outer.step);
            assert_eq!(outer.flow_metrics(), before);
            let selected = snapshot(&outer).await;
            assert!(selected
                .iter()
                .zip(&b)
                .all(|(p, q)| p[3] == q[3] && (p[1] - q[1]).abs() < 1e-5));
            outer.select_slice(0).unwrap();
            assert_eq!(snapshot(&outer).await, a);
            assert!(outer.select_slice(NZ).is_err());
            let flows = outer.flow_metrics();
            let expected = 0.7 * 16. / 60. * 0.4;
            assert!((flows[1] - expected).abs() < 1e-6 && (flows[1] - flows[2]).abs() < 0.003);
        });
    }

    #[test]
    fn voxel_traction_integrates_pressure_and_viscosity_on_all_faces() {
        pollster::block_on(async {
            let case = block_3d();
            let solver = Solver::from_case(&case).await.unwrap();
            // Manufactured diagnostic fields exercise the reduction independently of time stepping.
            let press: Vec<f32> = (0..NX * NY * NZ)
                .map(|i| -(i.rem_euclid(NX) as f32))
                .collect();
            let velocity = vec![[1f32, 0., 0., 0.]; press.len()];
            solver
                .queue
                .write_buffer(&solver.pressure, 0, bytemuck::cast_slice(&press));
            solver
                .queue
                .write_buffer(&solver.velocity, 0, bytemuck::cast_slice(&velocity));
            solver.queue.write_buffer(
                &solver.params,
                0,
                bytemuck::cast_slice(&solver.parameters(1., 0, 60, false)),
            );
            let mut enc = solver.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, &solver.bind, &[]);
                solver.dispatch(&mut pass, Kernel::Slice);
                solver.dispatch(&mut pass, Kernel::Summarize);
            }
            enc.copy_buffer_to_buffer(&solver.pixels, SLICE_BYTES, &solver.read, 0, 16);
            solver.queue.submit([enc.finish()]);
            let measured = solver.read_floats(16).await.unwrap();
            let front_back = 6. * case.cell_size_m * 4. * 3.;
            let tangential = 2. * case.kinematic_viscosity_m2_s * (2. * 5. * 3. + 2. * 5. * 4.);
            let expected = case.density_kg_m3 * (front_back + tangential) / NZ as f32;
            assert!(
                (measured[0] - expected).abs() < 1e-6,
                "force {} vs {expected}",
                measured[0]
            );
        });
    }

    #[test]
    fn polygon_mask_drives_the_gpu_in_both_span_layouts() {
        pollster::block_on(async {
            for span in [Span::Plane, Span::Full] {
                let case = FlowCase {
                    geometry: Geometry::Polygon {
                        vertices_m: vec![[0.2, 0.15], [0.33, 0.21], [0.25, 0.27]],
                    },
                    inlet: Inlet::Parabolic,
                    wall: Wall::NoSlip,
                    span,
                    ..Default::default()
                };
                let mut solver = Solver::from_case(&case).await.unwrap();
                assert_eq!(
                    solver.pressure_path(true),
                    if span == Span::Plane {
                        "raster-green-spectral"
                    } else {
                        "numerical-iterative"
                    }
                );
                assert!(solver.select_rbf(true).is_err());
                let speed = case.inlet_speed_m_s;
                let steps = solver.advance_batch(speed, 4, true, 3).await.unwrap();
                for m in steps.chunks_exact(7) {
                    assert!(m[4] <= solver.divergence_tolerance_per_s());
                }
                let slice = snapshot(&solver).await;
                assert!(slice
                    .iter()
                    .zip(case.solid_mask())
                    .all(|(pixel, mask)| pixel[3] == mask as f32));
                let [_, inlet, outlet]: [f32; 3] = solver.flow_metrics().try_into().unwrap();
                let target: f32 = (0..NY)
                    .map(|y| {
                        let eta = (y as f32 + 0.5) / NY as f32;
                        6. * eta * (1. - eta) * 0.01 * speed * 3. / 60.
                    })
                    .sum();
                assert!((inlet - target).abs() < 1e-6);
                assert!((inlet - outlet).abs() < 0.002);
            }
        });
    }

    #[test]
    fn geometric_and_temporal_scaling_preserve_dimensionless_solution() {
        pollster::block_on(async {
            // 4x length, 2x velocity, 8x viscosity and 2x time preserve Re and CFL.
            let base = FlowCase::default();
            let scaled = FlowCase {
                geometry: Geometry::Block {
                    x_min_m: 0.88,
                    x_max_m: 1.20,
                    y_min_m: 0.68,
                    y_max_m: 1.,
                },
                cell_size_m: 4. * base.cell_size_m,
                time_step_s: 2. * base.time_step_s,
                kinematic_viscosity_m2_s: 8. * base.kinematic_viscosity_m2_s,
                inlet_speed_m_s: 2. * base.inlet_speed_m_s,
                ..base.clone()
            };
            let mut a = Solver::from_case(&base).await.unwrap();
            let mut b = Solver::from_case(&scaled).await.unwrap();
            assert_eq!(b.pressure_path(true), a.pressure_path(true));
            assert!(
                (a.divergence_tolerance_per_s() - 2. * b.divergence_tolerance_per_s()).abs() < 1e-7
            );
            for _ in 0..12 {
                let results_a = a.advance_batch(1., 4, true, 8).await.unwrap();
                let results_b = b.advance_batch(2., 4, true, 8).await.unwrap();
                for (m, n) in results_a.chunks_exact(7).zip(results_b.chunks_exact(7)) {
                    assert!((16. * m[0] - n[0]).abs() < 3e-4);
                    for i in 1..=2 {
                        assert!((4. * m[i] - n[i]).abs() < 3e-4);
                    }
                    assert!((2. * m[3] - n[3]).abs() < 3e-4);
                }
            }
            let ma = a.flow_metrics();
            let mb = b.flow_metrics();
            assert!((ma[0] * 4. - mb[0]).abs() < 3e-4);
            for i in 1..=2 {
                assert!((ma[i] * 8. - mb[i]).abs() < 1e-5);
            }
        });
    }
    #[test]
    fn case_pressure_offset_density_and_section_flow_are_dimensional() {
        pollster::block_on(async {
            // Same kinematic flow. Physical pressure differences and force must scale with rho.
            let mut one = Solver::new().await.unwrap();
            let doubled = FlowCase {
                density_kg_m3: 2.,
                outlet_pressure_pa: 12.5,
                ..Default::default()
            };
            let mut two = Solver::from_case(&doubled).await.unwrap();
            let a = one.advance_batch(1., 4, true, 8).await.unwrap();
            let b = two.advance_batch(1., 4, true, 8).await.unwrap();
            for (m, n) in a.chunks_exact(7).zip(b.chunks_exact(7)) {
                assert!((n[0] - 2. * m[0]).abs() < 2e-5);
                for i in 1..=2 {
                    assert!((n[i] - 2. * m[i] - 12.5).abs() < 2e-5);
                }
                assert!((m[3] - n[3]).abs() < 2e-6);
            }
            let fa = one.flow_metrics();
            let fb = two.flow_metrics();
            assert!((fb[0] - 2. * fa[0]).abs() < 2e-5);
            assert!((fa[1] - 0.4 * 8. / 60.).abs() < 1e-6);
            assert!((fb[2] - fa[2]).abs() < 2e-6);
            assert!((fa[1] - fa[2]).abs() < 2e-3);
        });
    }
    #[test]
    fn empty_slip_channel_recovers_uniform_inlet() {
        pollster::block_on(async {
            let mut solver = Solver::new().await.unwrap();
            solver.obstacle = false;
            let mut frame = Vec::new();
            for _ in 0..80 {
                frame = solver.advance(1., 4, true).await.unwrap();
            }
            assert!(frame[0].abs() < 1e-6);
            assert!((frame[3] - 1.).abs() < 0.005, "peak velocity {}", frame[3]);
            assert!(frame[4] <= DIV_TOL);
            assert!(
                frame[1].abs().max(frame[2].abs()) < 0.05,
                "pressure range {:?}",
                &frame[1..3]
            );
        });
    }
}
