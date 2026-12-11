//! Shared native/WebGPU pressure projection on nonconforming Cartesian leaves.
use crate::local_mesh::{
    build_mesh, Leaf, LocalMacCase, LocalMesh, LocalMomentumScheme, MeshReport,
    EXTERIOR, MAX_INCOMPRESSIBLE_MACH,
};
use crate::{local_momentum, read_gpu_floats, solver_revision};
use serde::Serialize;
use wgpu::util::DeviceExt;
use wgpu::BufferUsages as U;

#[path = "local_pressure.rs"]
mod gaussian;
#[path = "local_steady.rs"]
mod steady;

const TILE: u32 = 64;
const CELL_STATE_BYTES: u64 = 160;
const FACE_STATE_BYTES: u64 = 32;
const VECTOR_BYTES: u64 = 16;
const PRESSURE_CHUNKS: [u32; 6] = [24, 48, 96, 144, 144, 144];
const MAX_TIME_STEP_GROWTH: f32 = 1.2;
const MAX_TIME_STEP_RETRIES: u32 = 8;

#[derive(Clone, Copy)]
#[repr(usize)]
enum Kernel {
    Center,
    Slopes,
    Flux,
    Acceleration,
    Predict,
    InterfaceSlopes,
    AlignPressure,
    InitPressure,
    StartCg,
    Apply,
    Alpha,
    Update,
    Beta,
    Direction,
    Project,
    Check,
    Maximum,
    Commit,
    Snapshot,
    Ports,
    RestrictPressure,
    CoarsePressure,
    ProlongPressure,
    RestartPressure,
    DualFlux,
    DualBound,
    DualSlopes,
}

const ENTRIES: [&str; 27] = [
    "center_velocity",
    "limit_slopes",
    "face_momentum",
    "cell_acceleration",
    "predict_faces",
    "interface_slopes",
    "align_interface_pressure",
    "pressure_start",
    "start_cg",
    "apply_pressure",
    "pressure_alpha",
    "step_pressure",
    "pressure_beta",
    "pressure_direction",
    "project_faces",
    "check_leaves",
    "check_maximum",
    "accept_step",
    "snapshot",
    "port_fluxes",
    "restrict_pressure",
    "solve_coarse_pressure",
    "prolong_pressure",
    "restart_pressure",
    "dual_flux",
    "dual_bound",
    "dual_slopes",
];

#[derive(Clone, Copy, Default, Serialize)]
pub(super) struct StepMetrics {
    max_abs_divergence_s_inv: f32,
    momentum_transport_number: f32,
    maximum_normal_speed_m_s: f32,
}

pub struct LocalMacPlan {
    case: LocalMacCase,
    mesh: LocalMesh,
    gaussian: Option<Vec<u32>>,
    dual: Option<local_momentum::Geometry>,
    cut_transport_edges: Option<u32>,
}

impl LocalMacPlan {
    /// @entry Freeze the validated geometry before reserving a device or starting time stepping.
    pub fn prepare(stl: &[u8], case_json: &str) -> Result<Self, String> {
        let case: LocalMacCase = serde_json::from_str(case_json).map_err(|e| e.to_string())?;
        let surface = crate::stl::oriented_cut_surface(stl, case.scale_to_m)?;
        Self::from_surface(stl, &surface, case, false)
    }

    pub(super) fn from_surface(
        source: &[u8],
        surface: &crate::stl::CutSurface,
        mut case: LocalMacCase,
        planar: bool,
    ) -> Result<Self, String> {
        if case.inlet_pressure_pa.is_some() && !planar {
            return Err("local MAC inlet_pressure_pa currently requires the planar solver".into());
        }
        if case.dual_momentum && !case.uses_legacy_momentum_reconstruction() {
            case.momentum_scheme.get_or_insert(LocalMomentumScheme::LinearUpwind);
        }
        let mesh = build_mesh(surface, source, &case, planar)?;
        if !mesh.report.blockers.is_empty() {
            return Err(mesh.report.blockers.join(". "));
        }
        let mut dual = if case.dual_momentum {
            Some(local_momentum::build(surface, &case, &mesh)?)
        } else {
            None
        };
        let cut_transport_edges = if case.cut_transport_correction {
            if mesh.report.refined_parents == 0 {
                return Err("cut_transport_correction requires a two-level MAC mesh".into());
            }
            let graph = dual.as_mut().ok_or("cut_transport_correction requires dual_momentum")?;
            Some(graph.append_cut_transport(&mesh, case.has_subgrid_stress()))
        } else {
            None
        };
        Ok(Self {
            dual,
            case,
            mesh,
            gaussian: None,
            cut_transport_edges,
        })
    }

    pub(super) fn mesh(&self) -> &LocalMesh {
        &self.mesh
    }

    pub(super) fn with_planar_parabolic_inlet(mut self) -> Result<Self, String> {
        let y = &self.case.cell_edges_m[1];
        let mut inlet = Vec::new();
        for (index, face) in self.mesh.faces.iter().enumerate() {
            if face.incidence[0] != EXTERIOR {
                continue;
            }
            let j = y.partition_point(|&edge| edge < face.center[1]);
            if j == 0 || j == y.len() ||
                (face.measure[0] - (y[j] - y[j - 1])).abs() > 1e-5 * face.measure[0] {
                return Err("parabolic inlet requires open strips aligned to the XY grid".into());
            }
            inlet.push((j, index));
        }
        inlet.sort_unstable();
        let Some(&(first, _)) = inlet.first() else { return Err("missing planar inlet".into()) };
        if !inlet.iter().enumerate().all(|(k, &(j, _))| j == first + k) {
            return Err("parabolic inlet requires one contiguous opening".into());
        }
        let origin = f64::from(y[first - 1]);
        let height = f64::from(y[inlet.last().unwrap().0]) - origin;
        for (j, index) in inlet {
            let [a, b] = [y[j - 1], y[j]].map(|edge| (f64::from(edge) - origin) / height);
            // Exact strip average of the unit-mean parabola 6 y (1-y).
            self.mesh.faces[index].measure[2] = (3. * (a + b) - 2. * (a*a + a*b + b*b)) as f32;
        }
        Ok(self)
    }

    /// @entry Enable an experimental coarse pressure guess for the frozen geometry.
    pub fn with_gaussian_pressure(mut self) -> Result<Self, String> {
        self.gaussian = Some(gaussian::build(&self.case, &self.mesh)?);
        Ok(self)
    }

    pub async fn start(self) -> Result<LocalMac, String> {
        LocalMac::on_gpu(
            self.case,
            self.mesh,
            self.gaussian.as_deref(),
            self.dual.as_ref(),
            self.cut_transport_edges,
        )
        .await
    }
}

pub struct LocalMac {
    case: LocalMacCase,
    mesh: LocalMesh,
    device: wgpu::Device,
    queue: wgpu::Queue,
    device_name: String,
    params: wgpu::Buffer,
    face_data: wgpu::Buffer,
    scratch: wgpu::Buffer,
    readback: wgpu::Buffer,
    bind: wgpu::BindGroup,
    pipelines: [Option<wgpu::ComputePipeline>; ENTRIES.len()],
    cell_groups: u32,
    face_groups: u32,
    dual_edges: u32,
    cut_transport_edges: Option<u32>,
    buffer_bytes: u64,
    step: u32,
    time_s: f64,
    last_step_s: f32,
    time_step_retries: u32,
    peak_divergence_gate_ratio: f32,
    last: StepMetrics,
    peak: StepMetrics,
    projection_iterations_dispatched: u32,
    check_readbacks: u32,
    gaussian_enabled: bool,
}

impl LocalMac {
    async fn on_gpu(
        case: LocalMacCase,
        mesh: LocalMesh,
        gaussian: Option<&[u32]>,
        dual: Option<&local_momentum::Geometry>,
        cut_transport_edges: Option<u32>,
    ) -> Result<Self, String> {
        let adapter = wgpu::Instance::default()
            .request_adapter(&Default::default())
            .await
            .map_err(|e| e.to_string())?;
        let info = adapter.get_info();
        let device_name = format!(
            "{:?} · {}",
            info.backend,
            if info.name.is_empty() {
                "GPU"
            } else {
                &info.name
            }
        );
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await
            .map_err(|e| e.to_string())?;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let cell_words: Vec<u32> = mesh
            .cells
            .iter()
            .flat_map(|c| {
                [
                    c.center_volume,
                    c.width_inv_diagonal,
                    c.cut_normal_area,
                    c.wall_conductance,
                ]
                .into_iter()
                .flatten()
                .map(f32::to_bits)
                .chain(c.links)
            })
            .collect();
        let face_words: Vec<u32> = mesh
            .faces
            .iter()
            .flat_map(|f| {
                f.incidence
                    .into_iter()
                    .chain(f.measure.into_iter().chain(f.center).map(f32::to_bits))
            })
            .collect();
        let upload = |label, data: &[u32]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage: U::STORAGE,
            })
        };
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let cells = mesh.cells.len() as u32;
        let faces = mesh.faces.len() as u32;
        let cell_groups = cells.div_ceil(TILE);
        let face_groups = faces.div_ceil(TILE);
        let cell_geometry = upload("local MAC leaves", &cell_words);
        let face_geometry = upload("local MAC shared faces", &face_words);
        let links = upload("local MAC cell-face incidence", &mesh.links);
        let cell_data = buffer(
            "local MAC cell fields",
            u64::from(cells) * CELL_STATE_BYTES,
            U::STORAGE,
        );
        let face_data = buffer(
            "local MAC face fields",
            u64::from(faces) * FACE_STATE_BYTES,
            U::STORAGE | U::COPY_SRC,
        );
        let coarse_slots = if gaussian.is_some() {
            2 * gaussian::COUNT as u32
        } else {
            0
        };
        let scratch = buffer(
            "local MAC reductions and output",
            u64::from(cells.max(cell_groups + 2 + coarse_slots)) * VECTOR_BYTES,
            U::STORAGE | U::COPY_SRC,
        );
        let params = buffer(
            "local MAC parameters",
            4 * VECTOR_BYTES,
            U::UNIFORM | U::COPY_DST,
        );
        let readback = buffer(
            "local MAC staging",
            u64::from(cells + 1).max(2) * VECTOR_BYTES,
            U::MAP_READ | U::COPY_DST,
        );
        let gaussian_weights = upload("local MAC Gaussian coarse space", gaussian.unwrap_or(&[0]));
        if dual.is_some_and(|d| {
            (d.words.len() as u64) * 4 > u64::from(device.limits().max_storage_buffer_binding_size)
        }) {
            return Err("cut-face momentum graph exceeds the adapter storage binding limit".into());
        }
        let dual_weights = upload(
            "local MAC cut momentum flux graph",
            dual.map_or(&[0], |d| d.words.as_slice()),
        );
        let bindings = [
            &cell_geometry,
            &face_geometry,
            &links,
            &cell_data,
            &face_data,
            &scratch,
            &params,
            &gaussian_weights,
            &dual_weights,
        ];
        let buffer_bytes = bindings.iter().map(|b| b.size()).sum::<u64>() + readback.size();
        let entries: Vec<_> = bindings
            .iter()
            .enumerate()
            .map(|(slot, _)| wgpu::BindGroupLayoutEntry {
                binding: slot as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if slot == 6 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage {
                            read_only: slot < 3 || slot == 7,
                        }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("local MAC fields"),
            entries: &entries,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("local MAC fields"),
            layout: &layout,
            entries: &bindings
                .iter()
                .enumerate()
                .map(|(slot, b)| wgpu::BindGroupEntry {
                    binding: slot as u32,
                    resource: b.as_entire_binding(),
                })
                .collect::<Vec<_>>(),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("local MAC pipeline"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let x = &case.cell_edges_m[0];
        let outlet_x = x[x.len() - 1];
        let gradient = case.inlet_pressure_pa.map_or(0., |p| {
            (p - case.outlet_pressure_pa) / (outlet_x - x[0])
        });
        let drive = gradient / case.density_kg_m3;
        if !drive.is_finite() {
            return Err("non-finite pressure-driven acceleration".into());
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("local MAC projection and transport"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "const SUBGRID_STRESS: bool = {};\nconst WALE_CW_SQUARED: f32 = {:e};\nconst SMAGORINSKY_CS_SQUARED: f32 = {:e};\nconst CUT_CENTROIDS: bool = {};\nconst CENTERED_MOMENTUM: bool = {};\nconst LINEAR_UPWIND: bool = {};\nconst CUT_TRANSPORT_CORRECTION: bool = {};\nconst PLANAR_MOMENTUM: bool = {};\nconst PRESSURE_INLET: bool = {};\nconst DRIVE_ACCELERATION: f32 = {:e};\nconst PRESSURE_GRADIENT: f32 = {:e};\nconst OUTLET_X: f32 = {:e};\n{}\n{}",
                    case.has_subgrid_stress(),
                    case.wale_coefficient.unwrap_or_default().powi(2),
                    case.smagorinsky_coefficient.unwrap_or_default().powi(2),
                    case.fits_momentum_gradients(),
                    case.momentum_scheme == Some(LocalMomentumScheme::Linear),
                    case.momentum_scheme == Some(LocalMomentumScheme::LinearUpwind),
                    case.cut_transport_correction,
                    case.cell_edges_m[2].len() == 2,
                    case.inlet_pressure_pa.is_some(),
                    drive,
                    gradient,
                    outlet_x,
                    include_str!("local_mac.wgsl"),
                    include_str!("local_momentum_advection.wgsl")
                )
                .into(),
            ),
        });
        let pipelines = std::array::from_fn(|i| {
            let entry = ENTRIES[i];
            let needed = if i == Kernel::DualSlopes as usize {
                case.fits_momentum_gradients()
            } else if i >= Kernel::DualFlux as usize {
                dual.is_some()
            } else {
                gaussian.is_some() || i < Kernel::RestrictPressure as usize
            };
            needed.then(|| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
        });
        if let Some(e) = scope.pop().await {
            return Err(e.to_string());
        }
        let initial_step_s = case.time_step_s;
        let result = Self {
            case,
            mesh,
            device,
            queue,
            device_name,
            params,
            face_data,
            scratch,
            readback,
            bind,
            pipelines,
            cell_groups,
            face_groups,
            dual_edges: dual.map_or(0, |d| d.edge_count),
            cut_transport_edges,
            buffer_bytes,
            step: 0,
            time_s: 0.,
            last_step_s: initial_step_s,
            time_step_retries: 0,
            peak_divergence_gate_ratio: 0.,
            last: StepMetrics::default(),
            peak: StepMetrics::default(),
            projection_iterations_dispatched: 0,
            check_readbacks: 0,
            gaussian_enabled: gaussian.is_some(),
        };
        result.write_parameters(0., initial_step_s);
        Ok(result)
    }

    fn divergence_tolerance(&self, dt: f32) -> f32 {
        self.case.max_fractional_volume_imbalance_per_step / dt.max(self.case.time_step_s)
    }

    fn write_parameters(&self, inlet: f32, dt: f32) {
        let physical = [
            dt,
            self.case.kinematic_viscosity_m2_s,
            self.case.density_kg_m3 / dt,
            self.divergence_tolerance(dt),
        ];
        let boundary = [inlet, self.case.outlet_pressure_pa, 0., 0.];
        let sizes = [
            self.mesh.cells.len() as u32,
            self.mesh.faces.len() as u32,
            self.cell_groups,
            if self.gaussian_enabled {
                gaussian::COUNT as u32
            } else {
                0
            },
        ];
        let words: [u32; 16] = std::array::from_fn(|i| match i {
            0..=3 => sizes[i],
            4..=7 => physical[i - 4].to_bits(),
            10 => self.dual_edges,
            11 => u32::from(self.case.dual_reconstruction),
            12 => (dt / self.case.time_step_s).to_bits(),
            13 => (self.case.density_kg_m3 / self.case.time_step_s).to_bits(),
            8..=9 => boundary[i - 8].to_bits(),
            _ => 0,
        });
        self.queue
            .write_buffer(&self.params, 0, bytemuck::cast_slice(&words));
    }

    fn dispatch(&self, pass: &mut wgpu::ComputePass<'_>, kernel: Kernel, groups: u32) {
        pass.set_pipeline(
            self.pipelines[kernel as usize]
                .as_ref()
                .expect("enabled local MAC kernel"),
        );
        pass.dispatch_workgroups(groups, 1, 1);
    }

    pub fn accepted_steps(&self) -> u32 {
        self.step
    }

    /// @entry Advance one accepted physical step. Trial velocities and pressure
    /// stay separate until the real GPU divergence, CFL and finite checks pass.
    pub async fn advance(&mut self) -> Result<(), String> {
        self.advance_with_limit(f32::MAX).await
    }

    /// @entry Advance to a physical output time independently of step count.
    pub async fn advance_until(&mut self, time_s: f64) -> Result<(), String> {
        let rounding_s = time_s.abs().max(f64::from(self.case.time_step_s)) * f64::from(f32::EPSILON);
        if !time_s.is_finite() || time_s < self.time_s - rounding_s || time_s < 0. {
            return Err("physical output time must be finite and at or after the accepted time".into());
        }
        while time_s - self.time_s > rounding_s {
            self.advance_with_limit((time_s - self.time_s) as f32).await?;
        }
        Ok(())
    }

    async fn advance_with_limit(&mut self, end_step_limit_s: f32) -> Result<(), String> {
        let next = self
            .step
            .checked_add(1)
            .ok_or("local MAC step counter overflow")?;
        let adaptive = self.case.adaptive_time_step;
        let base_dt = self.case.time_step_s;
        let ramp_steps = (self.time_s / f64::from(base_dt)) as f32;
        let ramp = (ramp_steps / self.case.inlet_ramp_steps.max(1) as f32).min(1.);
        let inlet = self.case.inlet_speed_m_s
            * if self.case.inlet_ramp_steps == 0 {
                1.
            } else {
                ramp
            };
        let mut dt = base_dt;
        if let Some(control) = adaptive.filter(|_| self.step > 0) {
            let factor = (control.target_cfl / self.last.momentum_transport_number.max(1e-6))
                .min(MAX_TIME_STEP_GROWTH);
            dt = (self.last_step_s * factor).clamp(control.min_step_s, control.max_step_s);
        }
        // A final shortened step aligns frame times even below the controller's floor.
        dt = dt.min(end_step_limit_s);
        if !dt.is_normal() || !(self.case.density_kg_m3 / dt).is_finite() || !(dt / base_dt).is_normal() {
            return Err("physical output interval is too small for a local MAC step".into());
        }
        for attempt in 0..=MAX_TIME_STEP_RETRIES {
            let Some(cfl) = self.try_step(next, inlet, dt).await? else { return Ok(()); };
            self.time_step_retries += u32::from(adaptive.is_some());
            if let Some(control) = adaptive.filter(|c| attempt < MAX_TIME_STEP_RETRIES && dt > c.min_step_s) {
                dt = (dt * (control.target_cfl / cfl)).max(control.min_step_s);
            } else {
                return Err(format!("local MAC step {next} rejected actual momentum CFL {cfl:.6} above 1"));
            }
        }
        unreachable!("the final CFL attempt must return");
    }

    async fn try_step(&mut self, next: u32, inlet: f32, dt: f32) -> Result<Option<f32>, String> {
        let tolerance = self.divergence_tolerance(dt);
        self.write_parameters(inlet, dt);
        let mut divergence = 0.;
        for (batch, iterations) in PRESSURE_CHUNKS.into_iter().enumerate() {
            let mut encoder = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, &self.bind, &[]);
                if batch == 0 {
                    self.dispatch(&mut pass, Kernel::Center, self.cell_groups);
                    self.dispatch(&mut pass, Kernel::Slopes, self.cell_groups);
                    if self.case.fits_momentum_gradients() {
                        self.dispatch(&mut pass, Kernel::DualSlopes, self.face_groups);
                    }
                    if self.dual_edges > 0 {
                        self.dispatch(&mut pass, Kernel::DualFlux, self.dual_edges.div_ceil(TILE));
                    }
                    for (stage, groups) in [
                        (Kernel::Flux, self.face_groups),
                        (Kernel::Acceleration, self.cell_groups),
                        (Kernel::Predict, self.face_groups),
                        (Kernel::InterfaceSlopes, self.cell_groups),
                        (Kernel::AlignPressure, self.face_groups),
                        (Kernel::InitPressure, self.cell_groups),
                    ] {
                        self.dispatch(&mut pass, stage, groups);
                    }
                    if self.gaussian_enabled {
                        for (stage, groups) in [
                            (Kernel::RestrictPressure, gaussian::COUNT as u32),
                            (Kernel::CoarsePressure, 1),
                            (Kernel::ProlongPressure, self.cell_groups),
                            (Kernel::RestartPressure, self.cell_groups),
                        ] {
                            self.dispatch(&mut pass, stage, groups);
                        }
                    }
                    self.dispatch(&mut pass, Kernel::StartCg, 1);
                }
                for _ in 0..iterations {
                    self.dispatch(&mut pass, Kernel::Apply, self.cell_groups);
                    self.dispatch(&mut pass, Kernel::Alpha, 1);
                    self.dispatch(&mut pass, Kernel::Update, self.cell_groups);
                    self.dispatch(&mut pass, Kernel::Beta, 1);
                    self.dispatch(&mut pass, Kernel::Direction, self.cell_groups);
                }
                self.dispatch(&mut pass, Kernel::Project, self.face_groups);
                if self.dual_edges > 0 {
                    self.dispatch(&mut pass, Kernel::DualBound, self.dual_edges.div_ceil(TILE));
                }
                self.dispatch(&mut pass, Kernel::Check, self.cell_groups);
                self.dispatch(&mut pass, Kernel::Maximum, 1);
            }
            // Keep CG's state adjacent to the checks so both share one map.
            encoder.copy_buffer_to_buffer(
                &self.scratch,
                u64::from(self.cell_groups) * VECTOR_BYTES,
                &self.readback,
                0,
                2 * VECTOR_BYTES,
            );
            self.queue.submit([encoder.finish()]);
            let result = read_gpu_floats(&self.device, &self.readback, 2 * VECTOR_BYTES).await?;
            self.projection_iterations_dispatched += iterations;
            self.check_readbacks += 1;
            let [div, cfl, speed, bad] = [result[4], result[5], result[6], result[7]];
            if bad > 0. || ![div, cfl, speed, bad].into_iter().all(f32::is_finite) {
                return Err(format!(
                    "local MAC step {next} rejected non-finite field or transport"
                ));
            }
            divergence = div;
            if cfl > 1. && div <= tolerance {
                return Ok(Some(cfl));
            }
            if div <= tolerance {
                if let Some(sound) = self.case.sound_speed_m_s {
                    let mach = f64::from(speed) / f64::from(sound);
                    if mach > MAX_INCOMPRESSIBLE_MACH {
                        return Err(format!(
                            "local MAC step {next} rejected projected face speed {speed:.3} m/s: Mach {mach:.3} exceeds {MAX_INCOMPRESSIBLE_MACH} for this incompressible gas case"
                        ));
                    }
                }
                let mut commit = self.device.create_command_encoder(&Default::default());
                {
                    let mut pass = commit.begin_compute_pass(&Default::default());
                    pass.set_bind_group(0, &self.bind, &[]);
                    self.dispatch(
                        &mut pass,
                        Kernel::Commit,
                        self.cell_groups.max(self.face_groups),
                    );
                }
                self.queue.submit([commit.finish()]);
                let fixed_time = self.case.adaptive_time_step.is_none() && dt == self.case.time_step_s &&
                    self.time_s == f64::from(dt) * f64::from(self.step);
                self.step = next;
                self.last_step_s = dt;
                if fixed_time {
                    self.time_s = f64::from(dt) * f64::from(next);
                } else {
                    self.time_s += f64::from(dt);
                }
                self.last = StepMetrics {
                    max_abs_divergence_s_inv: div,
                    momentum_transport_number: cfl,
                    maximum_normal_speed_m_s: speed,
                };
                self.peak.max_abs_divergence_s_inv = self.peak.max_abs_divergence_s_inv.max(div);
                self.peak_divergence_gate_ratio = self.peak_divergence_gate_ratio.max(div / tolerance);
                self.peak.momentum_transport_number = self.peak.momentum_transport_number.max(cfl);
                self.peak.maximum_normal_speed_m_s = self.peak.maximum_normal_speed_m_s.max(speed);
                return Ok(None);
            }
            if result[3] == 0. {
                break;
            }
        }
        Err(format!("local MAC step {next} rejected pressure projection: max divergence {divergence:.8} s^-1 exceeds {tolerance:.8} s^-1"))
    }

    /// @entry Read accepted x-face values on an exact grid plane for validation.
    /// Each row contains the Cartesian face centre (m), open area (m²), and axial speed (m/s).
    pub async fn axial_face_plane(&self, x_m: f32) -> Result<Vec<[f32; 5]>, String> {
        if !self.case.cell_edges_m[0].contains(&x_m) {
            return Err("axial face samples require an exact x grid edge".into());
        }
        let values = self.read_face_state().await?;
        Ok(self
            .mesh
            .faces
            .iter()
            .zip(values.chunks_exact(8))
            .filter(|(f, _)| f.incidence[2] == 0 && f.center[0] == x_m)
            .map(|(f, v)| [f.center[0], f.center[1], f.center[2], f.measure[0], v[4]])
            .collect())
    }

    pub(super) async fn read_face_state(&self) -> Result<Vec<f32>, String> {
        let size = self.face_data.size();
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("local MAC accepted face velocity staging"),
            size,
            usage: U::MAP_READ | U::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.face_data, 0, &staging, 0, size);
        self.queue.submit([encoder.finish()]);
        read_gpu_floats(&self.device, &staging, size).await
    }

    pub(super) async fn read_cells_and_ports(&self) -> Result<Vec<f32>, String> {
        let cell_bytes = self.mesh.cells.len() as u64 * VECTOR_BYTES;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        for (kernel, groups, offset, size) in [
            (Kernel::Snapshot, self.cell_groups, 0, cell_bytes),
            (Kernel::Ports, 1, cell_bytes, VECTOR_BYTES),
        ] {
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, &self.bind, &[]);
                self.dispatch(&mut pass, kernel, groups);
            }
            encoder.copy_buffer_to_buffer(&self.scratch, 0, &self.readback, offset, size);
        }
        self.queue.submit([encoder.finish()]);
        let values =
            read_gpu_floats(&self.device, &self.readback, cell_bytes + VECTOR_BYTES).await?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err("local MAC field export contains a non-finite value".into());
        }
        Ok(values)
    }

    pub(super) fn mesh(&self) -> &LocalMesh {
        &self.mesh
    }

    pub(super) fn device_name(&self) -> &str {
        &self.device_name
    }

    pub(super) fn step_checks(&self) -> (StepMetrics, StepMetrics, u32, u32) {
        (self.last, self.peak, self.projection_iterations_dispatched, self.check_readbacks)
    }

    /// @entry Export accepted velocities and physical pressure on the actual leaves, plus port fluxes.
    pub async fn snapshot_json(&self) -> Result<String, String> {
        self.snapshot_with_steady_json(None).await
    }

    async fn snapshot_with_steady_json(&self, steady: Option<serde_json::Value>) -> Result<String, String> {
        let values = self.read_cells_and_ports().await?;
        let (field, ports) = values.split_at(self.mesh.cells.len() * 4);
        #[derive(Serialize)]
        struct Snapshot<'a> {
            format: &'static str,
            solver_revision: String,
            device: &'a str,
            case: &'a LocalMacCase,
            mesh: &'a MeshReport,
            leaves: &'a [Leaf],
            /// u, v, w in m/s and static pressure in Pa, indexed by the leaf.
            cell_field: &'a [[f32; 4]],
            step: u32,
            time_s: f64,
            #[serde(skip_serializing_if = "Option::is_none")]
            adaptive_time_step: Option<serde_json::Value>,
            divergence_tolerance_s_inv: f32,
            last: StepMetrics,
            peak: StepMetrics,
            inlet_flux_m3_s: f32,
            outlet_flux_m3_s: f32,
            inlet_pressure_area_integral_pa_m2: f32,
            outlet_pressure_area_integral_pa_m2: f32,
            allocated_buffer_bytes: u64,
            projection_iterations_dispatched: u32,
            check_readbacks: u32,
            gaussian_pressure_kernels: usize,
            #[serde(skip_serializing_if = "Option::is_none")]
            steady: Option<serde_json::Value>,
            #[serde(skip_serializing_if = "Option::is_none")]
            cut_transport_edges: Option<u32>,
        }
        serde_json::to_string(&Snapshot {
            format: "lightweight-cfd-local-field-v1",
            solver_revision: solver_revision(),
            device: &self.device_name,
            case: &self.case,
            mesh: &self.mesh.report,
            leaves: &self.mesh.leaves,
            cell_field: bytemuck::cast_slice(field),
            step: self.step,
            steady,
            time_s: self.time_s,
            adaptive_time_step: self.case.adaptive_time_step.map(|_| serde_json::json!({
                "last_step_s": self.last_step_s, "rejected_cfl_trials": self.time_step_retries,
                "peak_divergence_gate_ratio": self.peak_divergence_gate_ratio,
            })),
            divergence_tolerance_s_inv: self.divergence_tolerance(self.last_step_s),
            last: self.last,
            peak: self.peak,
            inlet_flux_m3_s: ports[0],
            outlet_flux_m3_s: ports[2],
            inlet_pressure_area_integral_pa_m2: ports[1],
            outlet_pressure_area_integral_pa_m2: ports[3],
            allocated_buffer_bytes: self.buffer_bytes,
            projection_iterations_dispatched: self.projection_iterations_dispatched,
            check_readbacks: self.check_readbacks,
            cut_transport_edges: self.cut_transport_edges,
            gaussian_pressure_kernels: if self.gaussian_enabled {
                gaussian::COUNT
            } else {
                0
            },
        })
        .map_err(|e| e.to_string())
    }
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
pub async fn solve_local_mac_json(
    stl: &[u8],
    case_json: &str,
    steps: u32,
    gaussian_pressure: Option<bool>,
) -> Result<String, wasm_bindgen::JsValue> {
    let error = |s: String| wasm_bindgen::JsValue::from_str(&s);
    let mut plan = LocalMacPlan::prepare(stl, case_json).map_err(error)?;
    if gaussian_pressure.unwrap_or(false) {
        plan = plan.with_gaussian_pressure().map_err(error)?;
    }
    let mut solver = plan.start().await.map_err(error)?;
    for _ in 0..steps {
        solver.advance().await.map_err(error)?;
    }
    solver.snapshot_json().await.map_err(error)
}

/// @entry Compute a transient snapshot at a physical time on the browser's GPU.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
pub async fn solve_local_mac_until_json(
    stl: &[u8], case_json: &str, time_s: f64, gaussian_pressure: Option<bool>,
) -> Result<String, wasm_bindgen::JsValue> {
    let error = |s: String| wasm_bindgen::JsValue::from_str(&s);
    let mut plan = LocalMacPlan::prepare(stl, case_json).map_err(error)?;
    if gaussian_pressure.unwrap_or(false) {
        plan = plan.with_gaussian_pressure().map_err(error)?;
    }
    let mut solver = plan.start().await.map_err(error)?;
    solver.advance_until(time_s).await.map_err(error)?;
    solver.snapshot_json().await.map_err(error)
}

/// @entry Start the local steady solve from the same JSON case on WebGPU.
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
pub async fn solve_local_mac_steady_json(
    stl: &[u8], case_json: &str, policy_json: &str, gaussian_pressure: Option<bool>,
) -> Result<String, wasm_bindgen::JsValue> {
    let error = |s: String| wasm_bindgen::JsValue::from_str(&s);
    let start = steady::clock_s();
    let mut plan = LocalMacPlan::prepare(stl, case_json).map_err(error)?;
    if gaussian_pressure.unwrap_or(false) {
        plan = plan.with_gaussian_pressure().map_err(error)?;
    }
    plan.start().await.map_err(error)?
        .settle_json(policy_json, steady::clock_s()-start).await.map_err(error)
}
