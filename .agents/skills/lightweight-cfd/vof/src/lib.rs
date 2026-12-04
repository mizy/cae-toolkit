//! Three-dimensional, immiscible water/air VOF on a staggered Cartesian grid.
mod case;
#[cfg(not(target_arch = "wasm32"))]
pub mod cli;
mod entrainment;
mod vehicle;
pub const REVISION: &str = env!("LIGHTWEIGHT_CFD_REVISION");
pub use case::{MomentumScheme, TankCase};
use serde::Serialize;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;
use wgpu::{util::DeviceExt, Buffer, BufferUsages as U};

const PRESSURE_CG: [&str; 7] = [
    "cg_init",
    "cg_rz",
    "cg_apply",
    "cg_alpha",
    "cg_update",
    "cg_beta",
    "cg_direction",
];
const KERNELS: [&str; 10] = [
    "sweep_flux",
    "sweep_fraction",
    "sweep_momentum",
    "predict",
    "rhs",
    "red",
    "black",
    "residual",
    "project",
    "measure",
];
const FLUX: usize = 0;
const FRACTION: usize = 1;
const MOMENTUM: usize = 2;
const PREDICT: usize = 3;
const RHS: usize = 4;
const RED: usize = 5;
const BLACK: usize = 6;
const RESIDUAL: usize = 7;
const PROJECT: usize = 8;
const MEASURE: usize = 9;

#[derive(Serialize, Clone, Default)]
pub struct Metrics {
    pub step: u32,
    pub time_s: f64,
    pub water_m3: f64,
    pub water_out_m3: f64,
    pub water_relative_error: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lower_gas_m3: Option<f64>,
    pub force_x_n: f64,
    pub pressure_impulse_ns: f64,
    pub max_face_speed_m_s: f32,
    pub max_div_dt: f32,
    pub max_courant: f32,
    pub pressure_sweeps: u32,
    pub heights_m: [f64; 4],
    pub front_pressure_pa: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub front_wheel_water_depth_m: Option<f64>,
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct VofTank {
    case: TankCase,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: String,
    groups: Vec<wgpu::BindGroup>,
    kernels: Vec<wgpu::ComputePipeline>,
    a: Buffer,
    b: Buffer,
    base: Buffer,
    meta: Buffer,
    checks: Buffer,
    columns: Buffer,
    backup: Buffer,
    read: Buffer,
    initial_water: f64,
    metrics: Metrics,
}
impl VofTank {
    /// @entry Create either native or browser pipelines from the same SI tank case.
    pub async fn new(case: TankCase) -> Result<Self, String> {
        case.validate()?;
        let adapter = wgpu::Instance::default()
            .request_adapter(&Default::default())
            .await
            .map_err(|e| e.to_string())?;
        let info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(&Default::default())
            .await
            .map_err(|e| e.to_string())?;
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let (field, metadata) = case.initial();
        let size = (field.len() * 16) as u64;
        let [nx, ny, nz] = case.grid;
        let reduced = u64::from(nx * nz) * 32;
        let data_usage = U::STORAGE | U::COPY_SRC | U::COPY_DST;
        let buffer = |label, size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let initialized = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let a = initialized(
            "MAC faces and water fraction",
            bytemuck::cast_slice(&field),
            data_usage,
        );
        let meta = initialized(
            "pressure and material mask",
            bytemuck::cast_slice(&metadata),
            data_usage,
        );
        let b = buffer("next field", size, data_usage);
        let base = buffer(
            "fixed transport velocity and VOF compression flag",
            size,
            data_usage,
        );
        let flux = buffer("shared geometric face flux", size / 2, data_usage);
        let checks = buffer("step checks", 16, data_usage);
        let columns = buffer("water columns and wall load", reduced, data_usage);
        let backup = buffer(
            "accepted batch checkpoint",
            2 * size,
            U::COPY_SRC | U::COPY_DST,
        );
        let read = buffer("readback", 2 * size, U::MAP_READ | U::COPY_DST);
        let entries = (0..8)
            .map(|i| wgpu::BindGroupLayoutEntry {
                binding: i,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if i == 7 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage { read_only: false }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect::<Vec<_>>();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &entries,
        });
        let groups = (0..3u32)
            .map(|axis| {
                let parameter = initialized(
                    "split direction",
                    bytemuck::cast_slice(&[axis, 0, 0, 0]),
                    U::UNIFORM,
                );
                let buffers = [&a, &b, &base, &flux, &meta, &checks, &columns, &parameter];
                let entries = buffers
                    .iter()
                    .enumerate()
                    .map(|(i, v)| wgpu::BindGroupEntry {
                        binding: i as u32,
                        resource: v.as_entire_binding(),
                    })
                    .collect::<Vec<_>>();
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &layout,
                    entries: &entries,
                })
            })
            .collect();
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let [hx, hy, hz] = case.spacing();
        let header=format!("const N=vec3i({nx},{ny},{nz});const H=vec3f({hx:e},{hy:e},{hz:e});const PERIODIC:bool={};\n",case.periodic_xz);
        let mut source = header;
        source += &format!(
            "const SECOND_ORDER_MOMENTUM:bool={};\n",
            case.momentum_scheme == MomentumScheme::MusclMinmod
        );
        for (key, value) in [
            (
                "GAS_HEIGHT",
                case.entrainment.as_ref().map_or(0., |e| e.monitor_height_m),
            ),
            ("G", case.gravity_y),
            ("DT", case.dt_s),
            ("RW", case.water_density),
            ("RA", case.air_density),
            ("MW", case.water_viscosity_pa_s),
            ("MA", case.air_viscosity_pa_s),
            ("OMEGA", 1.76),
        ] {
            source += &format!("const {key}:f32={value:e};\n");
        }
        source += include_str!("tank.wgsl");
        if case.entrainment.is_some() {
            source += include_str!("pressure-cg.wgsl");
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("geometric VOF"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let extra = if case.entrainment.is_some() {
            &PRESSURE_CG[..]
        } else {
            &[]
        };
        let kernels = KERNELS
            .iter()
            .chain(extra)
            .map(|name| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        if let Some(err) = validation.pop().await {
            return Err(err.to_string());
        }
        let initial_water = field.iter().map(|v| f64::from(v[3])).sum::<f64>()
            * case.spacing().map(f64::from).iter().product::<f64>();
        if initial_water <= 0. {
            return Err("initial water volume is zero".into());
        }
        if (case.obstacle_m.is_some() || case.vehicle.is_some())
            && !metadata.iter().any(|m| m[1] > 0.)
        {
            return Err("obstacle is unresolved on this grid".into());
        }
        let mut tank = Self {
            case,
            device,
            queue,
            adapter: format!("{:?} {}", info.backend, info.name),
            a,
            b,
            base,
            meta,
            checks,
            columns,
            read,
            backup,
            groups,
            kernels,
            initial_water,
            metrics: Metrics::default(),
        };
        tank.metrics = tank.measure(0, 0., 0, 0.).await?;
        Ok(tank)
    }
    fn dispatch(&self, enc: &mut wgpu::CommandEncoder, kernel: usize, axis: usize) {
        let mut pass = enc.begin_compute_pass(&Default::default());
        let [nx, ny, nz] = self.case.grid;
        pass.set_pipeline(&self.kernels[kernel]);
        pass.set_bind_group(0, &self.groups[axis], &[]);
        if kernel == MEASURE {
            pass.dispatch_workgroups(nx.div_ceil(8), 1, nz.div_ceil(4));
        } else {
            pass.dispatch_workgroups(nx.div_ceil(8), ny.div_ceil(4), nz.div_ceil(2));
        }
    }
    async fn mapped(&self, bytes: u64) -> Result<Vec<f32>, String> {
        let slice = self.read.slice(..bytes);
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
        let data = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        self.read.unmap();
        Ok(data)
    }
    fn checkpoint(&self, restore: bool) {
        let mut e = self.device.create_command_encoder(&Default::default());
        for (i, v) in [&self.a, &self.meta].iter().enumerate() {
            let offset = v.size() * i as u64;
            if restore {
                e.copy_buffer_to_buffer(&self.backup, offset, v, 0, v.size());
            } else {
                e.copy_buffer_to_buffer(v, 0, &self.backup, offset, v.size());
            }
        }
        self.queue.submit([e.finish()]);
    }
    async fn step(&self, step: u32, previous_out: f64) -> Result<Metrics, String> {
        let mut e = self.device.create_command_encoder(&Default::default());
        e.clear_buffer(&self.checks, 0, None);
        e.copy_buffer_to_buffer(&self.a, 0, &self.base, 0, self.a.size());
        for sweep in 0..3 {
            let axis = (step as usize - 1 + sweep) % 3;
            for kernel in [FLUX, FRACTION, MOMENTUM] {
                self.dispatch(&mut e, kernel, axis);
            }
            e.copy_buffer_to_buffer(&self.b, 0, &self.a, 0, self.a.size());
        }
        self.dispatch(&mut e, PREDICT, 0);
        e.copy_buffer_to_buffer(&self.b, 0, &self.a, 0, self.a.size());
        self.dispatch(&mut e, RHS, 0);
        let mut sweeps = 0;
        loop {
            let batch = if sweeps == 0 { 4 } else { 32 };
            // Each dispatch is a global colour barrier.
            {
                let [nx, ny, nz] = self.case.grid;
                let mut pass = e.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, &self.groups[0], &[]);
                if self.case.entrainment.is_some() {
                    let groups = (self.case.count() as u32).div_ceil(64);
                    let mut dispatch = |name: &str, n: u32| {
                        let k = PRESSURE_CG.iter().position(|entry| *entry == name).unwrap();
                        pass.set_pipeline(&self.kernels[KERNELS.len() + k]);
                        pass.dispatch_workgroups(n, 1, 1);
                    };
                    // Re-anchor to the true pressure residual occasionally in f32.
                    if sweeps == 0 || sweeps % 128 == 4 {
                        dispatch("cg_init", groups);
                        dispatch("cg_rz", 1);
                    }
                    for _ in 0..batch {
                        dispatch("cg_apply", groups);
                        dispatch("cg_alpha", 1);
                        dispatch("cg_update", groups);
                        dispatch("cg_beta", 1);
                        dispatch("cg_direction", groups);
                    }
                } else {
                    for _ in 0..batch {
                        for k in [RED, BLACK] {
                            pass.set_pipeline(&self.kernels[k]);
                            pass.dispatch_workgroups(
                                nx.div_ceil(8),
                                ny.div_ceil(4),
                                nz.div_ceil(2),
                            );
                        }
                    }
                }
            }
            sweeps += batch;
            e.clear_buffer(&self.checks, 8, Some(4));
            self.dispatch(&mut e, RESIDUAL, 0);
            e.copy_buffer_to_buffer(&self.checks, 0, &self.read, 0, 16);
            self.queue.submit([e.finish()]);
            let v = self.mapped(16).await?;
            let flags = v[1].to_bits();
            if !v[0].is_finite() || v[0] > 0.50001 || flags != 0 {
                return Err(format!(
                    "VOF step {step}: CFL {}, fraction/vent flags {flags}",
                    v[0]
                ));
            }
            e = self.device.create_command_encoder(&Default::default());
            if v[2].is_finite() && v[2] <= self.case.max_div_dt {
                self.dispatch(&mut e, PROJECT, 0);
                e.copy_buffer_to_buffer(&self.b, 0, &self.a, 0, self.a.size());
                self.queue.submit([e.finish()]);
                let m = self.measure(step, v[2], sweeps, previous_out).await?;
                if !m.water_relative_error.is_finite()
                    || m.water_relative_error.abs() > 0.001
                    || !m.max_courant.is_finite()
                    || m.max_courant > 0.50001
                    || !m.force_x_n.is_finite()
                {
                    return Err(format!(
                        "VOF step {step}: water error {}, CFL {}",
                        m.water_relative_error, m.max_courant
                    ));
                }
                return Ok(m);
            }
            if sweeps >= 1600 || !v[2].is_finite() {
                return Err(format!(
                    "pressure projection at step {step}: max |div| dt {}, after {sweeps} sweeps",
                    v[2]
                ));
            }
        }
    }
    async fn measure(
        &self,
        step: u32,
        div: f32,
        sweeps: u32,
        previous_out: f64,
    ) -> Result<Metrics, String> {
        let mut e = self.device.create_command_encoder(&Default::default());
        self.dispatch(&mut e, MEASURE, 0);
        e.copy_buffer_to_buffer(&self.columns, 0, &self.read, 0, self.columns.size());
        // MARIN P1 is 21 mm above the bottom, laterally offset 176 mm
        // from the box edge. Sample the first wet column upstream of its raster face.
        let [nx, ny, nz] = self.case.grid;
        let h = self.case.spacing();
        let mut weights = Vec::new();
        if let Some(b) = self.case.obstacle_m {
            let x = ((b[0][0] / h[0] - 0.5).ceil() as i32 - 1).clamp(0, nx as i32 - 1) as u32;
            let y = ((b[0][1] + 0.021) / h[1] - 0.5).clamp(0., (ny - 1) as f32);
            let z = ((b[0][2] + 0.176) / h[2] - 0.5).clamp(0., (nz - 1) as f32);
            for k in 0..2 {
                for j in 0..2 {
                    let row = (y.floor() as u32 + j).min(ny - 1);
                    let layer = (z.floor() as u32 + k).min(nz - 1);
                    let idx = x + nx * (row + ny * layer);
                    e.copy_buffer_to_buffer(
                        &self.meta,
                        u64::from(idx) * 16,
                        &self.read,
                        self.columns.size() + 4 * weights.len() as u64,
                        4,
                    );
                    weights.push(
                        (if j == 0 { 1. - y.fract() } else { y.fract() })
                            * (if k == 0 { 1. - z.fract() } else { z.fract() }),
                    );
                }
            }
        }
        self.queue.submit([e.finish()]);
        let data = self
            .mapped(self.columns.size() + 4 * weights.len() as u64)
            .await?;
        let mut m = Metrics {
            step,
            time_s: f64::from(step) * f64::from(self.case.dt_s),
            max_div_dt: div,
            pressure_sweeps: sweeps,
            ..Default::default()
        };
        if !weights.is_empty() {
            m.front_pressure_pa = Some(
                weights
                    .iter()
                    .zip(&data[data.len() - weights.len()..])
                    .map(|(w, p)| w * p)
                    .sum(),
            );
        }
        let volume = h.map(f64::from).iter().product::<f64>();
        let ncols = (nx * nz) as usize;
        for col in data[..4 * ncols].chunks_exact(4) {
            m.water_m3 += f64::from(col[0]) * volume;
            m.force_x_n += f64::from(col[1]);
            m.max_face_speed_m_s = m.max_face_speed_m_s.max(col[2]);
            m.max_courant = m.max_courant.max(col[3]);
        }
        m.water_out_m3 = previous_out
            + data[4 * ncols..8 * ncols]
                .chunks_exact(4)
                .map(|v| f64::from(v[0]) * volume)
                .sum::<f64>();
        if self.case.entrainment.is_some() {
            let gas_cells: f64 = data[4 * ncols..8 * ncols]
                .chunks_exact(4)
                .map(|c| f64::from(c[1]))
                .sum();
            m.lower_gas_m3 = Some(gas_cells * volume);
        }
        m.water_relative_error = (m.water_m3 + m.water_out_m3) / self.initial_water - 1.;
        if let Some(v) = &self.case.vehicle {
            // Integral of water fraction along the vertical column one cell ahead
            // of the front tire, averaging the nearest left and right tire tracks.
            let column = |position: f32, axis: usize| {
                (position / h[axis])
                    .floor()
                    .clamp(0., (self.case.grid[axis] - 1) as f32) as usize
            };
            let x = column(v.axles_x_m[0] - v.tire_radius_m - h[0], 0);
            let sample = |side: f32| {
                let z = column(v.center_z_m + side * 0.5 * v.track_m, 2);
                f64::from(h[1]) * f64::from(data[4 * (x + nx as usize * z)])
            };
            m.front_wheel_water_depth_m = Some(0.5 * (sample(-1.) + sample(1.)));
        }
        // Fig. 6 stations in the mirrored tank; use the same normalized locations
        // for geometrically scaled cases. On even grids z=Lz/2 lies between columns.
        for (i, from_left) in [0.496, 0.992, 1.488, 2.638].iter().enumerate() {
            let x = ((1. - from_left / 3.22) * nx as f32 - 0.5).clamp(0., (nx - 1) as f32);
            let idx = x.floor() as u32;
            let centre_height = |col| {
                let value = |z| data[4 * (col + nx * z) as usize];
                0.5 * (value((nz - 1) / 2) + value(nz / 2))
            };
            let a = centre_height(idx);
            m.heights_m[i] =
                f64::from(h[1] * (a + x.fract() * (centre_height((idx + 1).min(nx - 1)) - a)));
        }
        Ok(m)
    }
    /// @entry Commit an entire batch or restore its input field, pressure and time.
    pub async fn advance(&mut self, count: u32) -> Result<Vec<Metrics>, String> {
        if !(1..=64).contains(&count) {
            return Err("batch size must be 1..64".into());
        }
        let end = self
            .metrics
            .step
            .checked_add(count)
            .ok_or("step overflow")?;
        self.checkpoint(false);
        let mut history = Vec::new();
        let mut previous = self.metrics.clone();
        for step in self.metrics.step + 1..=end {
            let mut next = match self.step(step, previous.water_out_m3).await {
                Ok(v) => v,
                Err(err) => {
                    self.checkpoint(true);
                    return Err(format!("{err}; restored step {}", self.metrics.step));
                }
            };
            next.pressure_impulse_ns = previous.pressure_impulse_ns
                + 0.5 * f64::from(self.case.dt_s) * (previous.force_x_n + next.force_x_n);
            previous = next.clone();
            history.push(next);
        }
        self.metrics = previous;
        Ok(history)
    }
    /// Two packed arrays: [u+,v+,w+,alpha], followed by [p(Pa),solid,rhs,scratch].
    pub async fn field(&self) -> Result<Vec<f32>, String> {
        let mut e = self.device.create_command_encoder(&Default::default());
        for (i, v) in [&self.a, &self.meta].iter().enumerate() {
            e.copy_buffer_to_buffer(v, 0, &self.read, i as u64 * v.size(), v.size());
        }
        self.queue.submit([e.finish()]);
        self.mapped(2 * self.a.size()).await
    }
    pub fn buffer_bytes(&self) -> u64 {
        // Four working vec4 fields, a two-field readback and two-field checkpoint,
        // counted from explicit allocations (driver/pipeline storage excluded).
        self.a.size() * 8 + self.a.size() / 2 + self.columns.size() + 16 + 3 * 16
    }
    pub fn metrics(&self) -> &Metrics {
        &self.metrics
    }
    pub fn adapter(&self) -> &str {
        &self.adapter
    }
}
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl VofTank {
    pub async fn from_json(text: &str) -> Result<VofTank, JsValue> {
        Self::new(serde_json::from_str(text).map_err(|e| e.to_string())?)
            .await
            .map_err(Into::into)
    }
    pub async fn advance_json(&mut self, count: u32) -> Result<String, JsValue> {
        serde_json::to_string(&self.advance(count).await?).map_err(|e| e.to_string().into())
    }
    pub fn revision(&self) -> String {
        REVISION.into()
    }
    pub fn allocated_bytes(&self) -> f64 {
        self.buffer_bytes() as f64
    }
    pub fn metrics_json(&self) -> String {
        serde_json::to_string(&self.metrics).unwrap()
    }
    pub fn case_json(&self) -> String {
        serde_json::to_string(&self.case).unwrap()
    }
    pub async fn volume_field(&self) -> Result<Vec<f32>, JsValue> {
        self.field().await.map_err(Into::into)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "../tests/support/foundations.rs"]
mod foundations;
