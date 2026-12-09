//! k-omega SST scalar transport coupled to the rectilinear MAC momentum solve.
use super::{FlowCase, Turbulence, NX, NY};
use wgpu::util::DeviceExt;
use wgpu::BufferUsages as U;

pub(super) struct Sst {
    bind: wgpu::BindGroup,
    prepare: wgpu::ComputePipeline,
    trial: wgpu::ComputePipeline,
    #[cfg(all(test, feature = "wide-span"))]
    check_contracts: wgpu::ComputePipeline,
    current_k: wgpu::Buffer,
    current_omega: wgpu::Buffer,
    candidate_k: wgpu::Buffer,
    candidate_omega: wgpu::Buffer,
    checkpoint: wgpu::Buffer,
    dispatch_z: u32,
}

impl Sst {
    /// @entry Build initialized k and omega fields and the two SST passes.
    pub(super) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        case: &FlowCase,
        depth: u32,
        raster: &[u32],
        velocity: &wgpu::Buffer,
        params: &wgpu::Buffer,
        mask: &wgpu::Buffer,
        weights: &wgpu::Buffer,
        divergence: &wgpu::Buffer,
    ) -> Result<Self, String> {
        let Some(Turbulence::KOmegaSst {
            intensity,
            length_m,
        }) = case.turbulence
        else {
            return Err("SST requires the k_omega_sst turbulence model".into());
        };
        let speed = case.inlet_speed_m_s.max(0.001);
        let workgroup_z = if depth > 1 { 2 } else { 1 };
        let dispatch_z = depth / workgroup_z;
        let k_inlet = (1.5 * (speed * intensity).powi(2)).max(1e-8);
        let omega_inlet = k_inlet.sqrt() / (0.09_f32.powf(0.25) * length_m.max(1e-6));
        let cells = (NX * NY * depth) as usize;
        let mut k = Vec::with_capacity(cells);
        let mut omega = Vec::with_capacity(cells);
        for &solid in raster.iter().cycle().take(cells) {
            if solid == 0 {
                k.push(k_inlet);
                omega.push(omega_inlet);
            } else {
                k.push(0.);
                omega.push(0.);
            }
        }
        let io = U::STORAGE | U::COPY_SRC | U::COPY_DST;
        let init = |label, values: &[f32]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(values),
                usage: io,
            })
        };
        let current_k = init("k-omega SST k", &k);
        let current_omega = init("k-omega SST omega", &omega);
        let candidate_k = init("k-omega SST candidate k", &k);
        let candidate_omega = init("k-omega SST candidate omega", &omega);
        let bytes = 4 * cells as u64;
        let checkpoint = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("k-omega SST recovery point"),
            size: 2 * bytes,
            usage: U::COPY_SRC | U::COPY_DST,
            mapped_at_creation: false,
        });

        let sealed_span = case.wind_tunnel.is_some();
        let bottom_no_slip = case
            .wind_tunnel
            .map_or(case.wall != super::Wall::Slip, |tunnel| {
                tunnel.floor == super::TunnelWall::NoSlip
            });
        let top_no_slip = case
            .wind_tunnel
            .is_some_and(|tunnel| tunnel.ceiling == super::TunnelWall::NoSlip);
        let side_no_slip = case
            .wind_tunnel
            .is_some_and(|tunnel| tunnel.sides == super::TunnelWall::NoSlip);
        let defs = format!(
            "const NX:u32={NX}u;const NY:u32={NY}u;const WORKGROUP_Z:u32={};const MASK_VECS:u32={}u;const DEPTH:i32={depth};const SEALED_SPAN:bool={sealed_span};const BOTTOM_NO_SLIP:bool={bottom_no_slip};const TOP_NO_SLIP:bool={top_no_slip};const SIDE_NO_SLIP:bool={side_no_slip};const NU:f32={:e};const DT:f32={:e};const K_IN:f32={k_inlet:e};const OMEGA_IN:f32={omega_inlet:e};const RECT:bool={};\n{}",
            workgroup_z,
            mask.size() / 16,
            case.kinematic_viscosity_m2_s,
            case.time_step_s,
            case.cell_edges_m.is_some(),
            include_str!("sst.wgsl")
        );
        #[cfg(all(test, feature = "wide-span"))]
        let defs = defs + SST_CONTRACTS;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("k-omega SST transport"),
            source: wgpu::ShaderSource::Wgsl(defs.into()),
        });
        let buffers: [(&wgpu::Buffer, bool); 9] = [
            (&current_k, false),
            (&current_omega, false),
            (&candidate_k, true),
            (&candidate_omega, true),
            (velocity, false),
            (params, false),
            (mask, false),
            (weights, false),
            (divergence, true),
        ];
        let entries = buffers
            .iter()
            .enumerate()
            .map(|(i, _)| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if i == 5 || i == 6 {
                        wgpu::BufferBindingType::Uniform
                    } else {
                        wgpu::BufferBindingType::Storage {
                            read_only: !buffers[i].1 && i != 8,
                        }
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect::<Vec<_>>();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("k-omega SST"),
            entries: &entries,
        });
        let bind_entries = buffers
            .iter()
            .enumerate()
            .map(|(i, (buffer, _))| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect::<Vec<_>>();
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("k-omega SST"),
            layout: &layout,
            entries: &bind_entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("k-omega SST"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                module: &module,
                layout: Some(&pipeline_layout),
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let sst = Self {
            bind,
            prepare: pipeline("prepare_viscosity"),
            trial: pipeline("trial"),
            #[cfg(all(test, feature = "wide-span"))]
            check_contracts: pipeline("check_contracts"),
            current_k,
            current_omega,
            candidate_k,
            candidate_omega,
            checkpoint,
            dispatch_z,
        };
        // The initial state must be ready before the first predictor.
        let mut enc = device.create_command_encoder(&Default::default());
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_bind_group(0, &sst.bind, &[]);
        pass.set_pipeline(&sst.prepare);
        pass.dispatch_workgroups(NX / 8, NY / 4, dispatch_z);
        drop(pass);
        queue.submit([enc.finish()]);
        Ok(sst)
    }

    #[cfg(all(test, feature = "wide-span"))]
    pub(super) async fn audit_contracts(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<f32>, String> {
        let read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("k-omega SST numerical contracts"),
            size: 32,
            usage: U::COPY_DST | U::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.check_contracts);
            pass.dispatch_workgroups(1, 1, 1);
        }
        enc.copy_buffer_to_buffer(&self.candidate_k, 0, &read, 0, 32);
        queue.submit([enc.finish()]);
        super::read_gpu_floats(device, &read, 32).await
    }

    pub(super) fn prepare(&self, pass: &mut wgpu::ComputePass) {
        pass.set_bind_group(0, &self.bind, &[]);
        pass.set_pipeline(&self.prepare);
        pass.dispatch_workgroups(NX / 8, NY / 4, self.dispatch_z);
    }

    pub(super) fn update(&self, enc: &mut wgpu::CommandEncoder) {
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &self.bind, &[]);
            pass.set_pipeline(&self.trial);
            pass.dispatch_workgroups(NX / 8, NY / 4, self.dispatch_z);
        }
        enc.copy_buffer_to_buffer(
            &self.candidate_k,
            0,
            &self.current_k,
            0,
            self.current_k.size(),
        );
        enc.copy_buffer_to_buffer(
            &self.candidate_omega,
            0,
            &self.current_omega,
            0,
            self.current_omega.size(),
        );
    }

    pub(super) fn save_or_restore(&self, enc: &mut wgpu::CommandEncoder, restore: bool) {
        let size = self.current_k.size();
        let mut offset = 0;
        for field in [&self.current_k, &self.current_omega] {
            if restore {
                enc.copy_buffer_to_buffer(&self.checkpoint, offset, field, 0, size);
            } else {
                enc.copy_buffer_to_buffer(field, 0, &self.checkpoint, offset, size);
            }
            offset += size;
        }
    }

    #[cfg(all(test, feature = "wide-span"))]
    pub(super) async fn audit(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<[f32; 6], String> {
        let size = self.current_k.size();
        let read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("k-omega SST audit readback"),
            size: 2 * size,
            usage: U::COPY_DST | U::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.current_k, 0, &read, 0, size);
        enc.copy_buffer_to_buffer(&self.current_omega, 0, &read, size, size);
        queue.submit([enc.finish()]);
        let slice = read.slice(..);
        let (tx, rx) = futures_channel::oneshot::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        #[cfg(not(target_arch = "wasm32"))]
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| e.to_string())?;
        rx.await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let mapped = slice.get_mapped_range().map_err(|e| e.to_string())?;
        let values = bytemuck::cast_slice::<u8, f32>(&mapped);
        let count = values.len() / 2;
        if values.iter().any(|value| !value.is_finite()) {
            return Err("non-finite k-omega SST state".into());
        }
        let (k, omega) = values.split_at(count);
        let result = [
            k.iter().copied().fold(f32::INFINITY, f32::min),
            k.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            omega.iter().copied().fold(f32::INFINITY, f32::min),
            omega.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            k.iter().copied().sum::<f32>() / count as f32,
            omega.iter().copied().sum::<f32>() / count as f32,
        ];
        drop(mapped);
        read.unmap();
        Ok(result)
    }
}

#[cfg(all(test, feature = "wide-span"))]
const SST_CONTRACTS: &str = "
@compute @workgroup_size(1)
fn check_contracts() {
  let low=vec3i(1,N.y-2,0);
  let high=vec3i(1,N.y-2,N.z-1);
  k_new[0]=f32(u32(wall_candidate(low,-ez)));
  k_new[1]=f32(u32(wall_candidate(low,ez)));
  k_new[2]=f32(u32(wall_candidate(high,ez)));
  k_new[3]=f32(u32(wall_candidate(high,-ez)));
  let near=scalar_diffusivity(low,0u);
  let other=scalar_diffusivity(low+ez,0u);
  k_new[4]=near;
  let i=idx(low);
  k_new[5]=NU+mix(SIGMA_K2,SIGMA_K1,divergence[SST_BLEND_OFFSET+i])*divergence[SGS_OFFSET+i];
  let near_h=widths(low).z;
  let other_h=widths(low+ez).z;
  k_new[6]=shared_diffusive_flux(near_h,other_h,near,other,1.);
  k_new[7]=shared_diffusive_flux(other_h,near_h,other,near,-1.);
}
";
