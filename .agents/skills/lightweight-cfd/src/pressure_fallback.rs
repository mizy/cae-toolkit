//! FP32 pressure correction for graded axial ducts on the shared MAC buffers.
use crate::{NX, NY};

#[derive(Clone, Copy)]
#[repr(usize)]
enum Kernel {
    Start,
    FactorLines,
    SectionInit,
    SectionResidual,
    SectionSolve,
    SolveLines,
    Precondition,
    Beta,
    Direction,
    Apply,
    Alpha,
    Update,
}

const ENTRIES: [&str; 12] = [
    "fallback_start",
    "fallback_factor_lines",
    "fallback_section_init",
    "fallback_section_residual",
    "fallback_section_solve",
    "fallback_solve_lines",
    "fallback_precondition",
    "fallback_beta",
    "fallback_direction",
    "fallback_apply",
    "fallback_alpha",
    "fallback_update",
];

pub(crate) struct PressureFallback {
    bind: wgpu::BindGroup,
    pipelines: [wgpu::ComputePipeline; ENTRIES.len()],
    groups: u32,
}

impl PressureFallback {
    pub(crate) fn new(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        depth: u32,
        [pressure, rhs, settings, weights, mask]: [&wgpu::Buffer; 5],
    ) -> Self {
        let cells = NX * NY * depth;
        let groups = cells.div_ceil(64);
        let buffer = |label, size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let work = buffer("duct PCG cell vectors", u64::from(cells) * 28);
        let sum = buffer("duct PCG reductions", u64::from(groups + 1) * 8);
        let sections = buffer("duct PCG section correction", u64::from(NX) * 8);
        let bindings = [
            (2, pressure),
            (3, rhs),
            (5, settings),
            (8, weights),
            (9, mask),
            (10, &work),
            (11, &sum),
            (12, &sections),
        ];
        let entries = bindings.map(|(binding, _)| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: match binding {
                    5 | 9 => wgpu::BufferBindingType::Uniform,
                    8 => wgpu::BufferBindingType::Storage { read_only: true },
                    _ => wgpu::BufferBindingType::Storage { read_only: false },
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("duct PCG layout"),
            entries: &entries,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("duct PCG fields"),
            layout: &layout,
            entries: &bindings.map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("duct PCG layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipelines = ENTRIES.map(|entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        Self {
            bind,
            pipelines,
            groups,
        }
    }

    /// @entry Correct the current pressure increment with the unchanged MAC operator.
    pub(crate) fn encode(&self, pass: &mut wgpu::ComputePass<'_>, iterations: usize) {
        pass.set_bind_group(0, &self.bind, &[]);
        let mut dispatch = |entry: Kernel, groups| {
            pass.set_pipeline(&self.pipelines[entry as usize]);
            pass.dispatch_workgroups(groups, 1, 1);
        };
        let lines = (NX * NY).div_ceil(64);
        dispatch(Kernel::Start, self.groups);
        dispatch(Kernel::FactorLines, lines);
        for iteration in 0..iterations {
            let section = if iteration == 0 {
                Kernel::SectionInit
            } else {
                Kernel::SectionResidual
            };
            dispatch(section, NX);
            dispatch(Kernel::SectionSolve, 1);
            dispatch(Kernel::SolveLines, lines);
            dispatch(Kernel::Precondition, self.groups);
            dispatch(Kernel::Beta, 1);
            dispatch(Kernel::Direction, self.groups);
            dispatch(Kernel::Apply, self.groups);
            dispatch(Kernel::Alpha, 1);
            dispatch(Kernel::Update, self.groups);
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32"), not(feature = "refined-volume")))]
mod tests {
    use crate::{
        FlowCase, Geometry, Inlet, Pressure, Solver, Span, Wall, FRAME_FLOATS, NX, NY, NZ,
    };

    // A thin graded duct with an offset section drives errors at several scales.
    fn offset_duct(tolerance: f32) -> FlowCase {
        let fluid = |x: u32, y: u32, z: u32| {
            let offset = x.saturating_sub(25).min(7) - x.saturating_sub(55).min(7);
            (12 + offset..20 + offset).contains(&y) && ((NZ - 4) / 2..(NZ + 4) / 2).contains(&z)
        };
        let mut runs: Vec<[u32; 2]> = Vec::new();
        for i in 0..NX * NY * NZ {
            if fluid(i % NX, i / NX % NY, i / (NX * NY)) {
                continue;
            }
            match runs.last_mut() {
                Some([start, count]) if *start + *count == i => *count += 1,
                _ => runs.push([i, 1]),
            }
        }
        let profile = (0..NY * NZ)
            .map(|i| f32::from(u8::from(fluid(0, i % NY, i / NY))))
            .collect();
        FlowCase {
            geometry: Geometry::VoxelBody { solid_runs: runs },
            cell_size_m: 0.01,
            cell_edges_m: Some(std::array::from_fn(|a| {
                (0..=[NX, NY, NZ][a])
                    .map(|i| (f64::from(i) * [0.2, 0.04, 0.01][a]) as f32)
                    .collect()
            })),
            time_step_s: 0.0005,
            span: Span::Full,
            inlet: Inlet::Uniform,
            inlet_speed_m_s: 4.,
            axial_inlet_profile: Some(profile),
            wall: Wall::NoSlip,
            pressure: Pressure::Learned,
            max_fractional_volume_imbalance_per_step: tolerance,
            ..FlowCase::default()
        }
    }

    #[test]
    fn graded_offset_duct_recovers_under_the_original_cell_gate() {
        pollster::block_on(async {
            let case = offset_duct(2e-5);
            let mut solver = Solver::from_case(&case).await.unwrap();
            let frames = solver.advance_batch(4., 0, true, 8).await.unwrap();
            assert!(solver.pressure_fallback_steps() > 0);
            assert_eq!(solver.step, 8);
            for frame in frames.chunks_exact(FRAME_FLOATS) {
                assert!(frame[4].is_finite() && frame[4] <= case.divergence_tolerance_per_s());
            }
        });
    }
}
