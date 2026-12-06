/// Keep the matching sample above the roughness scale. This also bounds the
/// roughness shift so the wall profile remains monotone over the inversion.
pub(crate) fn validate_roughness(roughness_m: f32, min_half_width_m: f32) -> Result<(), String> {
    let limit = 0.1 * min_half_width_m;
    if roughness_m.is_finite() && roughness_m >= 0. && roughness_m <= limit {
        Ok(())
    } else {
        Err(format!(
            "equilibrium wall roughness_m must be finite, nonnegative and at most {limit} m (one tenth of the minimum distance from a wall to its velocity sample)"
        ))
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use crate::{FlowCase, Solver};

    #[test]
    fn equilibrium_wall_roughness_stays_below_sampling_scale() {
        assert!(super::validate_roughness(0., 0.005).is_ok());
        assert!(super::validate_roughness(0.00015, 0.005).is_ok());
        for invalid in [-0.001, f32::NAN, f32::INFINITY, 0.0006] {
            assert!(super::validate_roughness(invalid, 0.005).is_err());
        }
    }

    #[test]
    fn equilibrium_wall_gpu_inversion_and_tangential_direction() {
        pollster::block_on(async {
            use wgpu::BufferUsages as Usage;
            let solver = Solver::from_case(&FlowCase::default()).await.unwrap();
            let shader = solver.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("equilibrium wall inversion check"),
                source: wgpu::ShaderSource::Wgsl(concat!(include_str!("turbulent_wall.wgsl"), r#"
                    const nu = 1.5e-5;
                    const WALL_ROUGHNESS_M = .00015;
                    const DEPTH = 8;
                    const ex = vec3i(1,0,0);
                    const ey = vec3i(0,1,0);
                    const ez = vec3i(0,0,1);
                    fn widths(c: vec3i) -> vec3f { return vec3f(.02); }
                    fn face(c: vec3i, k: u32) -> f32 { return f32(k + 1u); }
                    fn solid(c: vec3i) -> bool { return c.y >= 2 && (c.z == 1 || c.x >= 1); }
                    fn blocked(c: vec3i, a: vec3i) -> bool { return solid(c) || solid(c+a); }
                    fn centre_distance(c: vec3i, e: vec3i) -> f32 { return .02; }
                    @group(0) @binding(0) var<storage, read_write> results: array<f32>;
                    @compute @workgroup_size(1)
                    fn verify_wall() {
                        let speeds = array<f32,9>(0., 1.e-10, .001, .1, 5., 5., 5., 200., 5.e10);
                        let roughness = array<f32,9>(0., 0., 0., 0., 0., .00015, .001, .001, .00015);
                        for (var i = 0u; i < 9u; i++) {
                            results[i] = equilibrium_wall_gain(speeds[i], .01, roughness[i]);
                        }
                        let traction = equilibrium_wall_stress(vec3i(1), 0u, ex, 1u, -4., .01);
                        results[9] = traction.x;
                        results[10] = traction.y;
                        results[11] = equilibrium_wall_panel_traction(vec3i(1,1,1), 0u, ex, 1u, ey);
                        results[12] = equilibrium_wall_panel_traction(vec3i(1,1,2), 0u, ex, 1u, ey);
                    }
                "#).into()),
            });
            let pipeline =
                solver
                    .device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: None,
                        layout: None,
                        module: &shader,
                        entry_point: Some("verify_wall"),
                        compilation_options: Default::default(),
                        cache: None,
                    });
            let buffer = |usage| {
                solver.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: 13 * 4,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let storage = buffer(Usage::STORAGE | Usage::COPY_SRC);
            let read = buffer(Usage::MAP_READ | Usage::COPY_DST);
            let bind = solver.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: storage.as_entire_binding(),
                }],
            });
            let mut encoder = solver.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_bind_group(0, &bind, &[]);
                pass.set_pipeline(&pipeline);
                pass.dispatch_workgroups(1, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&storage, 0, &read, 0, storage.size());
            solver.queue.submit([encoder.finish()]);
            let result = solver.download_floats(&read, storage.size()).await.unwrap();
            // FP64 bisection of the matching equation, including high-Re and
            // near-zero limits, two signed-stress terms, and the reactions on
            // panels with two modeled half faces or one molecular half face.
            let expected = [
                0.0015,
                0.0014999984,
                0.0014872506,
                0.0017004153,
                0.014569404,
                0.016919699,
                0.025340645,
                0.98478454,
                138514900.,
                -4. * 0.016919699,
                2.25 * 0.016919699,
                0.011477211,
                0.0064886054,
            ];
            for (i, (&actual, reference)) in result.iter().zip(expected).enumerate() {
                assert!(
                    (actual / reference - 1.).abs() < 4e-5,
                    "{i}: {actual} vs {reference}"
                );
            }
        });
    }
}
