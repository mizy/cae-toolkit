//! Fully developed laminar flow between two stationary plates. The built-in
//! verification reuses the production MAC update, pressure solve and projection.
use super::*;

/// Return [relative L2 speed error, measured/referent pressure drop (Pa),
/// final maximum divergence (1/s)]. Fluid density is 1 kg/m^3.
pub async fn plane_channel() -> Result<Vec<f32>, String> {
    const NU: f32 = 0.0008;
    const MEAN_U: f32 = 1.;
    let mut solver = Solver::create_domain(false, true).await?;
    // Start at the analytical developed profile with zero pressure. The solver
    // must generate the viscous pressure loss and preserve the profile.
    solver.step = 60;
    let profile = |row: u32| {
        let eta = (row as f32 + 0.5) / NY as f32;
        6. * MEAN_U * eta * (1. - eta)
    };
    let mut initial = Vec::with_capacity((NX * NY) as usize);
    for j in 0..NY {
        initial.extend((0..NX).map(|_| [profile(j), 0., 0., 0.]));
    }
    solver
        .queue
        .write_buffer(&solver.velocity, 0, bytemuck::cast_slice(&initial));
    let mut divergence = 0.;
    for _ in 0..12 {
        let steps = solver.advance_batch(MEAN_U, 0, true, 8).await?;
        divergence = steps[steps.len() - FRAME_FLOATS + 4];
    }
    let read = solver.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("channel validation slice"),
        size: SLICE_BYTES,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = solver.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(&solver.pixels, 0, &read, 0, SLICE_BYTES);
    solver.queue.submit([enc.finish()]);
    let data = solver.download_floats(&read, SLICE_BYTES).await?;
    let mut error2 = 0.;
    let mut reference2 = 0.;
    let mut pressure_drop = 0.;
    let x1 = NX / 4;
    let x2 = 3 * NX / 4;
    for j in 0..NY {
        let offset = |x| (4 * (j * NX + x)) as usize;
        let expected = profile(j);
        for x in x1..=x2 {
            error2 += (data[offset(x) + 1] - expected).powi(2);
            reference2 += expected.powi(2);
        }
        pressure_drop += data[offset(x1)] - data[offset(x2)];
    }
    let dx = solver.cell_size_m();
    let height = NY as f32 * dx;
    let expected_dp = 12. * NU * MEAN_U / height.powi(2) * (x2 - x1) as f32 * dx;
    Ok(vec![
        (error2 / reference2).sqrt(),
        pressure_drop / NY as f32,
        expected_dp,
        divergence,
    ])
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub async fn verify_plane_channel() -> Result<Vec<f32>, JsValue> {
    plane_channel().await.map_err(|e| JsValue::from_str(&e))
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn plane_channel_preserves_poiseuille_flow_and_viscous_pressure_loss() {
    let m = pollster::block_on(plane_channel()).unwrap();
    eprintln!("channel [speed L2, pressure drop, expected pressure drop, divergence] = {m:?}");
    assert!(m[0] < 0.002);
    assert!((m[1] / m[2] - 1.).abs() < 0.02);
    assert!(m[3] < DIV_TOL);
}

/// The quadratic wall integrates the exact strip averages of a parabola. A nonzero
/// prescribed head must preserve them, including the independently solved inlet face.
#[cfg(all(
    test,
    not(target_arch = "wasm32"),
    not(feature = "refined-volume"),
    not(feature = "wide-span")
))]
#[test]
fn quadratic_walls_balance_poiseuille_head_at_both_ports() {
    pollster::block_on(async {
        let case = FlowCase {
            geometry: Geometry::Empty,
            inlet: Inlet::Pressure,
            inlet_pressure_pa: Some(0.002),
            inlet_speed_m_s: 0.,
            wall: Wall::NoSlip,
            wall_flux: WallFlux::Quadratic,
            span: Span::Full,
            pressure: Pressure::Baseline,
            ..Default::default()
        };
        let mut solver = Solver::from_case(&case).await.unwrap();
        let h = case.cell_size_m;
        let height = NY as f32 * h;
        let acceleration = case.kinematic_drive_drop() / (NX as f32 * h);
        let parabola = acceleration / (2. * case.kinematic_viscosity_m2_s);
        let profile = |j: u32| {
            let y = (j as f32 + 0.5) * h;
            parabola * (y * (height - y) - h * h / 12.)
        };
        let exact: Vec<[f32; 4]> = (0..NX * NY * NZ)
            .map(|c| {
                let u = profile(c / NX % NY);
                [u, 0., 0., if c % NX == 0 { u } else { 0. }]
            })
            .collect();
        solver
            .queue
            .write_buffer(&solver.velocity, 0, bytemuck::cast_slice(&exact));
        solver.advance_batch(0., 0, false, 32).await.unwrap();
        let field = solver.volume_frame().await.unwrap();
        let expected_mean = parabola * height * height / 6.;
        let worst = field[..field.len() - 1]
            .chunks_exact(4)
            .zip(&exact)
            .map(|(actual, expected)| (actual[0] - expected[0]).abs())
            .fold(0f32, f32::max);
        assert!(worst < 1e-5 * expected_mean, "profile drift {worst}");
        for flux in &solver.flow_metrics()[1..=2] {
            assert!((flux / (expected_mean * height) - 1.).abs() < 1e-5);
        }
        let tau = case.density_kg_m3
            * case.kinematic_viscosity_m2_s
            * (7. * field[0] - field[4 * NX as usize])
            / (2. * h);
        assert!((tau / (case.density_kg_m3 * acceleration * height / 2.) - 1.).abs() < 1e-5);
    });
}
