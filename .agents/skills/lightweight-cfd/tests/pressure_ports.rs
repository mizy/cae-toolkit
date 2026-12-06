use lightweight_cfd::{FlowCase, Geometry, Inlet, Pressure, ReplayPlan, Solver, Wall};

fn channel(drop: f32) -> FlowCase {
    FlowCase {
        inlet: Inlet::Pressure,
        inlet_pressure_pa: Some(drop),
        outlet_pressure_pa: 0.,
        inlet_speed_m_s: 0.,
        geometry: Geometry::Empty,
        wall: Wall::Slip,
        cell_size_m: 0.01,
        time_step_s: 0.005,
        kinematic_viscosity_m2_s: 0.001,
        ..Default::default()
    }
}

#[test]
fn prescribing_pressure_does_not_accept_a_velocity_drive_or_a_calibrated_velocity_stencil() {
    let mut c = channel(0.125);
    c.validate().unwrap();
    c.inlet_speed_m_s = 1.;
    assert!(c.validate().unwrap_err().contains("inlet_speed"));
    c.inlet_speed_m_s = 0.;
    c.pressure = Pressure::Rbf;
    assert!(c.validate().unwrap_err().contains("RBF"));
    c.pressure = Pressure::Learned;
    c.inlet_pressure_pa = None;
    assert!(c.validate().unwrap_err().contains("inlet_pressure_pa"));
    c.inlet = Inlet::Uniform;
    c.inlet_pressure_pa = Some(1.);
    c.inlet_speed_m_s = 0.1;
    assert!(c
        .validate()
        .unwrap_err()
        .contains("requires a pressure inlet"));
}

#[test]
fn signed_pressure_step_solves_the_inlet_and_outlet_and_preserves_a_uniform_datum_shift() {
    pollster::block_on(async {
        for (pin, pout) in [(0.125, 0.), (-0.125, 0.), (128.125, 128.), (14., 14.)] {
            let mut c = channel(pin);
            c.outlet_pressure_pa = pout;
            let mut solver = Solver::from_case(&c).await.unwrap();
            for n in 0..8 {
                let m = solver.advance_batch(0., 4, true, 8).await.unwrap();
                let expected =
                    8. * (n + 1) as f32 * c.time_step_s * (pin - pout) / (0.96 * c.density_kg_m3);
                assert!(
                    (m.rchunks_exact(lightweight_cfd::FRAME_FLOATS)
                        .next()
                        .unwrap()[6]
                        - expected)
                        .abs()
                        < 2e-6
                );
                assert!(m
                    .chunks_exact(lightweight_cfd::FRAME_FLOATS)
                    .all(|r| r[4] == 0. && r[5] == 0.));
                let f = solver.flow_metrics();
                assert!((f[0] - (pin - pout) * 95. / 96.).abs() < 1e-6);
                assert!((f[1] - 0.4 * expected).abs() < 1e-6 && (f[1] - f[2]).abs() < 1e-8);
                assert!(solver.momentum_transport_number() <= 1.);
            }
            assert!(solver.advance_batch(0.3, 4, true, 1).await.is_err());
        }
    });
}

#[test]
fn excessive_solved_flux_rolls_back_faces_pressure_metrics_and_time() {
    pollster::block_on(async {
        let c = channel(25.);
        let mut solver = Solver::from_case(&c).await.unwrap();
        solver.advance_batch(0., 4, true, 8).await.unwrap();
        let plan = || ReplayPlan::from_case(c.clone(), 8).unwrap();
        let before = solver.field_vti(plan()).await.unwrap();
        let transport = solver.momentum_transport_number();
        let error = solver.advance_batch(0., 4, true, 8).await.unwrap_err();
        assert!(
            error.contains("step 8 was the last accepted") && error.contains("CFL plus diffusion"),
            "{error}"
        );
        assert_eq!(solver.field_vti(plan()).await.unwrap(), before);
        assert_eq!(solver.momentum_transport_number(), transport);
    });
}

#[test]
fn viscous_startup_matches_transient_plane_poiseuille_mean() {
    pollster::block_on(async {
        let c = FlowCase {
            wall: Wall::NoSlip,
            ..channel(0.00216)
        };
        let mut solver = Solver::from_case(&c).await.unwrap();
        let acceleration = 0.00216 / (0.96 * f64::from(c.density_kg_m3));
        let height = 0.4_f64;
        for round in 1..=20 {
            let last = solver.advance_batch(0., 4, true, 8).await.unwrap();
            if round == 20 {
                let time = f64::from(c.time_step_s) * 160.;
                let exact = (1..1000)
                    .step_by(2)
                    .map(|n| {
                        let k = f64::from(n) * std::f64::consts::PI / height;
                        8. * acceleration
                            / (height * height * f64::from(c.kinematic_viscosity_m2_s) * k.powi(4))
                            * -(-f64::from(c.kinematic_viscosity_m2_s) * k * k * time).exp_m1()
                    })
                    .sum::<f64>();
                assert!(
                    (f64::from(
                        last.rchunks_exact(lightweight_cfd::FRAME_FLOATS)
                            .next()
                            .unwrap()[6]
                    ) / exact
                        - 1.)
                        .abs()
                        < 0.005
                );
            }
        }
    });
}
