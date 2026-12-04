use lightweight_cfd_vof::{MomentumScheme, TankCase, VofTank};

fn tank(text: &str) -> TankCase {
    serde_json::from_str(text).unwrap()
}

#[test]
fn cases_resolve_and_record_the_momentum_scheme() {
    let c = tank(include_str!("../../web/samples/vof-dam.json"));
    assert_eq!(c.momentum_scheme, MomentumScheme::MusclMinmod);
    let mut record = serde_json::to_value(c).unwrap();
    assert_eq!(record["momentum_scheme"], "muscl_minmod");
    record["momentum_scheme"] = "upwind".into();
    let first: TankCase = serde_json::from_value(record.clone()).unwrap();
    assert_eq!(first.momentum_scheme, MomentumScheme::Upwind);
    record["momentum_scheme"] = "unsupported".into();
    assert!(serde_json::from_value::<TankCase>(record).is_err());
}

#[test]
fn stratified_tank_holds_analytic_pressure_on_the_gpu() {
    pollster::block_on(async {
        let c = tank(include_str!("../../web/samples/vof-rest.json"));
        let mut s = VofTank::new(c.clone()).await.unwrap();
        s.advance(64).await.unwrap();
        let m = s.metrics();
        assert!(m.max_face_speed_m_s < 0.0001 && m.water_relative_error.abs() < 0.00001);
        let h = c.spacing();
        let f = s.field().await.unwrap();
        let [nx, ny, _] = c.grid;
        let bottom = f[4 * c.count()];
        let top = f[4 * (c.count() + ((ny - 1) * nx) as usize)];
        let expected = -c.gravity_y
            * ((c.water_box_m[1][1] - h[1] * 0.5) * c.water_density
                + (c.size_m[1] - c.water_box_m[1][1] - h[1] * 0.5) * c.air_density);
        assert!(((bottom - top) / expected - 1.).abs() < 0.001);
    });
}

#[test]
fn periodic_transport_preserves_a_uniform_speed_at_water_air_density_ratio() {
    pollster::block_on(async {
        let c = tank(include_str!("../../web/samples/vof-transport.json"));
        let mut s = VofTank::new(c.clone()).await.unwrap();
        let before = s.field().await.unwrap();
        s.advance(60).await.unwrap();
        s.advance(60).await.unwrap();
        let after = s.field().await.unwrap();
        let count = c.count();
        let mut mismatch = 0.;
        let mut water = 0.;
        for (a, b) in before[..count * 4]
            .chunks_exact(4)
            .zip(after[..count * 4].chunks_exact(4))
        {
            assert!((0.0..=1.).contains(&b[3]));
            assert!((a[0] - b[0]).abs() < 0.00001 && b[1].abs() < 0.00001 && b[2].abs() < 0.00001);
            water += a[3] as f64;
            mismatch += f64::from((a[3] - b[3]).abs());
        }
        assert!(s.metrics().water_relative_error.abs() < 0.00001);
        assert!(
            mismatch / water < 0.12,
            "one-period shape L1 / volume = {}",
            mismatch / water
        );
    });
}

#[test]
fn dam_has_finite_span_and_failed_batch_restores_field_and_impulse() {
    pollster::block_on(async {
        let mut c = tank(include_str!("../../web/samples/vof-dam.json"));
        c.dt_s = 0.02;
        let mut s = VofTank::new(c).await.unwrap();
        s.advance(2).await.unwrap();
        let snapshot = s.field().await.unwrap();
        let impulse = s.metrics().pressure_impulse_ns;
        let failure = s.advance(8).await.err().unwrap();
        assert!(
            failure.contains("CFL") && failure.contains("restored step 2"),
            "{failure}"
        );
        assert_eq!(s.field().await.unwrap(), snapshot);
        assert_eq!(s.metrics().pressure_impulse_ns, impulse);
        assert_eq!(s.advance(1).await.unwrap()[0].step, 3);
    });
}

#[test]
fn flat_interface_remains_at_rest_across_density_ratios() {
    pollster::block_on(async {
        for ratio in [1., 10., 100., 1000.] {
            let mut c = tank(include_str!("../../web/samples/vof-rest.json"));
            c.air_density = 1.;
            c.water_density = ratio;
            let mut s = VofTank::new(c.clone()).await.unwrap();
            s.advance(32).await.unwrap();
            let m = s.metrics();
            assert!(
                m.max_div_dt <= c.max_div_dt && m.max_face_speed_m_s < 0.0001,
                "density ratio {ratio}"
            );
            assert!(m.water_relative_error.abs() < 0.00001);
        }
    });
}

#[test]
fn vehicle_mask_and_wheel_depth_share_the_solver_grid() {
    pollster::block_on(async {
        let mut c = tank(include_str!("../../web/samples/vof-car.json"));
        c.water_box_m = [[0.; 3], [c.size_m[0], 0.14, c.size_m[2]]];
        let v = c.vehicle.as_ref().unwrap();
        let r = v.tire_radius_m;
        assert!(v.contains([v.axles_x_m[0], r, v.center_z_m + v.track_m * 0.5]));
        assert!(!v.contains([v.axles_x_m[0] + r * 1.1, r, v.center_z_m + v.track_m * 0.5]));
        assert!(v.contains([3.4, 0.7, v.center_z_m]));
        assert!(!v.contains([3.4, 0.07, v.center_z_m]));
        let mut s = VofTank::new(c).await.unwrap();
        let m = s.advance(1).await.unwrap().pop().unwrap();
        assert!((m.front_wheel_water_depth_m.unwrap() - 0.14).abs() < 1e-5);
        assert!(m.front_pressure_pa.is_none());
    });
}

#[test]
fn enclosed_gas_inventory_matches_spheres_and_exported_cells() {
    pollster::block_on(async {
        let mut c = tank(include_str!("../../web/samples/vof-degas.json"));
        let e = c.entrainment.as_ref().unwrap();
        let exact = e
            .air_pockets
            .iter()
            .map(|p| 4. * std::f64::consts::PI * f64::from(p.radius_m).powi(3) / 3.)
            .sum::<f64>();
        let height = e.monitor_height_m;
        let [nx, ny, _] = c.grid.map(|i| i as usize);
        let h = c.spacing().map(f64::from);
        let mut s = VofTank::new(c.clone()).await.unwrap();
        assert!((s.metrics().lower_gas_m3.unwrap() / exact - 1.).abs() < 0.001);
        let last = s.advance(8).await.unwrap().pop().unwrap();
        let field = s.field().await.unwrap();
        let gas = field[..c.count() * 4]
            .chunks_exact(4)
            .enumerate()
            .map(|(i, f)| {
                let row = (i / nx) % ny;
                (1. - f64::from(f[3])) * (f64::from(height) / h[1] - row as f64).clamp(0., 1.)
            })
            .sum::<f64>()
            * h.iter().product::<f64>();
        assert!((last.lower_gas_m3.unwrap() - gas).abs() < 1e-10);
        assert!(last.max_div_dt <= c.max_div_dt && last.max_face_speed_m_s > 0.);
        c.gravity_y = 0.;
        let mut still = VofTank::new(c.clone()).await.unwrap();
        let m = still.advance(8).await.unwrap().pop().unwrap();
        assert!(
            m.max_face_speed_m_s < 1e-6 && (m.lower_gas_m3.unwrap() / exact - 1.).abs() < 0.001
        );
        let pockets = &mut c.entrainment.as_mut().unwrap().air_pockets;
        pockets[0].center_m = pockets[1].center_m;
        assert!(c.validate().unwrap_err().contains("overlap"));
    });
}
