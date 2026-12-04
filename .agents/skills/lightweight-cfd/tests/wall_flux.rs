#![cfg(not(any(feature = "wide-span", feature = "refined-volume")))]
use lightweight_cfd::{FlowCase, Solver, WallFlux};

#[test]
fn case_preserves_wall_scheme_and_screens_its_time_step() {
    let c = FlowCase::parse(include_str!("../web/samples/laminar-gap.json")).unwrap();
    assert_eq!(c.wall_flux, WallFlux::Quadratic);
    assert_eq!(
        FlowCase::parse(&serde_json::to_string(&c).unwrap()).unwrap(),
        c
    );
    let mut linear = c.clone();
    linear.wall_flux = WallFlux::Linear;
    let json = serde_json::to_string(&linear).unwrap();
    assert!(!json.contains("wall_flux"));
    assert_eq!(FlowCase::parse(&json).unwrap(), linear);
    let mut large_dt = c.clone();
    large_dt.time_step_s = 0.007;
    assert!(large_dt.validate().unwrap_err().contains("CFL"));
    large_dt.wall_flux = WallFlux::Linear;
    large_dt.validate().unwrap();
}

#[test]
fn local_cfl_rejects_and_restores_a_whole_velocity_driven_batch() {
    pollster::block_on(async {
        let mut c = FlowCase::parse(include_str!("../web/samples/laminar-gap.json")).unwrap();
        c.inlet_speed_m_s = 0.34;
        c.max_fractional_volume_imbalance_per_step = 0.0001;
        let mut s = Solver::from_case(&c).await.unwrap();
        for _ in 0..3 {
            s.advance_batch(c.inlet_speed_m_s, 4, true, 8)
                .await
                .unwrap();
        }
        let before = s.volume_frame().await.unwrap();
        let transport = s.momentum_transport_number();
        assert!(transport > 0.8 && transport < 1.);
        let err = s
            .advance_batch(c.inlet_speed_m_s, 4, true, 16)
            .await
            .unwrap_err();
        assert!(
            err.contains("step 24 was the last accepted") && err.contains("CFL plus diffusion"),
            "{err}"
        );
        assert_eq!(s.volume_frame().await.unwrap(), before);
        assert_eq!(s.momentum_transport_number(), transport);
        s.advance_batch(c.inlet_speed_m_s, 4, true, 1)
            .await
            .unwrap();
    });
}
