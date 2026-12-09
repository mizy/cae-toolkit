use lightweight_cfd::{FlowCase, Geometry, Inlet, ReplayPlan, SteadyRun, Wall};
use serde_json::{json, Value};

fn fixed(case: &FlowCase, policy: Value) -> (String, Value) {
    pollster::block_on(async {
        let mut run =
            SteadyRun::from_json(&serde_json::to_string(case).unwrap(), &policy.to_string())
                .await
                .unwrap();
        while run.status() == "running" {
            if run.advance().await.is_err() {
                break;
            }
        }
        (
            run.status(),
            serde_json::from_str(&run.report_json().unwrap()).unwrap(),
        )
    })
}

#[test]
fn quiet_state_requires_complete_windows_and_excludes_the_inlet_ramp() {
    let case = FlowCase {
        geometry: Geometry::Empty,
        inlet_speed_m_s: 0.015,
        ..Default::default()
    };
    let (status, r) = fixed(
        &case,
        json!({"window_s":0.02,"max_steps":250,"consecutive_windows":2}),
    );
    assert_eq!(status, "settled");
    let result = &r["steady"];
    let windows = result["windows"].as_array().unwrap();
    assert!(windows
        .iter()
        .filter(|w| w["start_step"].as_u64().unwrap() < 60)
        .all(|w| w["passed"] == false));
    assert_eq!(result["passing_streak"], 2);
    assert!(windows.last().unwrap()["trend_ready"].as_bool().unwrap());
    let plan = ReplayPlan::parse(&r.to_string()).unwrap();
    assert_eq!(plan.steps(), r["steps"].as_u64().unwrap() as u32);
}

#[cfg(not(feature = "wide-span"))]
#[test]
fn latent_heat_and_acceleration_do_not_stop_at_flat_temperature_or_constant_pressure() {
    let mut pcm = FlowCase::parse(include_str!("../web/samples/phase-store.json")).unwrap();
    let melting = pcm.thermal.as_mut().unwrap().melting.as_mut().unwrap();
    melting.solidus_k = 299.;
    melting.liquidus_k = 299.;
    let (status, r) = fixed(&pcm, json!({"window_s":0.02,"max_steps":160}));
    assert_eq!(status, "budget_exhausted");
    let s = &r["steady"];
    assert_eq!(s["temperature_max_k"], 299.);
    assert!((s["material_liquid_fraction"].as_f64().unwrap() - 0.5).abs() < 1e-4);
    let w = s["windows"].as_array().unwrap().last().unwrap();
    assert!(w["checks"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| c["quantity"] == "thermal_state_over_cp" && c["passed"] == false));
    let slip = FlowCase {
        geometry: Geometry::Empty,
        wall: Wall::Slip,
        inlet: Inlet::Pressure,
        inlet_pressure_pa: Some(0.00216),
        inlet_speed_m_s: 0.,
        ..Default::default()
    };
    let (status, r) = fixed(
        &slip,
        json!({"window_s":0.02,"max_steps":85,"relative_change":0.5,"flow_absolute_m3_s":1.0,"velocity_absolute_m_s":1.0}),
    );
    assert_eq!(status, "budget_exhausted");
    let last = r["steady"]["windows"].as_array().unwrap().last().unwrap();
    assert_eq!(last["complete"], false);
    assert_eq!(last["passed"], false);
}

#[test]
fn failure_retains_only_accepted_batches_and_cancel_is_replayable() {
    let case = FlowCase {
        geometry: Geometry::Empty,
        wall: Wall::Slip,
        inlet: Inlet::Pressure,
        inlet_pressure_pa: Some(25.),
        inlet_speed_m_s: 0.,
        time_step_s: 0.005,
        kinematic_viscosity_m2_s: 0.001,
        ..Default::default()
    };
    let (status, r) = fixed(&case, json!({"window_s":0.04,"max_steps":80}));
    assert_eq!(status, "failed");
    assert_eq!(r["steps"], 8);
    assert!(r["steady"]["error"].as_str().unwrap().contains("CFL"));
    assert_eq!(ReplayPlan::parse(&r.to_string()).unwrap().steps(), 8);
    pollster::block_on(async {
        let text = serde_json::to_string(&case).unwrap();
        assert!(SteadyRun::from_json(&text, r#"{"window_s":0}"#)
            .await
            .is_err());
        let mut run = SteadyRun::from_json(&text, r#"{"window_s":0.04}"#)
            .await
            .unwrap();
        run.advance().await.unwrap();
        run.cancel();
        run.advance().await.unwrap();
        assert_eq!(run.status(), "cancelled");
        assert_eq!(run.accepted_steps(), 8);
        assert_eq!(
            ReplayPlan::parse(&run.report_json().unwrap())
                .unwrap()
                .steps(),
            8
        );
    });
}
