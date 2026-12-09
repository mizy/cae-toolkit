use lightweight_cfd::dispersed_run_json;
use serde_json::{json, Value};

#[cfg(not(feature = "wide-span"))]
fn run(steps: u32, speed: f64, seeds: Value, gravity: [f64; 3]) -> Result<Value, String> {
    let mut case: Value =
        serde_json::from_str(include_str!("../web/samples/stationary-conjugate.json")).unwrap();
    case["inlet_speed_m_s"] = json!(speed);
    let plan = json!({"format":"lightweight-cfd-run-v1","case":case,"steps":steps});
    let cloud = json!({"diameter_m":0.00032,"density_kg_m3":1000.,"gravity_m_s2":gravity,"sample_interval_steps":13,"seeds":seeds});
    let raw = pollster::block_on(dispersed_run_json(&plan.to_string(), &cloud.to_string()))?;
    serde_json::from_str(&raw).map_err(|e| e.to_string())
}
fn seed(p: [f64; 3], v: [f64; 3]) -> Value {
    json!({"position_m":p,"velocity_m_s":v})
}
fn number(v: &Value) -> f64 {
    v.as_f64().unwrap()
}

#[cfg(not(feature = "wide-span"))]
#[test]
fn settling_recovers_exponential_velocity_and_integrated_position() {
    let result = run(
        96,
        0.,
        json!([seed([0.5, 0.2, 0.04], [0., 0., 0.])]),
        [0., -9.81, 0.],
    )
    .unwrap();
    let tau = 1000. * 0.00032_f64.powi(2) / (18. * 0.0008);
    let terminal = -9.81 * (1. - 0.001) * tau;
    for frame in result["snapshots"].as_array().unwrap() {
        let t = number(&frame["step"]) * 0.0025;
        let b = 1. - (-t / tau).exp();
        let p = &frame["particles"][0];
        assert_eq!(number(&p[3]), 0.);
        assert!((number(&p[1]) - (0.2 + terminal * (t - tau * b))).abs() < 3e-6);
        assert!((number(&p[5]) - terminal * b).abs() < 2e-6);
    }
}
#[cfg(not(feature = "wide-span"))]
#[test]
fn finite_segments_latch_wall_and_both_open_exits_and_wrap_span() {
    let seeds = json!([
        seed([0.26, 0.254, 0.04], [0., -1., 0.]),
        seed([0.959, 0.2, 0.04], [1., 0., 0.]),
        seed([0.001, 0.2, 0.04], [-1., 0., 0.]),
        seed([0.5, 0.2, 0.079], [0., 0., 0.5])
    ]);
    let r = run(60, 0., seeds, [0., 0., 0.]).unwrap();
    assert_eq!(r["counts"], json!([1, 1, 1, 1]));
    let end = &r["snapshots"].as_array().unwrap().last().unwrap()["particles"];
    assert!((number(&end[0][1]) - 0.25).abs() < 2e-6);
    assert!((number(&end[1][0]) - 0.96).abs() < 2e-6);
    assert!(number(&end[2][0]).abs() < 2e-6);
    assert!((0.0..0.01).contains(&number(&end[3][2])));
}
#[cfg(not(feature = "wide-span"))]
#[test]
fn invalid_seeds_and_out_of_regime_trajectories_fail() {
    assert!(
        run(1, 0., json!([seed([0.26, 0.20, 0.04], [0.; 3])]), [0.; 3])
            .unwrap_err()
            .contains("solid")
    );
    assert!(run(
        8,
        0.,
        json!([seed([0.5, 0.2, 0.04], [5., 0., 0.])]),
        [0.; 3]
    )
    .unwrap_err()
    .contains("Stokes regime"));
    // Slip first exceeds the model limit during the final physical step.
    assert!(run(
        1,
        0.,
        json!([seed([0.5, 0.2, 0.04], [0.; 3])]),
        [0., -1500., 0.]
    )
    .unwrap_err()
    .contains("Stokes regime"));
}

#[test]
fn entrainment_matches_ramped_uniform_channel() {
    let case = lightweight_cfd::FlowCase {
        geometry: lightweight_cfd::Geometry::Empty,
        ..Default::default()
    };
    let plan = json!({"format":"lightweight-cfd-run-v1", "case":case, "steps":80});
    let cloud = json!({"diameter_m":0.00032,"density_kg_m3":1000.,"gravity_m_s2":[0.,0.,0.],
        "sample_interval_steps":8,"seeds":[seed([0.1,0.2,0.04],[0.;3])]});
    let raw =
        pollster::block_on(dispersed_run_json(&plan.to_string(), &cloud.to_string())).unwrap();
    let report: Value = serde_json::from_str(&raw).unwrap();
    let tau = 1000. * 0.00032_f64.powi(2) / (18. * 0.0008);
    let dt = f64::from(case.time_step_s);
    let relax = -(-dt / tau).exp_m1();
    let (mut x, mut v, mut step) = (0.1, 0., 0);
    for frame in report["snapshots"].as_array().unwrap() {
        while step < frame["step"].as_u64().unwrap() {
            step += 1;
            let u = (step as f64 / 60.).min(1.);
            x += u * dt + (v - u) * tau * relax;
            v += (u - v) * relax;
        }
        let row = &frame["particles"][0];
        assert_eq!(number(&row[3]), 0.);
        assert!(
            (number(&row[0]) - x).abs() < 0.0001,
            "step {step} expected x {x}, got {}",
            row[0]
        );
        assert!(
            (number(&row[4]) - v).abs() < 0.001,
            "step {step} expected vx {v}, got {}",
            row[4]
        );
    }
}
