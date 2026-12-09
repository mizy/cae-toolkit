#![cfg(not(feature = "wide-span"))]
use lightweight_cfd::{predicted_case_json, FlowCase, NX, NY};
use serde_json::{json, Value};

fn packet() -> (Value, Value) {
    let case: Value =
        serde_json::from_str(include_str!("../web/samples/pressure-splitter.json")).unwrap();
    let nodes: Vec<f32> = (0..=NY)
        .flat_map(|j| (0..=NX).map(move |_| j as f32 * 0.00001))
        .collect();
    let packet = json!({"format":"lightweight-cfd-predicted-psi-v1", "case":case,
        "streamfunction_m2_s":nodes, "model_sha256":"a".repeat(64), "field_sha256":"b".repeat(64),
        "forecast_time_s":12.});
    (case, packet)
}

#[test]
fn replay_keeps_the_exact_target_and_checkpoint() {
    let (case, packet) = packet();
    let expected = FlowCase::parse(&case.to_string()).unwrap();
    let seeded = predicted_case_json(&case.to_string(), &packet.to_string()).unwrap();
    let mut parsed = FlowCase::parse(&seeded).unwrap();
    assert!(parsed.initial_flow.take().is_some());
    assert_eq!(parsed, expected);
    let mut replay: Value = serde_json::from_str(&seeded).unwrap();
    assert_eq!(replay["initial_flow"]["prediction"]["forecast_time_s"], 12.);
    assert_eq!(
        replay["initial_flow"]["prediction"]["model_sha256"],
        packet["model_sha256"]
    );
    replay["inlet_pressure_pa"] = json!(0.19);
    assert!(FlowCase::parse(&replay.to_string()).is_err());
}

#[test]
fn rejects_wrong_target_bad_metadata_and_excessive_speed() {
    let (case, base) = packet();
    for (key, value) in [
        ("model_sha256", json!("wrong")),
        ("forecast_time_s", json!(-1.)),
        ("streamfunction_m2_s", json!([0., 0.])),
        ("format", json!("newer")),
    ] {
        let mut p = base.clone();
        p[key] = value;
        assert!(
            predicted_case_json(&case.to_string(), &p.to_string()).is_err(),
            "{key}"
        );
    }
    let mut p = base.clone();
    p["case"]["outlet_pressure_pa"] = json!(1.);
    assert!(predicted_case_json(&case.to_string(), &p.to_string()).is_err());
    let mut p = base;
    p["streamfunction_m2_s"][(2 * NX) as usize] = json!(100.);
    assert!(predicted_case_json(&case.to_string(), &p.to_string())
        .unwrap_err()
        .contains("transport number"));
}
