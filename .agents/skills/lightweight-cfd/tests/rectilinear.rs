#![cfg(all(feature = "wide-span", not(target_arch = "wasm32")))]
use lightweight_cfd::{FlowCase, ReplayPlan};
use serde_json::Value;
use std::process::Command;

#[test]
fn graded_projection_uses_physical_area_and_exports_replayable_coordinates() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/web/samples/ahmed-25.json");
    let case = FlowCase::parse(include_str!("../web/samples/ahmed-25.json")).unwrap();
    let mut invalid = case.clone();
    invalid.cell_edges_m.as_mut().unwrap()[0][2] = 0.;
    assert!(invalid.validate().is_err());

    let run = |format: &str| {
        let output = Command::new(env!("CARGO_BIN_EXE_lightweight-cfd"))
            .args(["--case", path, "--steps", "64", format])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap()
    };
    let report: Value = serde_json::from_str(&run("--json")).unwrap();
    let inlet = 40. * 1.4 * 1.87;
    for port in ["inlet_flow_m3_s", "outlet_flow_m3_s"] {
        let q = report["final_flow"][port].as_f64().unwrap();
        assert!((q / inlet - 1.).abs() < 1e-4, "{port}: {q}");
    }
    assert!(report["peak_divergence_per_s"].as_f64().unwrap() <= 1.5);
    let field = run("--vtr");
    assert!(field.contains("<Coordinates>"));
    let plan = ReplayPlan::parse(&field).unwrap();
    assert_eq!(plan.steps(), 64);
    assert_eq!(plan.case().cell_edges_m, case.cell_edges_m);
}
