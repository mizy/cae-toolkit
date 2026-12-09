#![cfg(not(feature = "wide-span"))]
#![cfg(not(target_arch = "wasm32"))]

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU32, Ordering};

const CLI: &str = env!("CARGO_BIN_EXE_lightweight-cfd");
const SQUARE: &str = include_str!("../examples/reference-square.json");
static FILE_ID: AtomicU32 = AtomicU32::new(0);

struct Fixture(PathBuf);
impl Fixture {
    fn write(value: &Value) -> Self {
        let id = FILE_ID.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("lightweight-cfd-{}-{id}.json", std::process::id()));
        std::fs::write(&path, value.to_string()).unwrap();
        Self(path)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn invoke(path: &Path, extra: &[&str]) -> Output {
    Command::new(CLI)
        .arg("--case")
        .arg(path)
        .args(extra)
        .output()
        .unwrap()
}
fn run(path: &Path, options: &[&str]) -> Value {
    let out = invoke(path, options);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}
fn number(value: &Value, key: &str) -> f64 {
    value[key].as_f64().unwrap()
}

#[test]
fn physical_case_units_and_polygon_propagate_to_native_results() {
    let mut block: Value = serde_json::from_str(SQUARE).unwrap();
    block["geometry"]["x_min_m"] = json!(0.31);
    block["geometry"]["x_max_m"] = json!(0.44);
    block["inlet_speed_m_s"] = json!(0.77);
    let first = run(&Fixture::write(&block).0, &["--steps", "66", "--json"]);
    block["density_kg_m3"] = json!(2);
    block["outlet_pressure_pa"] = json!(5);
    let second = run(&Fixture::write(&block).0, &["--steps", "66", "--json"]);
    let (a, b) = (&first["final"], &second["final"]);
    let force = number(a, "drag_n_per_m");
    assert!(force > 0.001);
    assert!((number(b, "drag_n_per_m") - 2. * force).abs() < 1e-4);
    for field in ["pressure_min_pa", "pressure_max_pa"] {
        assert!((number(b, field) - 5. - 2. * number(a, field)).abs() < 0.001);
    }
    assert!((number(a, "velocity_max_m_s") - number(b, "velocity_max_m_s")).abs() < 0.0001);
    let (qa, qb) = (&first["final_flow"], &second["final_flow"]);
    assert!((number(qb, "pressure_drop_pa") - 2. * number(qa, "pressure_drop_pa")).abs() < 0.001);
    assert!((number(qb, "inlet_flow_m2_s") - 0.77 * 0.40).abs() < 1e-4);
    assert!((number(qb, "outlet_flow_m2_s") - number(qb, "inlet_flow_m2_s")).abs() < 0.002);
    let skew = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/skew-prism.json");
    let polygon = run(&skew, &["--steps", "32", "--json"]);
    assert_eq!(polygon["case"]["geometry"]["type"], "polygon");
    assert_eq!(polygon["steps"], 32);
    assert!(number(&polygon["final"], "drag_n_per_m") > 0.);
    assert!(number(&polygon, "peak_divergence_per_s") <= 0.08001);
}

#[test]
fn exported_control_changes_and_batch_plan_replay() {
    let case: Value = serde_json::from_str(SQUARE).unwrap();
    let envelope = json!({
        "format":"lightweight-cfd-run-v1","case":case,"steps":44,
        "changes":[{"step":5,"inlet_speed_m_s":0.62},{"step":9,"pressure":"baseline"}],
        "batches":[{"count":2,"repeats":2},{"count":4,"repeats":2},{"count":32,"repeats":1}]
    });
    let first = run(&Fixture::write(&envelope).0, &["--json"]);
    assert_eq!(first["changes"][1]["pressure"], "baseline");
    assert_eq!(first["batches"], envelope["batches"]);
    assert!((number(&first["final"], "inlet_speed_m_s") - 0.62 * 44. / 60.).abs() < 1e-6);
    assert!(first["solver_revision"].is_string());
    assert!(!first["device"].is_null());
    let mut different_revision = first.clone();
    different_revision["solver_revision"] = json!("fixture-old-revision");
    let out = invoke(&Fixture::write(&different_revision).0, &["--json"]);
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("fixture-old-revision"));
    let second: Value = serde_json::from_slice(&out.stdout).unwrap();
    for key in [
        "drag_n_per_m",
        "pressure_min_pa",
        "pressure_max_pa",
        "velocity_max_m_s",
    ] {
        assert!((number(&first["final"], key) - number(&second["final"], key)).abs() < 1e-5);
    }
}

#[test]
fn rejects_invalid_case_and_inconsistent_run_before_csv_output() {
    let mut block: Value = serde_json::from_str(SQUARE).unwrap();
    block["geometry"]["x_max_m"] = json!(0.2);
    let broken = Fixture::write(&block);
    let out = invoke(&broken.0, &["--json"]);
    assert!(!out.status.success() && out.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out.stderr).contains("bounds"));
    let case: Value = serde_json::from_str(SQUARE).unwrap();
    let bad = Fixture::write(
        &json!({"format":"lightweight-cfd-run-v1","case":case,"steps":4,
        "changes":[{"step":3,"inlet_speed_m_s":0.8}],"batches":[{"count":4,"repeats":1}]}),
    );
    let out = invoke(&bad.0, &[]);
    assert!(!out.status.success() && out.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out.stderr).contains("boundary"));
}

#[test]
fn rescaled_domain_preserves_dimensionless_flow_and_physical_units() {
    // x'=s x, t'=s t, nu'=s nu: identical nondimensional MAC problem.
    let mut base: Value = serde_json::from_str(SQUARE).unwrap();
    base["cell_size_m"] = json!(0.01);
    base["time_step_s"] = json!(0.0025);
    base["pressure"] = json!("baseline");
    let reference = run(&Fixture::write(&base).0, &["--steps", "64", "--json"]);
    let s = 2.;
    for key in ["cell_size_m", "time_step_s", "kinematic_viscosity_m2_s"] {
        base[key] = json!(number(&base, key) * s);
    }
    for key in ["x_min_m", "x_max_m", "y_min_m", "y_max_m"] {
        base["geometry"][key] = json!(number(&base["geometry"], key) * s);
    }
    let scaled = run(&Fixture::write(&base).0, &["--steps", "64", "--json"]);
    let (a, b) = (&reference["final"], &scaled["final"]);
    assert!((number(b, "time_s") - s * number(a, "time_s")).abs() < 1e-6);
    assert!((number(b, "drag_n_per_m") / number(a, "drag_n_per_m") - s).abs() < 0.02);
    assert!((number(b, "velocity_max_m_s") - number(a, "velocity_max_m_s")).abs() < 0.005);
    let (qa, qb) = (&reference["final_flow"], &scaled["final_flow"]);
    assert!((number(qb, "inlet_flow_m2_s") - s * number(qa, "inlet_flow_m2_s")).abs() < 1e-5);
    assert!((number(qb, "pressure_drop_pa") - number(qa, "pressure_drop_pa")).abs() < 0.02);
    assert!(scaled["raster"].is_object());
    assert!((scaled["domain_size_m"][0].as_f64().unwrap() - 1.92).abs() < 1e-6);
}
