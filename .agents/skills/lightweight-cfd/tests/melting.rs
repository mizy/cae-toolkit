#![cfg(not(feature = "wide-span"))]
#![cfg(not(target_arch = "wasm32"))]
use lightweight_cfd::{FlowCase, Solver};
use serde_json::{json, Value};

fn calorimeter(initial: f32, source: f32, ts: f32, tl: f32) -> FlowCase {
    let mut raw: Value =
        serde_json::from_str(include_str!("../web/samples/phase-store.json")).unwrap();
    raw["thermal"] = json!({
        "initial_temperature_k":initial,"inlet_temperature_k":initial,"fluid_cp_j_kg_k":1000.,
        "fluid_conductivity_w_m_k":1e-8,"solid_density_kg_m3":1.,"solid_cp_j_kg_k":1000.,
        "solid_conductivity_w_m_k":1e-8,"solid_heat_source_w_m3":source,
        "melting":{"solidus_k":ts,"liquidus_k":tl,"latent_heat_j_kg":5000.}});
    FlowCase::parse(&raw.to_string()).unwrap()
}

#[test]
fn isothermal_melting_and_freezing_consume_and_release_latent_energy() {
    pollster::block_on(async {
        for (initial, source, expected_fraction) in [
            (300., 400000., vec![0., 0.2, 0.4, 0.6, 0.8, 1., 1.]),
            (303., -400000., vec![1., 1., 0.8, 0.6, 0.4, 0.2, 0.]),
        ] {
            let mut solver = Solver::from_case(&calorimeter(initial, source, 301., 301.))
                .await
                .unwrap();
            let mut last_fraction = solver.thermal_metrics()[10];
            for expected in expected_fraction {
                solver.advance(0., 4, true).await.unwrap();
                let m = solver.thermal_metrics();
                assert!((m[10] - expected).abs() < 2e-5, "{m:?}");
                if expected > 0. && expected < 1. {
                    let solid_temperature = if source > 0. { m[1] } else { m[0] };
                    assert!((solid_temperature - 301.).abs() < 0.001, "{m:?}");
                }
                let expected_latent = (expected - last_fraction) * 5000. * 0.0064 / 0.0025;
                assert!((m[11] - expected_latent).abs() < 0.03, "{m:?}");
                assert!((m[9] - source * 0.0064).abs() < 0.03 && m[7].abs() < 0.03);
                last_fraction = expected;
            }
        }
    });
}
#[test]
fn partially_melted_initial_material_crosses_liquidus_in_a_single_step() {
    pollster::block_on(async {
        let mut solver = Solver::from_case(&calorimeter(302., 2400000., 301., 303.))
            .await
            .unwrap();
        assert!((solver.thermal_metrics()[10] - 0.5_f32).abs() < 1e-6);
        solver.advance(0., 4, true).await.unwrap();
        let m = solver.thermal_metrics();
        // 6 kJ/kg supplied: 1 kJ/kg warms to liquidus, 2.5 kJ/kg melts the
        // remaining half, and 2.5 kJ/kg raises the fully liquid material to 305.5 K.
        assert!(
            (m[1] - 305.5).abs() < 0.001 && (m[10] - 1.).abs() < 1e-6,
            "{m:?}"
        );
    });
}

#[test]
fn rejects_invalid_phase_diagram_and_missing_material_before_gpu_setup() {
    let mut case = calorimeter(300., 0., 301., 303.);
    case.thermal
        .as_mut()
        .unwrap()
        .melting
        .as_mut()
        .unwrap()
        .liquidus_k = 300.;
    assert!(case.validate().is_err());
    let mut case = calorimeter(300., 0., 301., 303.);
    case.thermal
        .as_mut()
        .unwrap()
        .melting
        .as_mut()
        .unwrap()
        .latent_heat_j_kg = 0.;
    assert!(case.validate().is_err());
    let mut case = calorimeter(300., 0., 301., 303.);
    case.geometry = lightweight_cfd::Geometry::Empty;
    assert!(case.validate().is_err());
}
