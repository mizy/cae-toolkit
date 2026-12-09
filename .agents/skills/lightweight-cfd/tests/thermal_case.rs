#![cfg(not(feature = "wide-span"))]
//! Independent checks of conjugate face conductance, heat accounting and transport.
#![cfg(not(target_arch = "wasm32"))]

use lightweight_cfd::{FlowCase, Solver};
use serde_json::{json, Value};

fn example() -> Value {
    serde_json::from_str(include_str!("../web/samples/heated-block.json")).unwrap()
}

async fn create(raw: &Value) -> Solver {
    let case = FlowCase::parse(&raw.to_string()).unwrap();
    Solver::from_case(&case).await.unwrap()
}

async fn advance(solver: &mut Solver, mut count: u32, speed: f32) {
    while count > 0 {
        let n = count.min(16);
        solver.advance_batch(speed, 4, true, n).await.unwrap();
        count -= n;
    }
}

fn close(label: &str, observed: f32, expected: f64, tolerance: f64) {
    assert!(
        (f64::from(observed) - expected).abs() <= tolerance,
        "{label}: observed {observed}; expected {expected} ± {tolerance}"
    );
}

#[test]
fn equilibrium_is_preserved_through_both_materials_and_flow() {
    pollster::block_on(async {
        let mut raw = example();
        raw["thermal"]["solid_heat_source_w_m3"] = json!(0.);
        raw["thermal"]["upper_wall_temperature_k"] = json!(293.15);
        let mut solver = create(&raw).await;
        advance(&mut solver, 80, 1.0).await;
        let m = solver.thermal_metrics();
        for &value in &m[..3] {
            close("equilibrium temperature", value, 293.15, 0.0001);
        }
        for &value in &m[3..] {
            close("equilibrium heat rate", value, 0., 0.0001);
        }
    });
}

#[test]
fn cubic_solid_uses_six_harmonic_faces_and_conserves_input_energy() {
    pollster::block_on(async {
        let mut raw = example();
        // A single solid voxel is surrounded by six fluid neighbours.
        raw["span"] = json!("full");
        raw["geometry"] = json!({"type":"voxel_body","solid_runs":[[(4*40+18)*96+23,1]]});
        raw["thermal"]["initial_temperature_k"] = json!(300.);
        raw["thermal"]["inlet_temperature_k"] = json!(300.);
        raw["thermal"]["fluid_conductivity_w_m_k"] = json!(1.);
        raw["thermal"]["solid_conductivity_w_m_k"] = json!(8.);
        raw["thermal"]["solid_heat_source_w_m3"] = json!(1_600_000.);
        let mut solver = create(&raw).await;
        // With initial equilibrium, the first step heats only the solid by
        // dt*q/(rho cp)=1 K. The second step exchanges heat across six faces.
        let dt = 0.0025;
        let h: f64 = 0.01;
        let solid_capacity = 4000.;
        let source = 1_600_000.;
        let rise = dt * source / solid_capacity;
        let conductance = 2. * 1. * 8. / (1. + 8.);
        let source_per_span = source * h.powi(3) / (8. * h);
        let second_rise = 2. * rise - 6. * dt * conductance * rise / (solid_capacity * h * h);
        for expected in [300. + rise, 300. + second_rise] {
            advance(&mut solver, 1, 1.).await;
            let m = solver.thermal_metrics();
            close("solid maximum", m[1], expected, 0.0002);
            close("fluid minimum", m[0], 300., 0.0001);
            close("source/length", m[3], source_per_span, 0.0002);
            close("wall heat in", m[4], 0., 0.0001);
            close("net advective heat out", m[5], 0., 0.0001);
            close("integrated storage", m[6], source_per_span, 0.003);
            close("whole-domain balance", m[7], 0., 0.003);
        }
    });
}

#[test]
fn warm_inlet_step_matches_one_dimensional_cpu_energy_balance() {
    pollster::block_on(async {
        let mut raw = example();
        raw["geometry"] = json!({"type":"empty"});
        raw["thermal"]["initial_temperature_k"] = json!(300.);
        raw["thermal"]["inlet_temperature_k"] = json!(320.);
        raw["thermal"]["solid_heat_source_w_m3"] = json!(0.);
        raw["thermal"]["advection_scheme"] = json!("upwind");
        let mut solver = create(&raw).await;
        let (h, dt, k, cp, rho, height) = (0.01, 0.0025, 0.5, 1000., 1., 0.4);
        let heat_capacity = rho * cp;
        let mut temperature = [300.; 96];
        let mut step = 0;
        for end in [1, 240, 400, 480, 640] {
            advance(&mut solver, end - step, 1.).await;
            let (mut conduction, mut advection, mut storage) = (0., 0., 0.);
            for n in step + 1..=end {
                let u = (f64::from(n) / 60.).min(1.);
                let old = temperature;
                // Positive direction downstream. Flux is relative to 300 K.
                let flux =
                    |ul: f64, ur: f64, d: f64| heat_capacity * u * (ul - 300.) - k * (ur - ul) / d;
                let west = flux(320., old[0], h / 2.);
                let east = heat_capacity * u * (old[95] - 300.);
                for i in 0..96 {
                    let left = if i == 0 {
                        west
                    } else {
                        flux(old[i - 1], old[i], h)
                    };
                    let right = if i == 95 {
                        east
                    } else {
                        flux(old[i], old[i + 1], h)
                    };
                    temperature[i] += (left - right) * dt / (heat_capacity * h);
                }
                conduction = k * (320. - old[0]) / (h / 2.) * height;
                advection = heat_capacity * u * (old[95] - 320.) * height;
                storage = heat_capacity * h * height / dt
                    * temperature.iter().zip(old).map(|(a, b)| a - b).sum::<f64>();
            }
            let m = solver.thermal_metrics();
            close("outlet bulk", m[2], temperature[95], 0.002);
            close("inlet conduction", m[4], conduction, 0.05);
            close("net advective heat", m[5], advection, 0.5);
            close("storage rate", m[6], storage, 0.5);
            close("balance", m[7], 0., 0.15);
            eprintln!("inlet step {end} T_out {:.7} vs {:.7} K, storage {:.4} vs {:.4} W/m, balance {:.5} W/m",m[2],temperature[95],m[6],storage,m[7]);
            step = end;
        }
    });
}

#[test]
fn fixed_cold_plates_match_transient_slab_solution_at_outlet() {
    pollster::block_on(async {
        let mut raw = example();
        raw["geometry"] = json!({"type":"empty"});
        raw["inlet_speed_m_s"] = json!(0.35);
        raw["thermal"]["initial_temperature_k"] = json!(320.);
        raw["thermal"]["inlet_temperature_k"] = json!(320.);
        raw["thermal"]["lower_wall_temperature_k"] = json!(300.);
        raw["thermal"]["upper_wall_temperature_k"] = json!(300.);
        raw["thermal"]["fluid_conductivity_w_m_k"] = json!(1.);
        raw["thermal"]["solid_heat_source_w_m3"] = json!(0.);
        let mut solver = create(&raw).await;
        advance(&mut solver, 400, 0.35).await;
        // At t=1 s the outlet (x≈0.96 m) is outside penetration of the
        // inlet disturbance. Average the closed-form 1D slab eigenmodes.
        let pi = std::f64::consts::PI;
        let alpha = 0.001;
        let height = 0.4;
        let sum = (1..200)
            .step_by(2)
            .map(|m| {
                let m = f64::from(m);
                (-alpha * (m * pi / height).powi(2)).exp() / m.powi(2)
            })
            .sum::<f64>();
        let expected = 300. + 20. * 8. / pi.powi(2) * sum;
        let m = solver.thermal_metrics();
        close("outlet cooling, continuum slab", m[2], expected, 0.05);
        eprintln!(
            "cooled slab T_out {:.7} vs {:.7} K, balance {:.5} W/m",
            m[2], expected, m[7]
        );
        assert!(
            m[4] < 0. && m[6] < 0.,
            "cold plates must remove energy: {m:?}"
        );
    });
}

#[test]
fn passive_hot_solid_loses_heat_to_surrounding_cool_fluid() {
    pollster::block_on(async {
        let mut raw = example();
        raw["span"] = json!("full");
        raw["geometry"] = json!({"type":"voxel_body","solid_runs":[[(4*40+18)*96+23,1]]});
        raw["thermal"]["initial_temperature_k"] = json!(300.);
        raw["thermal"]["solid_initial_temperature_k"] = json!(315.);
        raw["thermal"]["inlet_temperature_k"] = json!(300.);
        raw["thermal"]["solid_heat_source_w_m3"] = json!(0.);
        raw["thermal"]["fluid_conductivity_w_m_k"] = json!(1.);
        raw["thermal"]["solid_conductivity_w_m_k"] = json!(8.);
        let mut solver = create(&raw).await;
        advance(&mut solver, 1, 1.).await;
        let m = solver.thermal_metrics();
        let h: f64 = 0.01;
        let k_face = 2. * 1. * 8. / (1. + 8.);
        let expected_kelvin = 315. - 0.0025 * 6. * k_face * (315. - 300.) / (4000. * h * h);
        close(
            "hot solid peak after conductive transfer",
            m[1],
            expected_kelvin,
            0.0002,
        );
        // Initial stored energy is positive; with zero external flux and zero
        // source, the rate of change across both phases vanishes.
        for (i, label) in [
            (3, "source"),
            (4, "external conduction"),
            (5, "net advection"),
            (6, "storage change"),
            (7, "heat imbalance"),
        ] {
            close(label, m[i], 0., 0.005);
        }
        let expected_transfer = 6. * h * h * k_face * (315. - 300.) / h / (8. * h);
        close(
            "six-face solid-to-fluid conduction",
            m[8],
            expected_transfer,
            0.0005,
        );
        close("solid storage change", m[9], -expected_transfer, 0.002);
        eprintln!("passive hot solid, all thermal metrics: {m:?}");
    });
}

#[test]
fn mixed_convection_matches_direct_pressure_reference_under_gravity_reversal() {
    pollster::block_on(async {
        // scripts/check_mixed_convection.py computes these reference values by
        // independently advancing energy and solving each pressure system in FP64.
        for (variant, force, max_speed, drop, heat) in [
            (
                "heated lower wall",
                0.00858660,
                0.43471584,
                0.02268817,
                68.97854930,
            ),
            (
                "reversed gravity",
                0.01197144,
                0.49033160,
                0.03138084,
                70.04053774,
            ),
            (
                "no buoyancy",
                0.01025796,
                0.46161577,
                0.02697602,
                69.51788060,
            ),
            (
                "reflected channel",
                0.00858660,
                0.43471584,
                0.02268817,
                68.97854930,
            ),
        ] {
            let mut raw: Value =
                serde_json::from_str(include_str!("../examples/mixed-convection.json")).unwrap();
            if matches!(variant, "reversed gravity" | "reflected channel") {
                raw["thermal"]["buoyancy"]["gravity_m_s2"] = json!([0., 9.81, 0.]);
            }
            if variant == "reflected channel" {
                raw["geometry"]["y_min_m"] = json!(0.26);
                raw["geometry"]["y_max_m"] = json!(0.34);
                raw["thermal"]["upper_wall_temperature_k"] = json!(307.);
                raw["thermal"]["lower_wall_temperature_k"] = json!(300.);
            }
            if variant == "no buoyancy" {
                raw["thermal"]["buoyancy"] = Value::Null;
            }
            let mut solver = create(&raw).await;
            advance(&mut solver, 224, 0.25).await;
            let steps = solver.advance_batch(0.25, 4, true, 16).await.unwrap();
            let f = &steps[steps.len() - lightweight_cfd::FRAME_FLOATS..];
            let dp = solver.flow_metrics()[0];
            let q = solver.thermal_metrics()[8];
            close(variant, f[0], force, 0.00004);
            close("maximum speed", f[3], max_speed, 0.0003);
            close("section pressure drop", dp, drop, 0.0004);
            close("solid to fluid heat transfer", q, heat, 0.06);
            eprintln!("{variant}: F {:.8} N/m, max speed {:.7} m/s, dp {:.7} Pa, solid heat to fluid {:.5} W/m",f[0],f[3],dp,q);
        }
    });
}

#[test]
fn stationary_composite_diffuses_and_buoyant_composite_starts_circulating() {
    pollster::block_on(async {
        for (gravity, speed, max_k, exchange) in [
            (false, 0., 311.257690, 86.42375),
            (true, 0.03044460, 311.258072, 86.86186),
        ] {
            let mut raw: Value =
                serde_json::from_str(include_str!("../web/samples/stationary-conjugate.json"))
                    .unwrap();
            if gravity {
                raw["thermal"]["buoyancy"] = json!({"expansion_per_k":0.003,"reference_temperature_k":300.,"gravity_m_s2":[0.,-9.81,0.]});
            }
            let mut solver = create(&raw).await;
            advance(&mut solver, 224, 0.).await;
            let frames = solver.advance_batch(0., 4, true, 16).await.unwrap();
            let f = &frames[frames.len() - lightweight_cfd::FRAME_FLOATS..];
            let m = solver.thermal_metrics();
            assert_eq!(
                solver.pressure_path(true) == "quiescent-conduction",
                !gravity
            );
            close("actual inlet after 240 steps", f[6], 0., 1e-8);
            close("zero-inlet developed speed", f[3], speed, 0.00015);
            close(
                "maximum temperature during conjugate cooling",
                m[1],
                max_k,
                0.002,
            );
            close("heat crossing the material interface", m[8], exchange, 0.05);
            close("solid storage change", m[9], -exchange, 0.05);
            eprintln!(
                "zero inlet, gravity={gravity}: Umax {:.7}, Tmax {:.6}, interface heat {:.5} W/m",
                f[3], m[1], m[8]
            );
        }
    });
}

#[test]
fn resting_conduction_switches_to_flow_and_retains_momentum_when_inlet_stops() {
    pollster::block_on(async {
        let raw: Value =
            serde_json::from_str(include_str!("../web/samples/stationary-conjugate.json")).unwrap();
        let mut solver = create(&raw).await;
        // Values come from the independently projected FP64 trajectory in
        // check_mixed_convection.py --stationary. Each switch is at a physical step.
        for (count, inlet, speed, max_k, exchange, resting) in [
            (60, 0., 0., 314.100061, 194.58236, true),
            (60, 0.20, 0.3010082, 312.819537, 142.96544, false),
            (1, 0., 0.2209660, 312.801628, 142.37884, false),
            (29, 0., 0.0944630, 312.321407, 118.93951, false),
        ] {
            advance(&mut solver, count - 1, inlet).await;
            let f = solver.advance(inlet, 4, true).await.unwrap();
            let m = solver.thermal_metrics();
            assert_eq!(
                solver.pressure_path(true) == "quiescent-conduction",
                resting
            );
            close("remaining speed", f[3], speed, 0.0002);
            close("uninterrupted solid temperature", m[1], max_k, 0.002);
            close("uninterrupted interface exchange", m[8], exchange, 0.05);
        }
    });
}
