use lightweight_cfd::{planar_mac_grid_json, PlanarMacPlan};
use serde_json::{json, Value};

const CHANNEL: &str = include_str!("../web/samples/planar-channel.json");
const RAMP: &str = include_str!("../web/samples/planar-ramp.json");
const PRESSURE_CHANNEL: &str = include_str!("../web/samples/planar-poiseuille.json");

fn model(s: &str) -> Value {
    serde_json::from_str(s).unwrap()
}

fn number(v: &Value) -> f64 {
    v.as_f64().unwrap()
}

#[test]
fn planar_grid_preserves_exact_cut_area_and_rejects_invalid_shapes() {
    let mesh = model(&planar_mac_grid_json(RAMP).unwrap());
    let grid = &mesh["grid"];
    // The solid is a 0.05 m base plus a 0.22 m rectangle and 0.14 m triangle above it.
    let expected = 0.8 * 0.05 + (0.14802905 - 0.05) * (0.22 + 0.14 / 2.);
    assert!((number(&grid["solid_area_m2"]) - expected).abs() < 1e-7);
    assert!(grid["cut_cells"].as_u64().unwrap() > 0);
    let faces = grid["faces"].as_array().unwrap();
    assert!(faces.iter().all(|f| f["axis"].as_u64().unwrap() < 2));
    let cut_inlet: f64 = faces
        .iter()
        .filter(|f| f["negative_cell"].is_null())
        .map(|f| number(&f["open_length_m"]))
        .sum();
    assert!((cut_inlet - (0.4 - 0.14802905)).abs() < 1e-6);
    let partial = faces
        .iter()
        .find(|f| f["negative_cell"].is_null() && number(&f["open_length_m"]) < 0.01)
        .unwrap();
    assert!((number(&partial["open_center_m"][1]) - (0.14802905 + 0.15) / 2.).abs() < 1e-6);

    let mut input = model(CHANNEL);
    input["grid"] = json!({"cell_edges_m":[[0,0.1,0.3,0.8],[0,0.15,0.26,0.4]]});
    let graded = model(&planar_mac_grid_json(&input.to_string()).unwrap());
    assert_eq!(graded["grid"]["fluid_cells"], 9);
    input["geometry"]["solids"] = json!([[[0.2, 0.1], [0.4, 0.3], [0.2, 0.3], [0.4, 0.1]]]);
    assert!(planar_mac_grid_json(&input.to_string())
        .unwrap_err()
        .contains("intersects itself"));
    input["geometry"]["solids"] = json!([[[0.2, 0.1], [0.7, 0.1], [0.7, 0.4], [0.2, 0.4]]]);
    input["grid"] = json!({"cells":[16,8]});
    input["geometry"]["solids"][0][2][0] = json!(1.2);
    assert!(planar_mac_grid_json(&input.to_string())
        .unwrap_err()
        .contains("outside bounds"));
}

async fn run(input: &str, steps: u32) -> Value {
    let mut solver = PlanarMacPlan::prepare(input)
        .unwrap()
        .start()
        .await
        .unwrap();
    for _ in 0..steps {
        solver.advance().await.unwrap();
    }
    model(&solver.snapshot_json(true).await.unwrap())
}

fn check_flux_balance(field: &Value) {
    let mut fluxes = vec![0.; field["cell_field"].as_array().unwrap().len()];
    let mut inlet = 0.;
    let mut outlet = 0.;
    for (face, row) in field["grid"]["faces"]
        .as_array()
        .unwrap()
        .iter()
        .zip(field["face_field"].as_array().unwrap())
    {
        let flux = number(&row[1]);
        if let Some(lo) = face["negative_cell"].as_u64() {
            fluxes[lo as usize] += flux;
        } else {
            inlet += flux;
        }
        if let Some(hi) = face["positive_cell"].as_u64() {
            fluxes[hi as usize] -= flux;
        } else {
            outlet += flux;
        }
    }
    let tol = number(&field["divergence_tolerance_s_inv"]);
    for cell in field["grid"]["cells"].as_array().unwrap() {
        let Some(index) = cell["value_index"].as_u64() else {
            continue;
        };
        let bounds = &cell["bounds_m"];
        let area = (number(&bounds[1][0]) - number(&bounds[0][0]))
            * (number(&bounds[1][1]) - number(&bounds[0][1]))
            * number(&cell["fluid_fraction"]);
        assert!(fluxes[index as usize].abs() / area <= tol + 1e-4);
    }
    assert!((inlet - number(&field["inlet_flux_m2_s"])).abs() < 5e-7);
    assert!((outlet - number(&field["outlet_flux_m2_s"])).abs() < 5e-7);
    assert!(number(&field["peak"]["momentum_transport_number"]) <= 1.);
}

#[test]
fn planar_mac_runs_and_retains_the_shared_flux_balance() {
    pollster::block_on(async {
        let channel = run(CHANNEL, 160).await;
        assert_eq!(channel["case"]["momentum_scheme"], "linear_upwind");
        assert_eq!(channel["step"], 160);
        for row in channel["cell_field"].as_array().unwrap() {
            assert_eq!(row.as_array().unwrap().len(), 3);
            assert!((number(&row[0]) - 1.).abs() < 0.001);
            assert!(number(&row[1]).abs() < 0.001);
        }
        check_flux_balance(&channel);

        let ramp = run(RAMP, 240).await;
        let mut config = model(RAMP);
        config["momentum_scheme"] = json!("upwind");
        let first_order = run(&config.to_string(), 240).await;
        assert_eq!(ramp["grid"], first_order["grid"]);
        assert_ne!(ramp["cell_field"], first_order["cell_field"]);
        check_flux_balance(&ramp);
    });
}

#[test]
fn pressure_ports_drive_the_planar_channel_from_rest() {
    let mut ambiguous = model(PRESSURE_CHANNEL);
    ambiguous["boundary_conditions"]["inlet_speed_m_s"] = json!(0.2);
    assert!(planar_mac_grid_json(&ambiguous.to_string()).unwrap_err().contains("exactly one"));

    pollster::block_on(async {
        let field = run(PRESSURE_CHANNEL, 400).await;
        check_flux_balance(&field);
        let cells = field["grid"]["cells"].as_array().unwrap();
        let values = field["cell_field"].as_array().unwrap();
        assert_eq!(values.len(), 96 * 40);
        // The centre strip remains almost uniform along x and starts to
        // accelerate under G/rho. The fully developed wall profile comes later.
        for i in 19 * 96..20 * 96 {
            let v = &values[i];
            assert!((number(&v[0]) - 0.0515).abs() < 1e-4);
            assert!(number(&v[1]).abs() < 1e-6);
            let bounds = &cells[i]["bounds_m"];
            let x = 0.5 * (number(&bounds[0][0]) + number(&bounds[1][0]));
            assert!((number(&v[2]) - 0.05 * (1. - x / 0.96)).abs() < 1e-6);
        }
    });
}

#[test]
fn steady_windows_exclude_the_inlet_ramp_and_include_it_in_the_budget() {
    pollster::block_on(async {
        let mut solver = PlanarMacPlan::prepare(RAMP).unwrap().start().await.unwrap();
        let mut policy = json!({
            "window_steps": 20, "sample_stride_steps": 10, "consecutive_windows": 2,
            "max_steps": 199, "relative_change": 1e-4, "velocity_absolute_m_s": 1e-5,
            "pressure_absolute_pa": 1e-5, "flow_absolute_m2_s": 1e-7
        });
        assert!(solver.start_steady(&policy.to_string()).await.is_err());
        assert_eq!(solver.accepted_steps(), 0);
        policy["max_steps"] = json!(200);
        solver.start_steady(&policy.to_string()).await.unwrap();
        assert_eq!(solver.accepted_steps(), 160);
        assert!(solver.advance_steady_window().await.unwrap());
        assert!(!solver.advance_steady_window().await.unwrap());
        let field = model(&solver.snapshot_json(true).await.unwrap());
        assert_eq!(field["steady"]["windows"][0]["end_step"], 180);
        assert_eq!(field["steady"]["windows"][1]["end_step"], 200);
        check_flux_balance(&field);
    });
}

#[test]
fn parabolic_planar_inlet_preserves_the_prescribed_mean_flux() {
    let mut config = model(CHANNEL);
    config["boundary_conditions"]["inlet_profile"] = json!("parabolic");
    pollster::block_on(async {
        let field = run(&config.to_string(), 60).await;
        let bc = &field["case"]["boundary_conditions"];
        let speed = number(&bc["inlet_speed_m_s"]);
        let height = 0.4;
        let mut port_faces = 0;
        for (face, value) in field["grid"]["faces"].as_array().unwrap().iter()
            .zip(field["face_field"].as_array().unwrap())
        {
            if !face["negative_cell"].is_null() { continue; }
            let eta = number(&face["open_center_m"][1]) / height;
            let half = number(&face["open_length_m"]) / (2. * height);
            let expected = 6. * speed * (eta * (1. - eta) - half * half / 3.);
            assert!((number(&value[0]) - expected).abs() < 2e-6);
            port_faces += 1;
        }
        assert!(port_faces > 2);
        assert!((number(&field["inlet_flux_m2_s"]) - height * speed).abs() < 2e-6);
        check_flux_balance(&field);
    });
}
