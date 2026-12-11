use lightweight_cfd::{
    local_grid_preview_json, LocalAdaptiveTimeStep, LocalMacCase, LocalMacPlan, LocalMomentumScheme,
    TunnelWall, WindTunnel,
};
use serde_json::Value;
use std::fmt::Write;

fn fixture() -> (Vec<u8>, LocalMacCase) {
    box_fixture([0.265625, 0.0, 0.390625], [0.359375, 0.1875, 0.484375])
}

#[test]
fn adaptive_transient_tracks_accepted_physical_time() {
    let (stl, mut case) = fixture();
    case.dual_momentum = true;
    case.adaptive_time_step = Some(LocalAdaptiveTimeStep {
        target_cfl: 0.8,
        min_step_s: 0.00025,
        max_step_s: 0.003,
    });
    let input = serde_json::to_string(&case).unwrap();
    pollster::block_on(async {
        let mut solver = LocalMacPlan::prepare(&stl, &input).unwrap()
            .with_gaussian_pressure().unwrap().start().await.unwrap();
        assert!(solver.settle_json("{}", 0.).await.unwrap_err().contains("steady pseudo-time"));
        let mut previous_time = 0.;
        for _ in 0..12 {
            solver.advance().await.unwrap();
            let result: Value = serde_json::from_str(&solver.snapshot_json().await.unwrap()).unwrap();
            let time = result["time_s"].as_f64().unwrap();
            let dt = result["adaptive_time_step"]["last_step_s"].as_f64().unwrap();
            assert!((time - previous_time - dt).abs() < 1e-9);
            assert!(result["adaptive_time_step"]["peak_divergence_gate_ratio"].as_f64().unwrap() <= 1.);
            assert!(result["peak"]["momentum_transport_number"].as_f64().unwrap() <= 1.);
            previous_time = time;
        }
        assert!(previous_time > 12. * f64::from(case.time_step_s));
        let output_time = previous_time + 0.0001;
        solver.advance_until(output_time).await.unwrap();
        let result: Value = serde_json::from_str(&solver.snapshot_json().await.unwrap()).unwrap();
        assert!((result["time_s"].as_f64().unwrap() - output_time).abs() < 1e-8);
        assert_eq!(result["step"], 13);
    });
}

fn box_fixture(lo: [f32; 3], hi: [f32; 3]) -> (Vec<u8>, LocalMacCase) {
    let vertices = [
        [lo[0], lo[1], lo[2]],
        [hi[0], lo[1], lo[2]],
        [hi[0], hi[1], lo[2]],
        [lo[0], hi[1], lo[2]],
        [lo[0], lo[1], hi[2]],
        [hi[0], lo[1], hi[2]],
        [hi[0], hi[1], hi[2]],
        [lo[0], hi[1], hi[2]],
    ];
    let mut stl = String::from("solid local-test\n");
    for [a, b, c, d] in [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ] {
        for triangle in [[a, b, c], [a, c, d]] {
            stl.push_str("facet normal 0 0 0\nouter loop\n");
            for vertex in triangle {
                let [x, y, z] = vertices[vertex];
                writeln!(&mut stl, "vertex {x} {y} {z}").unwrap();
            }
            stl.push_str("endloop\nendfacet\n");
        }
    }
    stl.push_str("endsolid local-test\n");
    let case = LocalMacCase {
        cell_edges_m: std::array::from_fn(|_| (0..=8).map(|i| i as f32 / 8.).collect()),
        max_cells: 1_500,
        narrow_wake_refinement: false,
        wind_tunnel: WindTunnel {
            floor: TunnelWall::NoSlip,
            ceiling: TunnelWall::Slip,
            sides: TunnelWall::Slip,
        },
        inlet_speed_m_s: 0.3,
        inlet_pressure_pa: None,
        outlet_pressure_pa: 0.,
        density_kg_m3: 1.2,
        sound_speed_m_s: None,
        kinematic_viscosity_m2_s: 2e-4,
        time_step_s: 0.001,
        adaptive_time_step: None,
        max_fractional_volume_imbalance_per_step: 2e-5,
        inlet_ramp_steps: 15,
        dual_momentum: false,
        momentum_scheme: None,
        dual_reconstruction: false,
        dual_centroid_reconstruction: false,
        sealed_wall_transfer: false,
        cut_transport_correction: false,
        wale_coefficient: None,
        smagorinsky_coefficient: None,
        volume_weighted_face_momentum: false,
        scale_to_m: 1.,
    };
    (stl.into_bytes(), case)
}

#[test]
fn local_steady_distinguishes_confirmation_from_exhausted_budgets() {
    let (stl, mut case) = fixture();
    case.inlet_speed_m_s = 0.;
    case.inlet_ramp_steps = 0;
    let case = serde_json::to_string(&case).unwrap();
    pollster::block_on(async {
        for (max_steps, setup_s, expected, steps) in [
            (100, 0., "settled", 8),
            (7, 0., "budget_exhausted", 7),
            (100, 60., "wall_budget_exhausted", 0),
        ] {
            let mut solver = LocalMacPlan::prepare(&stl, &case).unwrap().start().await.unwrap();
            let policy = serde_json::json!({"max_steps":max_steps, "window_s":0.004,
                                           "consecutive_windows":2});
            let result: Value = serde_json::from_str(&solver.settle_json(&policy.to_string(), setup_s)
                .await.unwrap()).unwrap();
            assert_eq!(result["step"], steps);
            assert_eq!(result["steady"]["status"], expected);
        }
    });
}

#[test]
fn narrow_wake_stays_in_budget_and_keeps_cut_leaves() {
    let (stl, mut case) = box_fixture([0.125, 0., 0.4], [0.6875, 0.1875, 0.48]);
    case.cell_edges_m[0] = (0..=12).map(|i| i as f32 * 0.125).collect();
    case.max_cells = 2200;
    case.dual_momentum = true;
    let base: Value = serde_json::from_str(&local_grid_preview_json(
        &stl, &serde_json::to_string(&case).unwrap(), true).unwrap()).unwrap();
    case.narrow_wake_refinement = true;
    let config = serde_json::to_string(&case).unwrap();
    let narrow: Value = serde_json::from_str(&local_grid_preview_json(&stl, &config, true).unwrap()).unwrap();
    assert!(narrow["mesh"]["wake_box_m"].is_array());
    assert!(narrow["mesh"]["leaf_cells"].as_u64().unwrap() <= case.max_cells as u64);
    let tail = narrow["mesh"]["fine_box_m"][1][0].as_f64().unwrap();
    let near = |grid: &Value| grid["leaves"].as_array().unwrap().iter()
        .filter(|leaf| leaf["bounds_m"][1][0].as_f64().unwrap() <= tail)
        .map(|leaf| (&leaf["bounds_m"], &leaf["fluid_fraction"]))
        .map(|(bounds, fraction)| (bounds.clone(), fraction.clone())).collect::<Vec<_>>();
    assert_eq!(near(&base), near(&narrow));
    pollster::block_on(async {
        let mut solver = LocalMacPlan::prepare(&stl, &config).unwrap().start().await.unwrap();
        for _ in 0..12 { solver.advance().await.unwrap(); }
        assert_eq!(solver.accepted_steps(), 12);
    });
}

#[test]
fn auto_grid_pays_for_its_leaves_and_tiles_every_coarse_interface() {
    let (stl, case) = fixture();
    let view = local_grid_preview_json(&stl, &serde_json::to_string(&case).unwrap(), true).unwrap();
    let view: Value = serde_json::from_str(&view).unwrap();
    let mesh = &view["mesh"];
    let count = |k: &str| mesh[k].as_u64().unwrap();
    assert_eq!(
        count("leaf_cells"),
        count("parent_cells") + 7 * count("refined_parents")
    );
    assert!(count("leaf_cells") <= case.max_cells as u64);
    assert!(count("refined_parents") < count("parent_cells"));
    assert!(count("interface_coarse_sides") > 0);
    assert_eq!(
        count("interface_fine_faces"),
        4 * count("interface_coarse_sides")
    );
    assert!(
        mesh["maximum_interface_area_relative_error"]
            .as_f64()
            .unwrap()
            < 1e-6
    );
    assert!(mesh["blockers"].as_array().unwrap().is_empty(), "{mesh}");
}

#[test]
fn local_mac_checks_projection_with_a_shared_coarse_fine_flux() {
    let (stl, case) = fixture();
    pollster::block_on(async {
        let mut solver = LocalMacPlan::prepare(&stl, &serde_json::to_string(&case).unwrap())
            .unwrap()
            .start()
            .await
            .unwrap();
        for _ in 0..24 {
            solver.advance().await.unwrap();
        }
        let output: Value = serde_json::from_str(&solver.snapshot_json().await.unwrap()).unwrap();
        assert_eq!(output["step"], 24);
        let value = |name: &str| output[name].as_f64().unwrap();
        let peak = |name: &str| output["peak"][name].as_f64().unwrap();
        assert!(peak("max_abs_divergence_s_inv") <= value("divergence_tolerance_s_inv"));
        assert!(peak("momentum_transport_number") <= 1.);
        assert!((value("inlet_flux_m3_s") - 0.3).abs() < 1e-6);
        assert!((value("inlet_flux_m3_s") - value("outlet_flux_m3_s")).abs() < 3e-3);
        assert!(value("inlet_pressure_area_integral_pa_m2").abs() > 1e-4);
    });
}

#[test]
fn gaussian_pressure_guess_preserves_the_accepted_local_solution() {
    let (stl, mut case) = fixture();
    case.max_fractional_volume_imbalance_per_step = 2e-6;
    let case = serde_json::to_string(&case).unwrap();
    pollster::block_on(async {
        let baseline = LocalMacPlan::prepare(&stl, &case).unwrap();
        let gaussian = LocalMacPlan::prepare(&stl, &case)
            .unwrap()
            .with_gaussian_pressure()
            .unwrap();
        let mut fields = Vec::new();
        for (plan, kernels) in [(baseline, 0), (gaussian, 32)] {
            let mut solver = plan.start().await.unwrap();
            for _ in 0..24 {
                solver.advance().await.unwrap();
            }
            let output: Value =
                serde_json::from_str(&solver.snapshot_json().await.unwrap()).unwrap();
            assert_eq!(output["step"], 24);
            assert_eq!(output["gaussian_pressure_kernels"], kernels);
            assert!(
                output["peak"]["max_abs_divergence_s_inv"].as_f64().unwrap()
                    <= output["divergence_tolerance_s_inv"].as_f64().unwrap()
            );
            assert!(
                output["peak"]["momentum_transport_number"]
                    .as_f64()
                    .unwrap()
                    <= 1.
            );
            fields.push(output);
        }
        let baseline = fields[0]["cell_field"].as_array().unwrap();
        let gaussian = fields[1]["cell_field"].as_array().unwrap();
        assert_eq!(baseline.len(), gaussian.len());
        for (a, b) in baseline.iter().zip(gaussian) {
            for (component, limit) in [0.002, 0.002, 0.002, 0.08].into_iter().enumerate() {
                let difference =
                    (a[component].as_f64().unwrap() - b[component].as_f64().unwrap()).abs();
                assert!(
                    difference < limit,
                    "component {component}: {difference} >= {limit}"
                );
            }
        }
    });
}

#[test]
fn ahmed_rejects_the_unresolved_cut_face_without_committing_the_step() {
    let surface = include_bytes!("../web/samples/ahmed-standard-25.stl");
    let case_json = include_str!("../examples/ahmed-local-pressure.json");
    pollster::block_on(async {
        let mut solver = LocalMacPlan::prepare(surface, case_json)
            .unwrap()
            .start()
            .await
            .unwrap();
        for _ in 0..256 {
            solver.advance().await.unwrap();
        }
        loop {
            assert!(
                solver.accepted_steps() < 500,
                "the unresolved cut face was accepted"
            );
            if let Err(error) = solver.advance().await {
                assert!(
                    error.contains("rejected projected face speed") && error.contains("Mach"),
                    "{error}"
                );
                break;
            }
        }
        let last_accepted = solver.accepted_steps();
        let previous: Value = serde_json::from_str(&solver.snapshot_json().await.unwrap()).unwrap();
        assert!(solver.advance().await.is_err());
        let failed_retry: Value =
            serde_json::from_str(&solver.snapshot_json().await.unwrap()).unwrap();
        assert_eq!(solver.accepted_steps(), last_accepted);
        assert_eq!(failed_retry["cell_field"], previous["cell_field"]);
        let peak = &previous["peak"];
        assert!(peak["maximum_normal_speed_m_s"].as_f64().unwrap() <= 0.3 * 343.);
        assert!(peak["momentum_transport_number"].as_f64().unwrap() <= 1.);
        assert!(
            peak["max_abs_divergence_s_inv"].as_f64().unwrap()
                <= previous["divergence_tolerance_s_inv"].as_f64().unwrap()
        );
    });
}

#[test]
fn cut_face_momentum_keeps_the_same_pressure_mesh_and_conserves_port_flow() {
    let (stl, mut case) = fixture();
    case.max_cells = 512;
    let original = serde_json::to_string(&case).unwrap();
    case.dual_momentum = true;
    let cut = serde_json::to_string(&case).unwrap();
    let preview = |input| -> Value {
        serde_json::from_str(&local_grid_preview_json(&stl, input, true).unwrap()).unwrap()
    };
    let [before, after] = [&original, &cut].map(|input| preview(input.as_str()));
    assert_eq!(before["mesh"], after["mesh"]);
    assert_eq!(before["leaves"], after["leaves"]);
    pollster::block_on(async {
        let mut solver = LocalMacPlan::prepare(&stl, &cut)
            .unwrap()
            .start()
            .await
            .unwrap();
        for _ in 0..48 {
            solver.advance().await.unwrap();
        }
        let output: Value = serde_json::from_str(&solver.snapshot_json().await.unwrap()).unwrap();
        let read = |key: &str| output[key].as_f64().unwrap();
        assert_eq!(output["step"], 48);
        assert_eq!(output["case"]["dual_momentum"], true);
        assert!((read("inlet_flux_m3_s") - read("outlet_flux_m3_s")).abs() < 3e-3);
        assert!(
            output["peak"]["momentum_transport_number"]
                .as_f64()
                .unwrap()
                < 1.
        );
        assert!(
            output["peak"]["max_abs_divergence_s_inv"].as_f64().unwrap()
                <= read("divergence_tolerance_s_inv")
        );
    });
}

#[test]
fn cut_face_momentum_builds_two_level_interfaces() {
    let (stl, mut case) = fixture();
    case.max_cells = 1_500;
    let original = serde_json::to_string(&case).unwrap();
    case.dual_momentum = true;
    let cut = serde_json::to_string(&case).unwrap();
    let preview = |input| -> Value {
        serde_json::from_str(&local_grid_preview_json(&stl, input, true).unwrap()).unwrap()
    };
    let [before, after] = [&original, &cut].map(|input| preview(input.as_str()));
    assert_eq!(before["mesh"], after["mesh"]);
    assert_eq!(before["leaves"], after["leaves"]);
    assert!(before["mesh"]["refined_parents"].as_u64().unwrap() > 0);
    assert!(before["mesh"]["interface_coarse_sides"].as_u64().unwrap() > 0);
    pollster::block_on(async {
        let mut solver = LocalMacPlan::prepare(&stl, &cut)
            .unwrap()
            .start()
            .await
            .unwrap();
        for _ in 0..48 {
            solver.advance().await.unwrap();
        }
        let output: Value = serde_json::from_str(&solver.snapshot_json().await.unwrap()).unwrap();
        let read = |key: &str| output[key].as_f64().unwrap();
        assert_eq!(output["step"], 48);
        assert_eq!(output["case"]["dual_momentum"], true);
        assert!((read("inlet_flux_m3_s") - read("outlet_flux_m3_s")).abs() < 3e-3);
        assert!(
            output["peak"]["momentum_transport_number"]
                .as_f64()
                .unwrap()
                < 1.
        );
        assert!(
            output["peak"]["max_abs_divergence_s_inv"].as_f64().unwrap()
                <= read("divergence_tolerance_s_inv")
        );
    });
}

#[test]
fn json_momentum_schemes_run_on_single_and_two_level_meshes() {
    let (stl, mut case) = fixture();
    case.dual_momentum = true;
    pollster::block_on(async {
        for max_cells in [512, 1_500] {
            case.max_cells = max_cells;
            let base_case = serde_json::to_value(&case).unwrap();
            let mut results = Vec::new();
            for scheme in [None, Some("upwind"), Some("linear"), Some("linear_upwind")] {
                let mut config = base_case.clone();
                if let Some(name) = scheme {
                    config["momentum_scheme"] = Value::from(name);
                }
                let mut solver = LocalMacPlan::prepare(&stl, &config.to_string())
                    .unwrap()
                    .start()
                    .await
                    .unwrap();
                for _ in 0..48 {
                    solver.advance().await.unwrap();
                }
                let output: Value =
                    serde_json::from_str(&solver.snapshot_json().await.unwrap()).unwrap();
                let read = |key: &str| output[key].as_f64().unwrap();
                let peak = |key: &str| output["peak"][key].as_f64().unwrap();
                assert_eq!(output["case"]["momentum_scheme"], scheme.unwrap_or("linear_upwind"));
                assert_eq!(output["step"], 48);
                assert!(peak("max_abs_divergence_s_inv") <= read("divergence_tolerance_s_inv"));
                assert!(peak("momentum_transport_number") <= 1.);
                assert!((read("inlet_flux_m3_s") - read("outlet_flux_m3_s")).abs() < 3e-3);
                results.push(output);
            }
            for output in &results[1..] {
                assert_eq!(results[0]["mesh"], output["mesh"]);
                assert_eq!(results[0]["leaves"], output["leaves"]);
            }
            assert_eq!(results[0]["case"], results[3]["case"]);
            assert_eq!(results[0]["cell_field"], results[3]["cell_field"]);
            assert_ne!(results[1]["cell_field"], results[2]["cell_field"]);
            assert_ne!(results[1]["cell_field"], results[3]["cell_field"]);
            assert_ne!(results[2]["cell_field"], results[3]["cell_field"]);
        }
    });
}

#[test]
fn json_momentum_scheme_rejects_an_inactive_or_conflicting_transport_path() {
    let (stl, case) = fixture();
    let mut config = serde_json::to_value(case).unwrap();
    config["momentum_scheme"] = Value::from("linear_upwind");
    let failure = |json: &Value| match LocalMacPlan::prepare(&stl, &json.to_string()) {
        Ok(_) => panic!("accepted invalid momentum scheme: {json}"),
        Err(message) => message,
    };
    assert!(failure(&config).contains("requires dual_momentum"));
    config["dual_momentum"] = Value::Bool(true);
    for flag in [
        "dual_reconstruction",
        "dual_centroid_reconstruction",
        "cut_transport_correction",
    ] {
        config[flag] = Value::Bool(true);
        assert!(failure(&config).contains("legacy dual transport reconstruction"));
        config.as_object_mut().unwrap().remove(flag);
    }
    config["momentum_scheme"] = Value::from("typo");
    assert!(failure(&config).contains("unknown variant"));
}

#[test]
fn volume_weighted_face_momentum_keeps_the_mesh_and_port_flow() {
    let (stl, mut case) = fixture();
    case.max_cells = 512;
    let original = serde_json::to_string(&case).unwrap();
    case.volume_weighted_face_momentum = true;
    let weighted = serde_json::to_string(&case).unwrap();
    let preview = |input| -> Value {
        serde_json::from_str(&local_grid_preview_json(&stl, input, true).unwrap()).unwrap()
    };
    let [before, after] = [&original, &weighted].map(|input| preview(input.as_str()));
    assert_eq!(before["mesh"], after["mesh"]);
    assert_eq!(before["leaves"], after["leaves"]);
    pollster::block_on(async {
        let mut solver = LocalMacPlan::prepare(&stl, &weighted)
            .unwrap()
            .start()
            .await
            .unwrap();
        for _ in 0..48 {
            solver.advance().await.unwrap();
        }
        let output: Value = serde_json::from_str(&solver.snapshot_json().await.unwrap()).unwrap();
        let read = |key: &str| output[key].as_f64().unwrap();
        assert_eq!(output["step"], 48);
        assert_eq!(output["case"]["volume_weighted_face_momentum"], true);
        assert!((read("inlet_flux_m3_s") - read("outlet_flux_m3_s")).abs() < 3e-3);
        assert!(
            output["peak"]["momentum_transport_number"]
                .as_f64()
                .unwrap()
                < 1.
        );
        assert!(
            output["peak"]["max_abs_divergence_s_inv"].as_f64().unwrap()
                <= read("divergence_tolerance_s_inv")
        );
    });
}

#[test]
fn dual_reconstruction_requires_dual_momentum() {
    let (stl, mut case) = fixture();
    case.dual_reconstruction = true;
    let error = LocalMacPlan::prepare(&stl, &serde_json::to_string(&case).unwrap())
        .err()
        .unwrap();
    assert!(
        error.contains("dual_reconstruction requires dual_momentum"),
        "{error}"
    );
}

#[test]
fn local_subgrid_models_require_cut_momentum_and_valid_coefficients() {
    let (stl, mut case) = fixture();
    for (dual_momentum, coefficient) in [(false, 0.325), (true, 0.), (true, 1.1)] {
        case.dual_momentum = dual_momentum;
        case.wale_coefficient = Some(coefficient);
        let error = LocalMacPlan::prepare(&stl, &serde_json::to_string(&case).unwrap())
            .err()
            .unwrap();
        assert!(error.contains("wale_coefficient"), "{error}");
    }
    case.wale_coefficient = None;
    for (dual_momentum, coefficient) in [(false, 0.12), (true, 0.), (true, 1.1), (true, 1e-30)] {
        case.dual_momentum = dual_momentum;
        case.smagorinsky_coefficient = Some(coefficient);
        let error = LocalMacPlan::prepare(&stl, &serde_json::to_string(&case).unwrap())
            .err()
            .unwrap();
        assert!(error.contains("smagorinsky_coefficient"), "{error}");
    }
    case.wale_coefficient = Some(0.325);
    case.smagorinsky_coefficient = Some(0.12);
    let error = LocalMacPlan::prepare(&stl, &serde_json::to_string(&case).unwrap())
        .err()
        .unwrap();
    assert!(error.contains("mutually exclusive"), "{error}");
}

#[test]
fn subgrid_models_change_momentum_with_shared_geometry_and_checks_enabled() {
    let (stl, mut case) = fixture();
    case.dual_momentum = true;
    pollster::block_on(async {
        for max_cells in [512, 1500] {
            case.max_cells = max_cells;
            let mut snapshots = Vec::new();
            for (wale, smagorinsky) in [(None, None), (Some(0.325), None), (None, Some(0.12))] {
                case.wale_coefficient = wale;
                case.smagorinsky_coefficient = smagorinsky;
                let json = serde_json::to_string(&case).unwrap();
                let mut solver = LocalMacPlan::prepare(&stl, &json)
                    .unwrap()
                    .start()
                    .await
                    .unwrap();
                for _ in 0..48 {
                    solver.advance().await.unwrap();
                }
                let field: Value =
                    serde_json::from_str(&solver.snapshot_json().await.unwrap()).unwrap();
                let read = |key: &str| field[key].as_f64().unwrap();
                assert_eq!(field["step"], 48);
                assert_eq!(
                    field["mesh"]["interface_coarse_sides"].as_u64().unwrap() > 0,
                    max_cells > 512
                );
                assert!((read("inlet_flux_m3_s") - read("outlet_flux_m3_s")).abs() < 3e-3);
                assert!(field["peak"]["momentum_transport_number"].as_f64().unwrap() < 1.);
                assert!(
                    field["peak"]["max_abs_divergence_s_inv"].as_f64().unwrap()
                        <= read("divergence_tolerance_s_inv")
                );
                snapshots.push(field);
            }
            for snapshot in &snapshots[1..] {
                assert_eq!(snapshots[0]["mesh"], snapshot["mesh"]);
                assert_eq!(snapshots[0]["leaves"], snapshot["leaves"]);
                assert_ne!(snapshots[0]["cell_field"], snapshot["cell_field"]);
            }
            assert_ne!(snapshots[1]["cell_field"], snapshots[2]["cell_field"]);
        }
    });
}

#[test]
fn dual_transport_check_includes_advective_edge_flux() {
    let (stl, mut case) = fixture();
    case.inlet_ramp_steps = 0;
    case.kinematic_viscosity_m2_s = 0.;
    let peaks = pollster::block_on(async {
        let mut peaks = Vec::new();
        for dual_momentum in [false, true] {
            case.dual_momentum = dual_momentum;
            let json = serde_json::to_string(&case).unwrap();
            let mut solver = LocalMacPlan::prepare(&stl, &json)
                .unwrap()
                .start()
                .await
                .unwrap();
            solver.advance().await.unwrap();
            let field: Value =
                serde_json::from_str(&solver.snapshot_json().await.unwrap()).unwrap();
            peaks.push(field["last"]["momentum_transport_number"].as_f64().unwrap());
        }
        peaks
    });
    assert!(
        peaks[1] > peaks[0],
        "cell and dual transport limits: {peaks:?}"
    );
}

#[test]
fn aperture_centroid_transport_retains_cells_and_projection_checks() {
    let (stl, mut case) = fixture();
    case.dual_momentum = true;
    let [base, candidate] = pollster::block_on(async {
        let mut runs = Vec::new();
        for enabled in [false, true] {
            case.dual_centroid_reconstruction = enabled;
            case.momentum_scheme = (!enabled).then_some(LocalMomentumScheme::Upwind);
            let json = serde_json::to_string(&case).unwrap();
            let mut solver = LocalMacPlan::prepare(&stl, &json)
                .unwrap()
                .start()
                .await
                .unwrap();
            for _ in 0..48 {
                solver.advance().await.unwrap();
            }
            let result: Value =
                serde_json::from_str(&solver.snapshot_json().await.unwrap()).unwrap();
            assert_eq!(result["step"], 48);
            assert!(
                result["peak"]["max_abs_divergence_s_inv"].as_f64().unwrap()
                    <= result["divergence_tolerance_s_inv"].as_f64().unwrap()
            );
            assert!(
                result["peak"]["momentum_transport_number"]
                    .as_f64()
                    .unwrap()
                    < 1.
            );
            runs.push(result);
        }
        runs.try_into().unwrap()
    });
    assert!(candidate["case"].get("momentum_scheme").is_none());
    assert_eq!(base["leaves"], candidate["leaves"]);
    assert_eq!(base["mesh"], candidate["mesh"]);
    assert_ne!(base["cell_field"], candidate["cell_field"]);
}

#[test]
fn cut_transport_corrects_transverse_flux_without_changing_the_pressure_mesh() {
    let (stl, mut case) = fixture();
    case.dual_momentum = true;
    let [baseline, corrected] = pollster::block_on(async {
        let mut fields = Vec::new();
        for enabled in [false, true] {
            case.cut_transport_correction = enabled;
            case.momentum_scheme = (!enabled).then_some(LocalMomentumScheme::Upwind);
            let json = serde_json::to_string(&case).unwrap();
            let mut solver = LocalMacPlan::prepare(&stl, &json).unwrap().start().await.unwrap();
            for _ in 0..48 {
                solver.advance().await.unwrap();
            }
            let result: Value = serde_json::from_str(&solver.snapshot_json().await.unwrap()).unwrap();
            assert_eq!(result["step"], 48);
            let divergence = result["peak"]["max_abs_divergence_s_inv"].as_f64().unwrap();
            let tolerance = result["divergence_tolerance_s_inv"].as_f64().unwrap();
            assert!(divergence <= tolerance);
            assert!(result["peak"]["momentum_transport_number"].as_f64().unwrap() < 1.);
            fields.push(result);
        }
        fields.try_into().unwrap()
    });
    assert!(corrected["case"].get("momentum_scheme").is_none());
    assert!(baseline.get("cut_transport_edges").is_none());
    assert!(corrected["cut_transport_edges"].as_u64().unwrap() > 0);
    assert_eq!(baseline["leaves"], corrected["leaves"]);
    assert_eq!(baseline["mesh"], corrected["mesh"]);
    assert_ne!(baseline["cell_field"], corrected["cell_field"]);
}
