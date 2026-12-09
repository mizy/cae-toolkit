#![cfg(not(feature = "wide-span"))]
use lightweight_cfd::{compare_rasters_json, FlowCase, ReplayPlan, Solver};
use serde_json::Value;

#[test]
fn same_physical_lattice_detects_subcell_edits() {
    let a: Value =
        serde_json::from_str(include_str!("../web/samples/splitter-channel.json")).unwrap();
    let change = |dy: f64, h: f64| {
        let mut b = a.clone();
        for key in ["y_min_m", "y_max_m"] {
            b["geometry"][key] = (a["geometry"][key].as_f64().unwrap() + dy).into();
        }
        b["cell_size_m"] = h.into();
        serde_json::from_str::<Value>(
            &compare_rasters_json(&a.to_string(), &b.to_string()).unwrap(),
        )
        .unwrap()
    };
    let same = change(0.002, 0.01);
    assert_eq!(same["input_geometry_differs"], true);
    assert_eq!(same["changed_solid_cells"], 0);
    assert_eq!(change(0.01, 0.01)["changed_solid_cells"], 2 * 68 * 8);
    assert!(change(0., 0.011)["changed_solid_cells"].is_null());
}

#[test]
fn section_snapshot_matches_symmetric_and_offset_split_and_replays() {
    let text = include_str!("../web/samples/splitter-channel.json");
    pollster::block_on(async {
        for (lo, hi, expected) in [(0.05, 0.35, 0.5), (0.06, 0.36, 0.75149936)] {
            let mut case: Value = serde_json::from_str(text).unwrap();
            case["geometry"]["y_min_m"] = lo.into();
            case["geometry"]["y_max_m"] = hi.into();
            let config = FlowCase::parse(&case.to_string()).unwrap();
            let mut solver = Solver::from_case(&config).await.unwrap();
            let plan = |n| ReplayPlan::from_case(config.clone(), n).unwrap();
            let at_zero: Value =
                serde_json::from_str(&solver.flow_sections_json(plan(0)).await.unwrap()).unwrap();
            assert!(
                at_zero["streamwise_sections"]["stations"][48]["openings"][0]["forward_fraction"]
                    .is_null()
            );
            for _ in 0..100 {
                solver
                    .advance_batch(config.inlet_speed_m_s, 4, true, 8)
                    .await
                    .unwrap();
            }
            let raw = solver.flow_sections_json(plan(800)).await.unwrap();
            let replay = ReplayPlan::parse(&raw).unwrap();
            assert_eq!(replay.case(), &config);
            assert_eq!(replay.steps(), 800);
            assert_eq!(solver.flow_sections_json(replay).await.unwrap(), raw);
            let p: Value = serde_json::from_str(&raw).unwrap();
            let profile = &p["streamwise_sections"];
            assert_eq!(profile["suggested_face_x"], 48);
            let openings = profile["stations"][48]["openings"].as_array().unwrap();
            assert_eq!(openings.len(), 2);
            assert!((openings[0]["forward_fraction"].as_f64().unwrap() - expected).abs() < 0.00002);
            assert!(profile["max_abs_net_minus_inlet_m3_s"].as_f64().unwrap() < 1e-7);
        }
    });
}
