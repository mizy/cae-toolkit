#![cfg(all(feature = "wide-span", not(target_arch = "wasm32")))]
use lightweight_cfd::{
    FlowCase, Geometry, ReplayCursor, ReplayPlan, Span, TunnelWall, Turbulence, Wall, WindTunnel,
    NX, NY, NZ,
};
use serde_json::Value;
use std::process::Command;

#[test]
fn graded_projection_uses_physical_area_and_exports_replayable_coordinates() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/web/samples/ahmed-25.json");
    let case = FlowCase::parse(include_str!("../web/samples/ahmed-25.json")).unwrap();
    let stl = include_bytes!("../web/samples/ahmed-standard-25.stl");
    let hash = stl.iter().fold(0xcbf29ce484222325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    });
    assert_eq!(
        case.source_mesh.as_ref().unwrap().source_fnv1a64,
        format!("fnv1a64-{hash:016x}")
    );
    let wall = case
        .immersed_wall
        .as_ref()
        .expect("Ahmed uses the STL wall");
    assert_eq!(wall.source_fnv1a64, format!("fnv1a64-{hash:016x}"));
    let wetted_area: f64 = wall.markers.iter().map(|m| f64::from(m[3])).sum();
    assert!((wetted_area - 1.542497822).abs() < 1e-6);
    let mut invalid = case.clone();
    invalid.cell_edges_m.as_mut().unwrap()[0][2] = 0.;
    assert!(invalid.validate().is_err());
    let mut mismatched = case.clone();
    mismatched.immersed_wall.as_mut().unwrap().source_fnv1a64 = "fnv1a64-0000000000000000".into();
    assert!(mismatched.validate().is_err());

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
    assert_eq!(plan.case().source_mesh, case.source_mesh);
    assert_eq!(plan.case().immersed_wall, case.immersed_wall);
}

#[test]
fn axial_profile_respects_open_area_and_conserves_flow() {
    let (nx, ny, nz) = (NX as usize, NY as usize, NZ as usize);
    let mut profile = vec![0.; ny * nz];
    let mut solid_runs = Vec::new();
    for z in 0..nz {
        for y in 0..ny {
            let row = z * ny + y;
            if (ny / 2 - 4..ny / 2 + 4).contains(&y) && (nz / 2 - 5..nz / 2 + 5).contains(&z) {
                profile[row] = if y < ny / 2 { 0.75 } else { 1.25 };
            } else {
                solid_runs.push([(row * nx) as u32, NX]);
            }
        }
    }
    let width = 0.005;
    let case = FlowCase {
        cell_size_m: width * 0.9999,
        cell_edges_m: Some(std::array::from_fn(|a| {
            (0..=[nx, ny, nz][a])
                .map(|i| i as f32 * width * if a == 0 { 2. } else { 1. })
                .collect()
        })),
        geometry: Geometry::VoxelBody { solid_runs },
        span: Span::Full,
        wall: Wall::NoSlip,
        inlet_speed_m_s: 0.27,
        axial_inlet_profile: Some(profile),
        ..FlowCase::default()
    };
    case.validate().unwrap();
    let mut invalid = case.clone();
    invalid.axial_inlet_profile.as_mut().unwrap()[0] = 1.;
    assert!(invalid.validate().unwrap_err().contains("solid faces"));
    let mut invalid = case.clone();
    for value in invalid.axial_inlet_profile.as_mut().unwrap() {
        *value *= 2.;
    }
    assert!(invalid
        .validate()
        .unwrap_err()
        .contains("area-weighted mean"));

    let mut cursor = ReplayCursor::new(ReplayPlan::from_case(case.clone(), 64).unwrap());
    let mut solver = pollster::block_on(lightweight_cfd::Solver::from_case(&case)).unwrap();
    assert_eq!(
        solver.pressure_path(true),
        "axial-section-flux-with-pcg-fallback"
    );
    loop {
        let steps = cursor.next_count();
        if steps == 0 {
            break;
        }
        pollster::block_on(solver.advance_batch(case.inlet_speed_m_s, 4, true, steps)).unwrap();
    }
    let flux_per_span = f64::from(case.inlet_speed_m_s) * 80. * f64::from(width).powi(2)
        / f64::from(case.domain_size_m()[2]);
    let metrics = solver.flow_metrics();
    assert!((f64::from(metrics[1]) / flux_per_span - 1.).abs() < 1e-5);
    assert!((f64::from(metrics[2]) / flux_per_span - 1.).abs() < 1e-3);
    let field = pollster::block_on(solver.field_vti(cursor.into_plan())).unwrap();
    let replay = ReplayPlan::parse(&field).unwrap();
    assert_eq!(replay.case().axial_inlet_profile, case.axial_inlet_profile);
}

#[test]
fn wind_tunnel_persists_independent_boundaries_in_accepted_field() {
    let mut case = FlowCase::parse(include_str!("../web/samples/ahmed-25.json")).unwrap();
    let tunnel = WindTunnel {
        floor: TunnelWall::NoSlip,
        ceiling: TunnelWall::Slip,
        sides: TunnelWall::NoSlip,
    };
    case.wind_tunnel = Some(tunnel);
    let profile: Vec<f32> = (0..NY as usize * NZ as usize)
        .map(|row| {
            let normalized_height = (case.cell_edges_m.as_ref().unwrap()[1][row % NY as usize]
                + 0.5 * case.width(1, row % NY as usize))
                / case.domain_size_m()[1];
            0.75 + 0.5 * normalized_height
        })
        .collect();
    case.axial_inlet_profile = Some(profile.clone());
    let mut invalid = case.clone();
    invalid.axial_inlet_profile.as_mut().unwrap()[0] = 0.;
    assert!(invalid
        .validate()
        .unwrap_err()
        .contains("positive on open faces"));
    let mut solver = pollster::block_on(lightweight_cfd::Solver::from_case(&case)).unwrap();
    assert_eq!(
        solver.pressure_path(true),
        "volume-coarse-inverse-with-pcg-fallback"
    );
    let mut cursor = ReplayCursor::new(ReplayPlan::from_case(case.clone(), 64).unwrap());
    loop {
        let steps = cursor.next_count();
        if steps == 0 {
            break;
        }
        let frames =
            pollster::block_on(solver.advance_batch(cursor.speed(), 4, true, steps)).unwrap();
        assert!(frames
            .chunks_exact(lightweight_cfd::FRAME_FLOATS)
            .all(|frame| frame[4] <= case.divergence_tolerance_per_s()));
    }
    let field = pollster::block_on(solver.field_vti(cursor.into_plan())).unwrap();
    let replay = ReplayPlan::parse(&field).unwrap();
    assert_eq!(replay.case().wind_tunnel, Some(tunnel));
    assert_eq!(replay.case().axial_inlet_profile.as_ref(), Some(&profile));
    assert!(field.contains("Name=\"w_zface_m_s\""));
}

#[test]
fn equilibrium_floor_matches_the_wall_law_on_an_empty_slip_sided_tunnel() {
    let mut case = FlowCase::parse(include_str!("../web/samples/ahmed-25.json")).unwrap();
    case.geometry = Geometry::Empty;
    case.source_mesh = None;
    case.immersed_wall = None;
    case.wind_tunnel = Some(WindTunnel {
        floor: TunnelWall::NoSlip,
        ceiling: TunnelWall::Slip,
        sides: TunnelWall::Slip,
    });
    let mut input = serde_json::to_value(&case).unwrap();
    input["turbulent_wall"] = serde_json::json!({"floor_only": true});
    let floor_case = FlowCase::parse(&input.to_string()).unwrap();

    input["wind_tunnel"]["floor"] = serde_json::json!("slip");
    let invalid_scope = FlowCase::parse(&input.to_string()).unwrap_err();
    assert!(invalid_scope.contains("no-slip wind-tunnel floor"));
    input["wind_tunnel"]["floor"] = serde_json::json!("no_slip");
    input["turbulent_wall"] = serde_json::json!({});
    let legacy_case = FlowCase::parse(&input.to_string()).unwrap();
    let run = |case: &FlowCase| {
        pollster::block_on(async {
            let mut solver = lightweight_cfd::Solver::from_case(case).await.unwrap();
            for _ in 0..3 {
                solver
                    .advance_batch(case.inlet_speed_m_s, NZ / 2, true, 32)
                    .await
                    .unwrap();
            }
            solver.volume_frame().await.unwrap()
        })
    };
    let floor = run(&floor_case);
    let legacy = run(&legacy_case);
    let max_velocity_error = floor
        .chunks_exact(4)
        .zip(legacy.chunks_exact(4))
        .flat_map(|(a, b)| (0..3).map(|axis| (a[axis] - b[axis]).abs()))
        .fold(0.0_f32, f32::max);
    assert!(
        max_velocity_error < 0.01,
        "Changing scope in an empty tunnel changed velocity by {max_velocity_error} m/s"
    );
}

#[test]
fn k_omega_sst_case_roundtrips_and_rejects_unsupported_surfaces() {
    let mut case = FlowCase::parse(include_str!("../web/samples/ahmed-25.json")).unwrap();
    case.immersed_wall = None;
    case.turbulence = Some(Turbulence::KOmegaSst {
        intensity: 0.01,
        length_m: 0.1,
    });
    case.validate().unwrap();
    let encoded = serde_json::to_string(&case).unwrap();
    assert_eq!(FlowCase::parse(&encoded).unwrap(), case);

    let ahmed = FlowCase::parse(include_str!("../web/samples/ahmed-25.json")).unwrap();
    case.immersed_wall = ahmed.immersed_wall.clone();
    assert!(case
        .validate()
        .unwrap_err()
        .contains("without immersed or cut geometry"));
}
