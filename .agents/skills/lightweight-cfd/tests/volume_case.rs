#![cfg(not(target_arch = "wasm32"))]
use lightweight_cfd::{FlowCase, Geometry, Span, NX, NY, NZ};
use serde_json::Value;
use std::path::Path;
use std::process::{Command, Output};

fn imported(args: &[&str]) -> Output {
    let stl = Path::new(env!("CARGO_MANIFEST_DIR")).join("web/samples/tapered-block-mm.stl");
    Command::new(env!("CARGO_BIN_EXE_lightweight-cfd"))
        .arg("--stl")
        .arg(stl)
        .args(["--scale-to-m", "0.001"])
        .args(args)
        .output()
        .unwrap()
}
#[test]
fn import_and_replay_preserve_geometry_identity() {
    let output = imported(&["--case-only"]);
    assert!(output.status.success());
    let case = FlowCase::parse(std::str::from_utf8(&output.stdout).unwrap()).unwrap();
    assert!(case.is_volumetric());
    assert_eq!(case.span, Span::Full);
    let mask = case.volume_mask();
    assert_eq!(mask.len(), (NX * NY * NZ) as usize);
    let refined = cfg!(feature = "refined-volume");
    assert_eq!(
        case.raster_info().solid_cells,
        if refined { 3600 } else { 544 }
    );
    for (count, meters) in [(NX, 0.96), (NY, 0.4), (NZ, 0.08)] {
        assert!((count as f32 * case.cell_size_m - meters).abs() < 1e-6);
    }
    let mut other_grid = case.clone();
    other_grid.grid_cells = if refined { None } else { Some([192, 80, 16]) };
    assert!(other_grid.validate().unwrap_err().contains("lattice"));
    let source = case.source_mesh.as_ref().unwrap();
    assert_eq!(source.triangle_count, 12);
    assert_eq!(source.translation_m, [0.; 3]);
    assert!((source.mesh_volume_m3 - 0.000468).abs() < 1e-9);
    let mut stale = case.clone();
    stale.cell_size_m *= 1.1;
    assert!(stale.validate().is_err());
    if let Geometry::VoxelBody { solid_runs } = &mut stale.geometry {
        solid_runs[0][1] -= 1;
    }
    stale.cell_size_m = case.cell_size_m;
    assert!(stale.validate().unwrap_err().contains("occupancy"));
    let centered = imported(&["--center", "--case-only"]);
    assert!(
        centered.status.success(),
        "{}",
        String::from_utf8_lossy(&centered.stderr)
    );
    let centered = FlowCase::parse(std::str::from_utf8(&centered.stdout).unwrap()).unwrap();
    let placed = centered.source_mesh.unwrap();
    assert_eq!(source.source_fnv1a64, placed.source_fnv1a64);
    assert_ne!(source.translation_m, placed.translation_m);
}

#[test]
fn finite_span_reference_force_and_flow() {
    // Independent 3D sparse-direct MAC reference in scripts/check_volume_reference.py.
    let refined = cfg!(feature = "refined-volume");
    let step = if refined { "192" } else { "96" };
    let fixture: Value =
        serde_json::from_str(include_str!("../benchmarks/finite-span-stl.json")).unwrap();
    let reference = &fixture[if refined {
        "refined_taper"
    } else {
        "coarse_taper"
    }][1];
    let output = imported(&["--steps", step, "--json"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    let values = &report["final"];
    let flow = &report["final_flow"];
    let expected = |name: &str| reference[name].as_f64().unwrap();
    for (value, reference, tolerance) in [
        (&values["drag_n_per_m"], expected("drag_n_per_m"), 0.0002),
        (&values["drag_n"], expected("drag_n_per_m") * 0.08, 0.00002),
        (
            &values["velocity_max_m_s"],
            expected("velocity_max_m_s"),
            0.002,
        ),
        (
            &values["pressure_min_pa"],
            expected("pressure_min_pa"),
            0.01,
        ),
        (
            &values["pressure_max_pa"],
            expected("pressure_max_pa"),
            0.01,
        ),
        (
            &flow["pressure_drop_pa"],
            expected("pressure_drop_pa"),
            0.005,
        ),
        (&flow["outlet_flow_m3_s"], 0.032, 0.0001),
    ] {
        assert!(
            (value.as_f64().unwrap() - reference).abs() < tolerance,
            "{value} vs {reference}"
        );
    }
    assert_eq!(report["pressure_paths"][0]["path"], "volume-coarse-inverse");
}
#[test]
fn invalid_voxel_topology_is_rejected() {
    let mut case = FlowCase {
        span: Span::Full,
        ..Default::default()
    };
    for runs in [
        vec![],
        vec![[NX * NY * NZ - 1, 5]],
        vec![[1234, 0]],
        vec![[1234, 3], [1235, 1]],
        vec![[0, 1]],
    ] {
        case.geometry = Geometry::VoxelBody { solid_runs: runs };
        assert!(case.validate().is_err());
    }
    let centre = NX * NY * 3 + NX * 12 + 20;
    let mut shell = vec![
        centre - 1,
        centre + 1,
        centre - NX,
        centre + NX,
        centre - NX * NY,
        centre + NX * NY,
    ];
    shell.sort_unstable();
    case.geometry = Geometry::VoxelBody {
        solid_runs: shell.into_iter().map(|i| [i, 1]).collect(),
    };
    assert!(case.validate().unwrap_err().contains("isolated fluid"));
}

// The stored reference and the parabolic-inlet fixture use the 10 mm lattice.
#[cfg(not(feature = "refined-volume"))]
#[test]
fn oblique_and_tandem_bodies_match_same_grid_fp64_drag_and_pressure_loss() {
    use lightweight_cfd::{voxelize_stl, Inlet, Solver, Wall};
    let fixtures = [
        (
            include_bytes!("../examples/volume-operator/oblique-tetra-mm.stl").as_slice(),
            0.85,
            Inlet::Parabolic,
            Wall::NoSlip,
            0.00523408,
            0.19503203,
        ),
        (
            include_bytes!("../examples/volume-operator/tandem-wedges-mm.stl").as_slice(),
            1.1,
            Inlet::Uniform,
            Wall::Slip,
            0.00776704,
            0.281_872_2,
        ),
    ];
    pollster::block_on(async {
        for (bytes, speed, inlet, wall, reference_force, reference_drop) in fixtures {
            let raster = voxelize_stl(bytes, 0.01, 0.001).unwrap();
            let case = FlowCase {
                geometry: Geometry::VoxelBody {
                    solid_runs: raster.solid_runs,
                },
                span: Span::Full,
                inlet_speed_m_s: speed,
                inlet,
                wall,
                ..Default::default()
            };
            let mut solver = Solver::from_case(&case).await.unwrap();
            let mut force = 0.;
            for _ in 0..30 {
                let frames = solver.advance_batch(speed, 4, true, 8).await.unwrap();
                let last = &frames[frames.len() - 7..];
                force = last[0] * NZ as f32 * case.cell_size_m;
                assert!(frames
                    .chunks_exact(7)
                    .all(|f| f[4] <= solver.divergence_tolerance_per_s()));
            }
            assert!((force - reference_force).abs() < 0.00001);
            assert!((solver.flow_metrics()[0] - reference_drop).abs() < 0.002);
        }
    });
}

/// Both viewer modes must extract the same accepted field at the same physical step.
#[test]
fn volume_frame_matches_fixed_run_and_passes_cell_divergence_gate() {
    let imported = imported(&["--case-only"]);
    assert!(imported.status.success());
    let input = std::str::from_utf8(&imported.stdout).unwrap();
    let case = FlowCase::parse(input).unwrap();
    pollster::block_on(async {
        let mut solver = lightweight_cfd::Solver::from_case(&case).await.unwrap();
        let mut steady = lightweight_cfd::SteadyRun::from_json(input, r#"{"max_steps":8}"#)
            .await
            .unwrap();
        solver
            .advance_batch(case.inlet_speed_m_s, NZ / 2, true, 8)
            .await
            .unwrap();
        steady.advance().await.unwrap();
        assert_eq!(steady.status(), "budget_exhausted");
        let frame = solver.volume_frame().await.unwrap();
        assert_eq!(frame.len(), (4 * NX * NY * NZ + 1) as usize);
        assert!(frame.last().unwrap() <= &case.divergence_tolerance_per_s());
        let fixed = steady.volume_frame().await.unwrap();
        assert!(fixed
            .iter()
            .zip(&frame)
            .all(|(&a, &b)| (a - b).abs() < 1e-5));
    });
}
