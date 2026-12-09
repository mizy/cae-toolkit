// Independent FP64 finite-volume rollout with a sparse-direct pressure solve.
// Same geometry, span-uniform boundary conditions, dx and dt as the prototype.
// Columns: step, force per unit span, minimum/maximum pressure, maximum speed.
const REFERENCE: [(usize, [f32; 4]); 6] = [
    (60, [0.1592868, 0.055323, 5.734685, 1.260882]),
    (96, [0.0631207, -0.770163, 0.527775, 1.266569]),
    (120, [0.1373874, 0.029995, 3.262264, 1.520951]),
    (144, [0.1685632, 0.029991, 3.54578, 1.81027]),
    (180, [0.1276574, -1.493207, 1.089735, 1.818716]),
    (240, [0.1295606, -1.396993, 1.093884, 1.833473]),
];

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn changing_inlet_matches_direct_pressure_reference() {
    pollster::block_on(async {
        let mut solver = lightweight_cfd::Solver::new().await.unwrap();
        let mut last_step = 0;
        for (step, expected) in REFERENCE {
            let mut frame = Vec::new();
            for i in last_step + 1..=step {
                let speed = 0.83 + 0.36 * ((i as f32 - 96.) / 48.).clamp(0., 1.);
                frame = solver.advance(speed, 4, true).await.unwrap();
            }
            // Resolution and wall location fixed; discrepancies bound algebraic error only.
            let tolerances = [0.001, 0.02, 0.02, 0.002];
            for (field, (&target, tolerance)) in expected.iter().zip(tolerances).enumerate() {
                assert!(
                    (frame[field] - target).abs() < tolerance,
                    "step {step}, field {field}: got {}, expected {target} ± {tolerance}",
                    frame[field]
                );
            }
            last_step = step;
        }
    });
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn batched_neural_steps_agree_with_individual_steps_after_an_inlet_jump() {
    pollster::block_on(async {
        let mut batched = lightweight_cfd::Solver::new().await.unwrap();
        let mut single = lightweight_cfd::Solver::new().await.unwrap();
        batched.select_rbf(true).unwrap();
        single.select_rbf(true).unwrap();
        let mut used_repair = false;
        for speed in [0.1, 0.1, 1.5, 0.1, 1.25] {
            let out = batched.advance_batch(speed, 4, true, 32).await.unwrap();
            assert_eq!(out.len(), 32 * lightweight_cfd::FRAME_FLOATS);
            for row in out.chunks_exact(lightweight_cfd::FRAME_FLOATS) {
                let reference = single.advance(speed, 4, true).await.unwrap();
                assert!(row[4] <= 0.08 && row.iter().all(|v| v.is_finite()));
                assert!((row[0] - reference[0]).abs() < 2e-4);
                assert_eq!(row[6], reference[6]);
                used_repair |= row[5] > 0.;
            }
        }
        assert!(
            used_repair,
            "jump should exercise residual correction and batch recovery"
        );
    });
}

/// The floating-point raster of the skew prism and its pressure stencil are
/// independently reconstructed by scripts/check_refinement.py --case ...
#[cfg(not(feature = "wide-span"))]
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn imported_skew_prism_agrees_with_independent_reference() {
    let case =
        lightweight_cfd::FlowCase::parse(include_str!("../examples/skew-prism.json")).unwrap();
    pollster::block_on(async {
        let mut solver = lightweight_cfd::Solver::from_case(&case).await.unwrap();
        let mut last = Vec::new();
        for _ in 0..30 {
            last = solver
                .advance_batch(case.inlet_speed_m_s, 4, true, 8)
                .await
                .unwrap();
        }
        let m = &last[last.len() - lightweight_cfd::FRAME_FLOATS..];
        let (reference, tol) = (
            [0.04690934, 6.3881555, 7.413882, 1.1011416],
            [0.0001, 0.01, 0.01, 0.001],
        );
        for ((&value, expected), tolerance) in m[..4].iter().zip(reference).zip(tol) {
            assert!(
                (value - expected).abs() < tolerance,
                "{value} vs {expected}"
            );
        }
        let section = solver.flow_metrics();
        assert!((section[0] - 0.129426).abs() < 0.01);
        assert!((section[1] - 0.28).abs() < 1e-5);
        assert!((section[1] - section[2]).abs() < 0.002);
    });
}
