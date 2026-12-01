use structural_core::{solve, LinearSystem};
fn system() -> LinearSystem {
    LinearSystem {
        row_ptr: vec![0, 2, 5, 7],
        col_idx: vec![0, 1, 0, 1, 2, 1, 2],
        values: vec![4., 1., 1., 3., 1., 1., 2.],
        rhs: vec![6., 10., 8.],
        reuse_reference: false,
        reference: None,
    }
}
#[test]
fn cpu_known_solution_and_iteration_limit() {
    let a = system();
    let r = pollster::block_on(solve(&a, "cpu", 1e-8, 100)).unwrap();
    assert!(r.converged);
    for (u, want) in r.solution.iter().zip([1., 2., 3.]) {
        assert!((u - want).abs() < 1e-7);
    }
    assert!(
        !pollster::block_on(solve(&a, "cpu", 1e-8, 1))
            .unwrap()
            .converged
    );
}
#[test]
fn reject_invalid_and_nonsymmetric_matrix() {
    let mut a = system();
    a.col_idx[0] = 99;
    assert!(a.validate().is_err());
    let mut a = system();
    a.values[1] = 2.;
    assert!(a.validate().is_err());
}

#[test]
fn cpu_reuses_only_a_reference_meeting_its_true_residual_gate() {
    let mut a = system();
    a.reference = Some(vec![1., 2., 3.]);
    let pcg = pollster::block_on(solve(&a, "cpu", 1e-5, 100)).unwrap();
    assert_eq!(pcg.backend, "rust-cpu-f64");
    assert!(pcg.iterations > 0);
    a.reuse_reference = true;
    let checked = pollster::block_on(solve(&a, "cpu", 1e-5, 100)).unwrap();
    assert!(checked.converged);
    assert_eq!(checked.backend, "rust-cpu-reference-f64");
    assert_eq!(checked.iterations, 0);
    assert_eq!(checked.relative_residual, 0.0);

    for invalid in [vec![1., 2.], vec![1., 2., f64::NAN], vec![1.000001, 2., 3.]] {
        a.reference = Some(invalid);
        let result = pollster::block_on(solve(&a, "cpu", 1e-5, 100)).unwrap();
        assert!(result.converged);
        assert_eq!(result.backend, "rust-cpu-f64");
        assert!(result.iterations > 0);
        assert!(result.relative_residual <= 1e-8);
    }
}

#[test]
fn malformed_optional_reference_leaves_the_csr_solvable() {
    let mut payload = serde_json::to_value(system()).unwrap();
    payload["reuseReference"] = serde_json::json!(true);
    payload["reference"] = serde_json::json!({"label": "legacy"});
    let a: LinearSystem = serde_json::from_value(payload).unwrap();
    assert!(a.reference.is_none());
    assert!(
        pollster::block_on(solve(&a, "cpu", 1e-5, 100))
            .unwrap()
            .converged
    );
}
#[test]
#[ignore = "requires a real GPU adapter"]
fn gpu_known_solution_and_true_residual() {
    let a = system();
    let r = pollster::block_on(solve(&a, "gpu", 1e-5, 2000)).unwrap();
    assert!(r.converged);
    assert!(r.relative_residual < 1e-5);
    for (u, want) in r.solution.iter().zip([1., 2., 3.]) {
        assert!((u - want).abs() < 1e-4);
    }
}

#[test]
#[ignore = "requires a real GPU adapter"]
fn automatic_gpu_iteration_limit_can_use_checked_cpu_reference() {
    let mut a = system();
    a.reuse_reference = true;
    a.reference = Some(vec![1., 2., 3.]);
    let gpu = pollster::block_on(solve(&a, "gpu", 1e-5, 1)).unwrap();
    assert!(!gpu.converged);
    let result = pollster::block_on(solve(&a, "auto", 1e-5, 1)).unwrap();
    assert!(result.converged);
    assert_eq!(result.backend, "rust-cpu-reference-f64");
    assert!(result.fallback_reason.is_some());
}

#[test]
#[ignore = "requires a real GPU adapter"]
fn gpu_retains_search_directions_across_batches() {
    // Unit springs in series with the first end fixed and the last end loaded.
    // The known solution requires a Krylov space longer than a dispatch batch.
    let n = 700;
    let mut a = LinearSystem {
        row_ptr: vec![0],
        col_idx: Vec::new(),
        values: Vec::new(),
        rhs: vec![0.0; n],
        reuse_reference: false,
        reference: None,
    };
    for i in 0..n {
        let first = i.saturating_sub(1);
        let last = (i + 1).min(n - 1);
        for col in first..=last {
            a.col_idx.push(col as u32);
            a.values.push(if col != i {
                -1.0
            } else if i == n - 1 {
                1.0
            } else {
                2.0
            });
        }
        a.row_ptr.push(a.values.len() as u32);
    }
    a.rhs[n - 1] = 1.0;
    let limited = pollster::block_on(solve(&a, "gpu", 1e-5, 513)).unwrap();
    assert!(!limited.converged);
    assert_eq!(limited.iterations, 513);
    let result = pollster::block_on(solve(&a, "gpu", 1e-5, 2000)).unwrap();
    assert!(result.converged, "residual={}", result.relative_residual);
    assert!(result.iterations > 512);
    for (i, &value) in result.solution.iter().enumerate() {
        assert!((value / (i + 1) as f64 - 1.0).abs() < 2e-4);
    }
}
