//! Apple Silicon implementation of the direct CSR Cholesky path.

unsafe extern "C" {
    fn structural_accelerate_cholesky(
        n: usize,
        rhs_count: usize,
        row_ptr: *const usize,
        column_indices: *const usize,
        values: *const f64,
        solution: *mut f64,
    ) -> bool;
}

pub(crate) fn solve(
    row_ptr: &[usize],
    column_indices: &[usize],
    values: &[f64],
    rhs: &[f64],
) -> Option<Vec<f64>> {
    let n = row_ptr.len() - 1;
    let mut solution = rhs.to_vec();
    // The shared direct solver validates the CSR before calling Accelerate.
    // The C routine reads the CSR and writes only to the RHS copy.
    let success = unsafe {
        structural_accelerate_cholesky(
            n,
            rhs.len() / n,
            row_ptr.as_ptr(),
            column_indices.as_ptr(),
            values.as_ptr(),
            solution.as_mut_ptr(),
        )
    };
    if !success {
        return None;
    }
    for (u, f) in solution.chunks_exact(n).zip(rhs.chunks_exact(n)) {
        let mut error_norm = 0.0;
        let mut rhs_norm = 0.0;
        for (row, bounds) in row_ptr.windows(2).enumerate() {
            let mut applied = 0.0;
            for entry in bounds[0]..bounds[1] {
                applied += values[entry] * u[column_indices[entry]];
            }
            error_norm = f64::hypot(error_norm, applied - f[row]);
            rhs_norm = f64::hypot(rhs_norm, f[row]);
        }
        // Check the whole matrix: Accelerate consumes only the stored lower
        // triangle and the caller may have a non-symmetric system.
        if !error_norm.is_finite() || !rhs_norm.is_finite() || error_norm > 1e-8 * rhs_norm {
            return None;
        }
    }
    Some(solution)
}

#[cfg(test)]
mod tests {
    use super::solve;

    #[test]
    fn checks_all_right_hand_sides_against_the_original_matrix() {
        let row_ptr = [0, 2, 4];
        let columns = [0, 1, 0, 1];
        let symmetric = [4.0, 1.0, 1.0, 3.0];
        let rhs = [6.0, 7.0, -3.0, 2.0];
        let solution = solve(&row_ptr, &columns, &symmetric, &rhs).unwrap();
        for (got, expected) in solution.iter().zip([1.0, 2.0, -1.0, 1.0]) {
            assert!((got - expected).abs() < 1e-12);
        }
        let asymmetric = [4.0, 0.0, 1.0, 3.0];
        assert!(solve(&row_ptr, &columns, &asymmetric, &rhs).is_none());
        let indefinite = [4.0, 1.0, 1.0, -3.0];
        assert!(solve(&row_ptr, &columns, &indefinite, &rhs).is_none());
    }
}
