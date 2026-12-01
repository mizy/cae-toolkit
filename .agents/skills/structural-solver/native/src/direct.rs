//! Double-precision direct solver shared by FEM and the prepared CSR workflow.
use faer::Side;
use faer::prelude::*;
use faer::sparse::{SparseRowMat, SymbolicSparseRowMat};
use std::path::Path;

pub fn solve_csr(
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    values: Vec<f64>,
    rhs: &[f64],
) -> Result<(Vec<f64>, &'static str), String> {
    solve_csr_with_refinement(row_ptr, col_idx, values, rhs, |_, _| {})
}

pub(crate) fn solve_csr_with_refinement<F>(
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    values: Vec<f64>,
    rhs: &[f64],
    refine: F,
) -> Result<(Vec<f64>, &'static str), String>
where
    F: FnOnce(&mut [f64], &dyn Fn(&[f64]) -> Vec<f64>),
{
    let n = row_ptr.len().saturating_sub(1);
    if n == 0 || rhs.is_empty() || rhs.len() % n != 0 {
        return Err("right-hand sides do not match the CSR dimensions".into());
    }
    let symbolic = SymbolicSparseRowMat::new_checked(n, n, row_ptr, None, col_idx);
    let matrix = SparseRowMat::new(symbolic, values);
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if matrix.val().len() >= 5_000_000 {
        let pattern = matrix.symbolic();
        if let Some(solution) =
            crate::accelerate::solve(pattern.row_ptr(), pattern.col_idx(), matrix.val(), rhs)
        {
            return Ok((solution, "Accelerate sparse Cholesky"));
        }
    }
    if let Ok(factor) = matrix.sp_cholesky(Side::Lower) {
        let solution = solve_factored(&factor, n, rhs, refine);
        Ok((solution, "faer sparse Cholesky"))
    } else {
        let factor = matrix
            .sp_lu()
            .map_err(|e| format!("sparse LU failed: {e:?}"))?;
        let solution = solve_factored(&factor, n, rhs, refine);
        Ok((solution, "faer sparse LU"))
    }
}

fn solve_factored(
    factor: &impl Solve<f64>,
    n: usize,
    rhs: &[f64],
    refine: impl FnOnce(&mut [f64], &dyn Fn(&[f64]) -> Vec<f64>),
) -> Vec<f64> {
    let solve = |values: &[f64]| {
        let count = values.len() / n;
        let mut solution = Mat::from_fn(n, count, |i, j| values[j * n + i]);
        factor.solve_in_place(&mut solution);
        (0..count)
            .flat_map(|j| (0..n).map(move |i| (i, j)))
            .map(|index| solution[index])
            .collect::<Vec<_>>()
    };
    let mut solution = solve(rhs);
    refine(&mut solution, &solve);
    solution
}

/// Internal file contract: n, nnz, row pointers, column indices, values and
/// one or more consecutive RHS vectors of length n.
/// All words are little-endian u64 indices or IEEE f64 values.
pub fn solve_csr_file(input: &Path) -> Result<(Vec<f64>, &'static str), String> {
    let bytes = std::fs::read(input).map_err(|e| e.to_string())?;
    if bytes.len() < 16 || bytes.len() % 8 != 0 {
        return Err("invalid CSR file length".into());
    }
    let mut words = bytes
        .chunks_exact(8)
        .map(|word| u64::from_le_bytes(word.try_into().unwrap()));
    let index = |word| usize::try_from(word).map_err(|_| "CSR index exceeds usize".to_string());
    let n = index(words.next().unwrap())?;
    let nnz = index(words.next().unwrap())?;
    let csr_words = nnz
        .checked_mul(2)
        .and_then(|k| k.checked_add(n))
        .and_then(|k| k.checked_add(1));
    let rhs_words = csr_words.and_then(|k| words.len().checked_sub(k));
    if n == 0 || !rhs_words.is_some_and(|k| k > 0 && k % n == 0) {
        return Err("CSR data does not match its dimensions".into());
    }
    let row_ptr = words
        .by_ref()
        .take(n + 1)
        .map(index)
        .collect::<Result<Vec<_>, _>>()?;
    let col_idx = words
        .by_ref()
        .take(nnz)
        .map(index)
        .collect::<Result<Vec<_>, _>>()?;
    let values: Vec<f64> = words.by_ref().take(nnz).map(f64::from_bits).collect();
    let rhs: Vec<f64> = words.map(f64::from_bits).collect();
    if row_ptr[0] != 0 || row_ptr[n] != nnz || row_ptr.windows(2).any(|pair| pair[0] > pair[1]) {
        return Err("invalid CSR row pointers".into());
    }
    for pair in row_ptr.windows(2) {
        let columns = &col_idx[pair[0]..pair[1]];
        if columns.last().is_some_and(|&column| column >= n)
            || columns.windows(2).any(|cols| cols[0] >= cols[1])
        {
            return Err("CSR columns must be sorted, unique and within the matrix".into());
        }
    }
    if values.iter().chain(&rhs).any(|value| !value.is_finite()) {
        return Err("CSR values and RHS must be finite".into());
    }
    solve_csr(row_ptr, col_idx, values, &rhs)
}
