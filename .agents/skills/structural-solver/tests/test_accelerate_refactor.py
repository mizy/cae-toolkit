from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from native_solver import _accelerate_csr, factor_accelerate


@pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("clang"), reason="requires the macOS Accelerate SDK")
@pytest.mark.parametrize("index_dtype", (np.int32, np.int64))
def test_refactor_checks_sparsity_and_refuses_failed_numeric_factor(tmp_path, index_dtype):
    source = Path(__file__).resolve().parents[1] / "native" / "src" / "accelerate.c"
    library = tmp_path / "factor.dylib"
    subprocess.run(["clang", "-O2", "-dynamiclib", str(source), "-framework", "Accelerate", "-o", str(library)],
                   check=True, capture_output=True)
    def csr(values):
        matrix = csr_matrix(values)
        matrix.indptr = matrix.indptr.astype(index_dtype)
        matrix.indices = matrix.indices.astype(index_dtype)
        return matrix

    first = csr([[4., 1.], [1., 3.]])
    second = csr([[3., .5], [.5, 2.]])
    starts, indices, values, narrow = _accelerate_csr(first, has_i32=True)
    assert narrow == (index_dtype == np.int32)
    if narrow:
        assert starts is first.indptr and indices is first.indices and values is first.data
    rhs = np.array([3., 1.])
    with factor_accelerate(first, library) as factor:
        assert factor.refactor(second)
        np.testing.assert_allclose(second @ factor(rhs), rhs)
        batch = np.column_stack([rhs, 2. * rhs, [5., -2.]])
        original = batch.copy()
        np.testing.assert_allclose(second @ factor(batch), batch)
        np.testing.assert_array_equal(batch, original)
        movable = np.array(batch, order="F", copy=True)
        assert factor.solve_in_place(movable) is movable
        np.testing.assert_allclose(second @ movable, original)
        with pytest.raises(ValueError, match="Fortran-order"):
            factor.solve_in_place(np.array(batch, order="C", copy=True))
        assert not factor.refactor(csr(np.eye(2)))
        np.testing.assert_allclose(second @ factor(rhs), rhs)
        assert not factor.refactor(csr([[-4., 1.], [1., -3.]]))
        with pytest.raises(RuntimeError, match="vector solve failed"):
            factor(rhs)
    with pytest.raises(RuntimeError, match="vector solve failed"):
        factor(rhs)
