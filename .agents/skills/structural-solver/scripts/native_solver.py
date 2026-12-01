"""Locate the native solver and submit a prepared CSR system without JSON overhead."""
from contextlib import contextmanager
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy.sparse import csr_matrix


_BIN_DIR = (Path(sys._MEIPASS) if getattr(sys, "frozen", False)
            else Path(__file__).resolve().parents[1] / "native" / "target" / "release")
NATIVE_BIN = _BIN_DIR / "structural_solver_native"
ACCELERATE_LIBRARY = _BIN_DIR / "libstructural_accelerate.dylib"
NATIVE_CHOLESKY = {"faer sparse Cholesky", "Accelerate sparse Cholesky"}


def _accelerate_csr(matrix, *, has_i32):
    matrix = matrix.tocsr()
    if not matrix.has_sorted_indices:
        matrix = matrix.sorted_indices()
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Accelerate factorization requires a square CSR matrix")
    narrow = has_i32 and matrix.indptr.dtype == np.int32 and matrix.indices.dtype == np.int32
    index_dtype = np.int32 if narrow else np.uintp
    return (np.ascontiguousarray(matrix.indptr, dtype=index_dtype),
            np.ascontiguousarray(matrix.indices, dtype=index_dtype),
            np.ascontiguousarray(matrix.data, dtype=np.float64), narrow)


class _AccelerateFactor:
    def __init__(self, native, handle, size):
        self.native = native
        self.handle = handle
        self.size = size

    def __call__(self, rhs):
        answer = np.array(rhs, dtype=np.float64, order="F", copy=True)
        return self.solve_in_place(answer)

    def solve_in_place(self, rhs):
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self.size or not rhs.size:
            raise ValueError("Accelerate solve requires one row per free DOF and at least one right-hand side")
        if rhs.dtype != np.float64 or not rhs.flags.f_contiguous or not rhs.flags.writeable:
            raise ValueError("an in-place solve needs a writable Fortran-order float64 buffer")
        count = 1 if rhs.ndim == 1 else rhs.shape[1]
        if not self.native.structural_accelerate_solve(self.handle, count, rhs.ctypes.data):
            raise RuntimeError("Accelerate vector solve failed")
        return rhs

    def refactor(self, matrix):
        update = getattr(self.native, "structural_accelerate_refactor", None)
        update_i32 = getattr(self.native, "structural_accelerate_refactor_i32", None)
        if (update is None and update_i32 is None) or matrix.shape != (self.size, self.size):
            return False
        starts, indices, values, narrow = _accelerate_csr(matrix, has_i32=update_i32 is not None)
        update = update_i32 if narrow else update
        if update is None:
            return False
        return update(self.handle, self.size, starts.ctypes.data, indices.ctypes.data, values.ctypes.data)


@contextmanager
def factor_accelerate(matrix, library: Path):
    """Keep the same native Cholesky factor alive for repeated vector solves."""
    native = ctypes.CDLL(str(library.resolve(strict=True)))
    ptr = ctypes.c_void_p
    build = native.structural_accelerate_factor
    build_i32 = getattr(native, "structural_accelerate_factor_i32", None)
    for entry in (build, build_i32):
        if entry is not None:
            entry.argtypes = [ctypes.c_size_t, ptr, ptr, ptr]
            entry.restype = ptr
    native.structural_accelerate_solve.argtypes = [ptr, ctypes.c_size_t, ptr]
    native.structural_accelerate_solve.restype = ctypes.c_bool
    native.structural_accelerate_release.argtypes = [ptr]
    native.structural_accelerate_release.restype = None
    for name in ("structural_accelerate_refactor", "structural_accelerate_refactor_i32"):
        update = getattr(native, name, None)
        if update is not None:
            update.argtypes = [ptr, ctypes.c_size_t, ptr, ptr, ptr]
            update.restype = ctypes.c_bool
    n = matrix.shape[0]
    starts, indices, values, narrow = _accelerate_csr(matrix, has_i32=build_i32 is not None)
    factorize = build_i32 if narrow else build
    handle = factorize(n, starts.ctypes.data, indices.ctypes.data, values.ctypes.data)
    if not handle:
        raise RuntimeError("Accelerate could not factor the restrained elastic matrix")
    # The native handle owns its packed lower triangle and factor.
    del matrix, starts, indices, values

    factor = _AccelerateFactor(native, handle, n)
    try:
        yield factor
    finally:
        factor.handle = None
        native.structural_accelerate_release(handle)


@contextmanager
def assemble_native_csr(mesh, material):
    """Map the native elastic operator without creating element triplet arrays in Python."""
    with tempfile.TemporaryDirectory(prefix="structural-elastic-csr-") as folder:
        material_path = Path(folder) / "material.json"
        result = Path(folder) / "stiffness.bin"
        material_path.write_text(json.dumps(material, allow_nan=False))
        run = subprocess.run([NATIVE_BIN, "--assemble-csr", mesh, material_path, result],
                             capture_output=True, text=True, timeout=300.)
        if run.returncode:
            raise RuntimeError(run.stderr.strip() or "native elastic CSR assembly failed")
        header = np.fromfile(result, dtype="<u8", count=2)
        if len(header) != 2:
            raise ValueError("native elastic CSR header is incomplete")
        size, nnz = map(int, header)
        index_offset = 16 + 4 * (size + 1)
        value_offset = index_offset + 4 * nnz
        if size <= 0 or nnz <= 0 or result.stat().st_size != value_offset + 8 * nnz:
            raise ValueError("native elastic CSR dimensions do not match its file")
        starts = np.memmap(result, dtype="<i4", mode="r", offset=16, shape=(size + 1,))
        indices = np.memmap(result, dtype="<i4", mode="r", offset=index_offset, shape=(nnz,))
        values = np.memmap(result, dtype="<f8", mode="r", offset=value_offset, shape=(nnz,))
        if starts[0] != 0 or starts[-1] != nnz:
            raise ValueError("native elastic CSR row offsets do not match its dimensions")
        matrix = csr_matrix((values, indices, starts), shape=(size, size), copy=False)
        matrix.has_canonical_format = True
        yield matrix


def solve_native_csr(matrix, rhs):
    """Factor the CSR once for one RHS or an array shaped (cases, DOFs)."""
    rhs = np.asarray(rhs, dtype="<f8")
    if rhs.ndim not in (1, 2) or rhs.shape[-1] != matrix.shape[0] or not rhs.size:
        raise ValueError("right-hand sides do not match the CSR dimensions")
    with tempfile.TemporaryDirectory(prefix="structural-csr-") as folder:
        source = Path(folder) / "equations.bin"
        result = Path(folder) / "displacement.bin"
        with source.open("wb") as stream:
            np.asarray([matrix.shape[0], matrix.nnz], dtype="<u8").tofile(stream)
            np.asarray(matrix.indptr, dtype="<u8").tofile(stream)
            np.asarray(matrix.indices, dtype="<u8").tofile(stream)
            np.asarray(matrix.data, dtype="<f8").tofile(stream)
            rhs.tofile(stream)
        run = subprocess.run([NATIVE_BIN, "--solve-csr", source, result],
                             capture_output=True, text=True, timeout=900)
        if run.returncode:
            raise RuntimeError(run.stderr.strip() or "native direct solve failed")
        solution = np.fromfile(result, dtype="<f8")
        algorithm = run.stdout.strip()
    if solution.size != rhs.size or algorithm not in NATIVE_CHOLESKY | {"faer sparse LU"}:
        raise RuntimeError("invalid native reference result")
    return solution.reshape(rhs.shape), algorithm
