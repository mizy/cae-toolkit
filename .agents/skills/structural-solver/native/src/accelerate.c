#include <Accelerate/Accelerate.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void report_error(const char *message) {
    (void)message;
}

typedef struct {
    int n;
    long *starts;
    int *indices;
    double *packed;
    SparseOpaqueFactorization_Double factor;
} StructuralFactor;

void structural_accelerate_release(StructuralFactor *handle) {
    if (handle) {
        SparseCleanup(handle->factor);
        free(handle->starts);
        free(handle->indices);
        free(handle->packed);
        free(handle);
    }
}

static inline size_t csr_index(const void *indices, size_t offset, bool narrow) {
    return narrow ? (size_t)((const int32_t *)indices)[offset] : ((const size_t *)indices)[offset];
}

/* Consecutive lower CSR rows are the upper CSC columns of the transpose. */
static StructuralFactor *factor_csr(
    size_t n, const void *row_ptr, const void *column_indices, const double *values, bool narrow
) {
    if (n == 0 || n > INT_MAX || csr_index(row_ptr, n, narrow) > LONG_MAX) return NULL;
    long *starts = malloc((n + 1) * sizeof(*starts));
    if (!starts) return NULL;
    starts[0] = 0;
    for (size_t row = 0; row < n; ++row) {
        size_t first = csr_index(row_ptr, row, narrow);
        size_t end = first, stop = csr_index(row_ptr, row + 1, narrow);
        while (end < stop && csr_index(column_indices, end, narrow) <= row) ++end;
        starts[row + 1] = starts[row] + (long)(end - first);
    }
    size_t entries = (size_t)starts[n];
    int *indices = malloc(entries * sizeof(*indices));
    double *packed = malloc(entries * sizeof(*packed));
    StructuralFactor *handle = malloc(sizeof(*handle));
    if (!indices || !packed || !handle) {
        free(starts);
        free(indices);
        free(packed);
        free(handle);
        return NULL;
    }
    for (size_t row = 0; row < n; ++row) {
        size_t count = (size_t)(starts[row + 1] - starts[row]);
        size_t first = csr_index(row_ptr, row, narrow);
        memcpy(packed + starts[row], values + first, count * sizeof(*packed));
        if (narrow) {
            memcpy(indices + starts[row], (const int32_t *)column_indices + first, count * sizeof(*indices));
        } else {
            for (size_t i = 0; i < count; ++i) {
                indices[starts[row] + i] = (int)((const size_t *)column_indices)[first + i];
            }
        }
    }

    SparseMatrix_Double matrix = {
        .structure = {
            .rowCount = (int)n, .columnCount = (int)n, .columnStarts = starts,
            .rowIndices = indices, .blockSize = 1,
            .attributes = {.kind = SparseSymmetric, .triangle = SparseUpperTriangle},
        },
        .data = packed,
    };
    SparseSymbolicFactorOptions symbolic = {
        .control = SparseDefaultControl, .orderMethod = SparseOrderDefault,
        .malloc = malloc, .free = free, .reportError = report_error,
    };
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (__builtin_available(macOS 26.0, *)) {
        symbolic.orderMethod = SparseOrderMTMetis;
    }
#endif
    SparseNumericFactorOptions numeric = {.control = SparseDefaultControl};
    *handle = (StructuralFactor){
        .n = (int)n, .starts = starts, .indices = indices, .packed = packed,
        .factor = SparseFactor(SparseFactorizationCholesky, matrix, symbolic, numeric),
    };
    if (handle->factor.status != SparseStatusOK) {
        structural_accelerate_release(handle);
        return NULL;
    }
    return handle;
}

StructuralFactor *structural_accelerate_factor(
    size_t n, const size_t *row_ptr, const size_t *column_indices, const double *values
) {
    return factor_csr(n, row_ptr, column_indices, values, false);
}

StructuralFactor *structural_accelerate_factor_i32(
    size_t n, const int32_t *row_ptr, const int32_t *column_indices, const double *values
) {
    return factor_csr(n, row_ptr, column_indices, values, true);
}

static bool refactor_csr(StructuralFactor *handle, size_t n, const void *row_ptr,
                         const void *column_indices, const double *values, bool narrow) {
    if (!handle || n != (size_t)handle->n || handle->factor.status != SparseStatusOK) return false;
    for (size_t row = 0; row < n; ++row) {
        size_t count = (size_t)(handle->starts[row + 1] - handle->starts[row]);
        size_t first = csr_index(row_ptr, row, narrow), end = csr_index(row_ptr, row + 1, narrow);
        if (end - first < count || (first + count < end && csr_index(column_indices, first + count, narrow) <= row)) {
            return false;
        }
        const int *packed = handle->indices + handle->starts[row];
        if (narrow) {
            if (memcmp((const int32_t *)column_indices + first, packed, count * sizeof(*packed)) != 0) return false;
        } else {
            const size_t *indices = column_indices;
            for (size_t i = 0; i < count; ++i) {
                if (indices[first + i] != (size_t)packed[i]) return false;
            }
        }
    }
    for (size_t row = 0; row < n; ++row) {
        size_t count = (size_t)(handle->starts[row + 1] - handle->starts[row]);
        size_t first = csr_index(row_ptr, row, narrow);
        memcpy(handle->packed + handle->starts[row], values + first, count * sizeof(double));
    }
    SparseMatrix_Double matrix = {
        .structure = {
            .rowCount = handle->n, .columnCount = handle->n, .columnStarts = handle->starts,
            .rowIndices = handle->indices, .blockSize = 1,
            .attributes = {.kind = SparseSymmetric, .triangle = SparseUpperTriangle},
        },
        .data = handle->packed,
    };
    SparseRefactor(matrix, &handle->factor);
    return handle->factor.status == SparseStatusOK;
}

bool structural_accelerate_refactor(StructuralFactor *handle, size_t n, const size_t *row_ptr,
                                     const size_t *column_indices, const double *values) {
    return refactor_csr(handle, n, row_ptr, column_indices, values, false);
}

bool structural_accelerate_refactor_i32(StructuralFactor *handle, size_t n, const int32_t *row_ptr,
                                         const int32_t *column_indices, const double *values) {
    return refactor_csr(handle, n, row_ptr, column_indices, values, true);
}

/* Each RHS occupies one column, with the solution replacing it in place. */
bool structural_accelerate_solve(StructuralFactor *handle, size_t rhs_count, double *solution) {
    if (!handle || handle->factor.status != SparseStatusOK || rhs_count == 0 || rhs_count > INT_MAX) return false;
    DenseMatrix_Double rhs = {
        .rowCount = handle->n, .columnCount = (int)rhs_count, .columnStride = handle->n, .data = solution,
    };
    SparseSolve(handle->factor, rhs);
    return true;
}

bool structural_accelerate_cholesky(size_t n, size_t rhs_count,
                                    const size_t *row_ptr, const size_t *column_indices,
                                    const double *values, double *solution) {
    StructuralFactor *handle = structural_accelerate_factor(n, row_ptr, column_indices, values);
    bool success = structural_accelerate_solve(handle, rhs_count, solution);
    structural_accelerate_release(handle);
    return success;
}
