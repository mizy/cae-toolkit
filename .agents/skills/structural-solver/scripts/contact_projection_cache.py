"""Disk storage for contact response columns of one elastic operator."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np


class ContactProjectionColumns:
    """Keep independently written records for one observation layout."""

    def __init__(self, path, size):
        self.path = path
        self.path.mkdir(parents=True, exist_ok=True)
        self.size = size

    def _file(self, kind, index):
        return self.path / f"{kind}-{index}.npz"

    def contains(self, kind, index):
        return self._file(kind, index).is_file()

    def read(self, kind, index):
        try:
            with np.load(self._file(kind, index), allow_pickle=False) as data:
                values = data["column"]
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            return None
        if values.shape != (self.size,) or values.dtype != np.float64 or not np.isfinite(values).all():
            return None
        return values

    def write(self, kind, index, column):
        if column.shape != (self.size,) or column.dtype != np.float64 or not np.isfinite(column).all():
            raise ValueError("cannot cache an invalid contact response column")
        with NamedTemporaryFile(dir=self.path, prefix=".response-", delete=False) as stream:
            temp = Path(stream.name)
            try:
                np.savez(stream, column=column)
                stream.flush()
                temp.replace(self._file(kind, index))
            finally:
                temp.unlink(missing_ok=True)


class ContactProjectionCache(ContactProjectionColumns):
    """Key primary and supplemental observations by their elastic operator and DOF order."""

    def __init__(self, root, stiffness, pinned, candidates):
        digest = sha256(b"contact-projections-v1\0")
        for values in (np.asarray(stiffness.shape, dtype="<u8"), stiffness.indptr, stiffness.indices,
                       stiffness.data, pinned, candidates):
            packed = np.ascontiguousarray(values)
            digest.update(f"{packed.dtype.str}:{packed.nbytes}\0".encode())
            digest.update(memoryview(packed).cast("B"))
        super().__init__(Path(root) / digest.hexdigest(), len(candidates) + len(pinned))

    def extra_columns(self, dofs):
        packed = np.ascontiguousarray(dofs, dtype="<i8")
        digest = sha256(memoryview(packed).cast("B")).hexdigest()
        return ContactProjectionColumns(self.path / "extra" / digest, self.size + len(packed))
