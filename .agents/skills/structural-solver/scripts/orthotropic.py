"""Engineering constants and material orientation for orthotropic solids."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


PAIRS = ("12", "13", "23")
VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))


def _numbers(value, name):
    try:
        return np.asarray(value, dtype=float)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(f"{name} must contain numeric values") from error


def _strain_transform(axes: np.ndarray) -> np.ndarray:
    """Map global engineering strains to the local material frame."""
    strains = np.zeros((6, 3, 3))
    for k, (i, j) in enumerate(VOIGT):
        strains[k, i, j] = strains[k, j, i] = 1.0 if i == j else 0.5
    local = axes @ strains @ axes.T
    return np.array([local[:, i, j] * (1 if i == j else 2) for i, j in VOIGT])


@dataclass(frozen=True)
class OrthotropicMaterial:
    """Stiffness in the global frame and the engineering inputs used to build it."""

    stiffness_pa: np.ndarray
    young_moduli_mpa: tuple[float, float, float]
    poisson_ratios: dict[str, float]
    shear_moduli_mpa: dict[str, float]
    axes: np.ndarray

    @classmethod
    def from_properties(cls, properties: dict) -> OrthotropicMaterial:
        expected = {"young_moduli_mpa", "poisson_ratios", "shear_moduli_mpa"}
        if not isinstance(properties, dict) or properties.keys() - (expected | {"axes"}) or expected - properties.keys():
            raise ValueError("orthotropic material requires young_moduli_mpa, poisson_ratios and shear_moduli_mpa")
        young = _numbers(properties["young_moduli_mpa"], "young_moduli_mpa")
        if young.shape != (3,) or not np.isfinite(young).all() or np.any(young <= 0):
            raise ValueError("young_moduli_mpa requires three positive finite moduli")
        pair_values = []
        for key in ("poisson_ratios", "shear_moduli_mpa"):
            values = properties[key]
            if not isinstance(values, dict) or values.keys() != set(PAIRS):
                raise ValueError(f"{key} requires pairs 12, 13 and 23")
            values = _numbers([values[pair] for pair in PAIRS], key)
            if values.shape != (3,) or not np.isfinite(values).all():
                raise ValueError(f"{key} values must be finite")
            pair_values.append(dict(zip(PAIRS, values.tolist())))
        poisson, shear = pair_values
        if min(shear.values()) <= 0:
            raise ValueError("shear_moduli_mpa requires positive moduli")
        axes = _numbers(properties.get("axes", np.eye(3)), "axes")
        if (axes.shape != (3, 3) or not np.isfinite(axes).all()
                or not np.allclose(axes @ axes.T, np.eye(3), rtol=0, atol=1e-8) or np.linalg.det(axes) <= 0):
            raise ValueError("axes must be three right-handed orthonormal global vectors in material order 1, 2, 3")

        # Engineering shears are in 12, 23, 31 order in the FEM representation.
        compliance = np.diag(1 / np.r_[young, shear["12"], shear["23"], shear["13"]])
        for i, j, pair in ((0, 1, "12"), (0, 2, "13"), (1, 2, "23")):
            compliance[i, j] = compliance[j, i] = -poisson[pair] / young[i]
        try:
            np.linalg.cholesky(compliance)
            stiffness = np.linalg.inv(compliance) * 1e6
        except np.linalg.LinAlgError as error:
            raise ValueError("orthotropic compliance must be positive definite") from error
        transform = _strain_transform(axes)
        stiffness = transform.T @ stiffness @ transform
        stiffness = 0.5 * (stiffness + stiffness.T)
        if not np.isfinite(stiffness).all():
            raise ValueError("orthotropic stiffness must be finite in Pa")
        try:
            np.linalg.cholesky(stiffness)
        except np.linalg.LinAlgError as error:
            raise ValueError("rotated orthotropic stiffness must be positive definite") from error
        return cls(stiffness, tuple(young.tolist()), poisson, shear, axes)

    def report(self) -> dict:
        return {
            "name": "orthotropic", "young_moduli_mpa": list(self.young_moduli_mpa),
            "poisson_ratios": self.poisson_ratios, "shear_moduli_mpa": self.shear_moduli_mpa,
            "axes": self.axes.tolist(),
        }
