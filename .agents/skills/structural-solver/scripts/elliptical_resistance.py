"""Section resistance of axially compressed, slender elliptical tubes."""
from __future__ import annotations

from math import isfinite, sqrt


def equivalent_diameter_critical_stress_mpa(major_mm, minor_mm, wall_mm, modulus_mpa, poisson):
    """Thin-wall elastic local buckling stress in MPa, with full axis lengths."""
    if not (isfinite(modulus_mpa) and modulus_mpa > 0 and -1 < poisson < 0.5
            and isfinite(major_mm) and 0 < minor_mm <= major_mm
            and 0 < wall_mm < minor_mm**2 / (2 * major_mm)):
        raise ValueError("invalid offset ellipse dimensions or elastic constants")
    equivalent_diameter = major_mm**2 / minor_mm
    return 2 * modulus_mpa * wall_mm / (sqrt(3 * (1 - poisson**2)) * equivalent_diameter)


def resistance_reduction(slenderness, aspect_ratio, imperfection_over_wall):
    """McCann et al. (2016), Eqs. 11–19, with dimensionless inputs."""
    if not (isfinite(slenderness) and slenderness > 0 and 1 <= aspect_ratio <= 5
            and 0 <= imperfection_over_wall <= 1):
        raise ValueError("invalid slenderness, aspect ratio, or relative imperfection")
    elastic_limit = 0.288
    if slenderness <= elastic_limit:
        return 1.0

    alpha = 0.62 / (1 + 1.91 * (imperfection_over_wall / aspect_ratio)**1.44)
    transition = sqrt(alpha / 0.4)
    transition += (elastic_limit - transition) * (1 - aspect_ratio**-0.1)
    beta_one = 1 - aspect_ratio**-0.5
    beta_two = (0.09 + alpha) / aspect_ratio - 0.09
    if slenderness >= transition:
        return beta_one / slenderness + beta_two / slenderness**2
    at_transition = beta_one / transition + beta_two / transition**2
    return 1 - (1 - at_transition) * (slenderness - elastic_limit) / (transition - elastic_limit)


def section_resistance_n(area_mm2, aspect_ratio, critical_stress_mpa, strength_mpa, imperfection_over_wall):
    """@entry Evaluate the design resistance using explicit material and section properties."""
    if not all(isfinite(value) and value > 0 for value in (area_mm2, critical_stress_mpa, strength_mpa)):
        raise ValueError("section resistance requires a positive area and compressive stresses")
    slenderness = sqrt(strength_mpa / critical_stress_mpa)
    reduction = resistance_reduction(slenderness, aspect_ratio, imperfection_over_wall)
    return area_mm2 * strength_mpa * reduction
