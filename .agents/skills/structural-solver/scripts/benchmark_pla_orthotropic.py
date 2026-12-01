#!/usr/bin/env python3
"""Replay PLA off-axis tensile moduli with a homogeneous T10 gauge model."""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from assembly import Material, material_elasticity
from orthotropic import OrthotropicMaterial
from solve import NATIVE_BIN, run_solve


SOURCE = "https://doi.org/10.1016/j.tws.2024.111800"
ANGLES = (15, 30, 45, 60, 75)
# Li et al., Table 4. Figure 13 experimental marker centers are digitized to
# the nearest MPa. The theoretical curves in that figure are not inputs.
PUBLISHED = {
    "0": {
        "young": (2669, 2583, 2208), "nu12": 0.43, "nu13": 0.37, "g12": 919, "g13": 844,
        "12": (2653, 2642, 2615, 2602, 2609), "13": (2568, 2396, 2303, 2274, 2272),
    },
    "-0.05": {
        "young": (2785, 2649, 2251), "nu12": 0.43, "nu13": 0.40, "g12": 924, "g13": 868,
        "12": (2739, 2697, 2646, 2641, 2651), "13": (2664, 2549, 2364, 2330, 2301),
    },
}


def material_properties(published, plane, angle):
    c, s = np.cos(angle), np.sin(angle)
    axes = [[c, -s, 0], [s, c, 0], [0, 0, 1]] if plane == "12" else [[c, 0, -s], [0, 1, 0], [s, 0, c]]
    return {
        "young_moduli_mpa": list(published["young"]),
        "poisson_ratios": {"12": published["nu12"], "13": published["nu13"], "23": 0.30},
        "shear_moduli_mpa": {"12": published["g12"], "13": published["g13"], "23": published["young"][2] / 2.6},
        "axes": axes,
    }


def analytical_modulus(published, plane, angle):
    c, s = np.cos(angle), np.sin(angle)
    young = published["young"]
    e1, ei = young[0], young[int(plane[1]) - 1]
    return 1 / (c**4 / e1 + s**4 / ei + (1 / published[f"g{plane}"] - 2 * published[f"nu{plane}"] / e1) * c**2 * s**2)


def measure(material):
    start = perf_counter()
    report = run_solve(geometry="box:125,13,4", units="mm", mesh_size=2.5,
                       fixes=["x_min"], loads=["x_max: fx=100"], material=material,
                       with_benchmarks=False, stress_probes=["52.5,3,1:72.5,10,3"], backend="cpu")
    seconds = perf_counter() - start
    if not all(gate["passed"] for gate in report["gates"].values()) or not report["runtime"]["solver"].startswith("rust "):
        raise RuntimeError("native CPU gauge solve did not pass its numerical checks")
    probe, = report["results"]["stress_probes"]
    stress = np.array(probe["mean_stress_tensor"])
    strain_xx = np.linalg.solve(material_elasticity(material), stress * 1e6)[0]
    return float(stress[0] / strain_xx), seconds


def main():
    """@entry Compare a rotated T10 material against published tensile measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not NATIVE_BIN.is_file():
        parser.error("build native/ in release mode first")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    groups = []
    for gap, properties in PUBLISHED.items():
        iso = Material("filament-axis isotropic", properties["young"][0] * 1e6, properties["nu12"])
        iso_modulus, _ = measure(iso)
        for plane in ("12", "13"):
            cases = []
            for degrees, measured in zip(ANGLES, properties[plane]):
                angle = np.deg2rad(degrees)
                mat = OrthotropicMaterial.from_properties(material_properties(properties, plane, angle))
                simulated, seconds = measure(mat)
                analytic = analytical_modulus(properties, plane, angle)
                cases.append({"angle_deg": degrees, "digitized_mean_mpa": measured,
                              "simulated_mpa": simulated, "analytical_mpa": analytic,
                              "analytical_relative_error": abs(simulated / analytic - 1), "wall_seconds": seconds})
            groups.append({
                "air_gap_mm": float(gap), "plane": plane, "cases": cases,
                "orthotropic_mape": float(np.mean([abs(c["simulated_mpa"] / c["digitized_mean_mpa"] - 1) for c in cases])),
                "isotropic_mape": float(np.mean([abs(iso_modulus / c["digitized_mean_mpa"] - 1) for c in cases])),
                "isotropic_gauge_modulus_mpa": iso_modulus,
            })
    properties = material_properties(PUBLISHED["0"], "13", np.pi / 4)
    path = output / "pla-gap0-plane13-45deg.json"
    path.write_text(json.dumps(properties, indent=2) + "\n", encoding="utf-8")
    ortho = OrthotropicMaterial.from_properties(properties)
    iso = Material("filament-axis isotropic", PUBLISHED["0"]["young"][0] * 1e6, PUBLISHED["0"]["nu12"])
    repeated = {"isotropic": [], "orthotropic": []}
    for _ in range(3):
        for label, material in (("isotropic", iso), ("orthotropic", ortho)):
            repeated[label].append(measure(material)[1])
    worst = max(case["analytical_relative_error"] for group in groups for case in group["cases"])
    result = {
        "source": SOURCE, "platform": platform.platform(), "measurement": "digitized group means, Fig. 13",
        "calibration": "Table 4 constants fitted to the same experiments",
        "assumptions": "nu23=0.30 and G23=E3/2.6 are uncalibrated and uninvolved in the in-plane uniaxial formula",
        "geometry": "125 x 13 x 4 mm rectangular tensile gauge model, 2.5 mm T10, 100 N",
        "groups": groups, "max_analytical_relative_error": worst,
        "runtime_45_degrees_plane13_gap0": {label: {"wall_samples_s": samples, "median_s": median(samples)}
                                           for label, samples in repeated.items()},
    }
    benchmark = output / "benchmark.json"
    benchmark.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(benchmark)
    return 0 if worst < 0.005 else 1


if __name__ == "__main__":
    raise SystemExit(main())
