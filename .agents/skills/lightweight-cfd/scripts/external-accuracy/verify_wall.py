"""@entry Check an accepted block run against a body-fitted reference at matching SI coordinates."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare import block_outputs, errors, read_run, section


def pressure_force_samples(pressure, wet, h):
    """On the two flat x-normal block walls, integrate nearest and extrapolated pressure."""
    nearest = extrapolated = 0.0
    for side in (-1, 1):
        panels = wet & np.roll(~wet, -side, axis=2)
        assert np.roll(wet, side, axis=2)[panels].all()
        p0 = pressure[panels]
        p1 = np.roll(pressure, side, axis=2)[panels]
        nearest += side * h**2 * p0.sum()
        extrapolated += side * h**2 * (1.5 * p0 - 0.5 * p1).sum()
    return float(nearest), float(extrapolated)


def measure(folder, reference):
    run, frames = read_run(folder)
    case = run["case"]
    h = round(case["cell_size_m"], 6)
    fem = np.load(reference / f"centers-{round(1000 * h)}mm.npy")
    ref = json.loads((reference / "results.json").read_text())
    wet = np.isfinite(fem[..., 0])
    solid = np.zeros(wet.size, dtype=bool)
    for start, length in case["geometry"]["solid_runs"]:
        solid[start : start + length] = True
    np.testing.assert_array_equal(solid.reshape(wet.shape), ~wet)
    scheme = case.get("wall_flux", "linear")
    result = {
        "scheme": scheme,
        "solver_revision": run["solver_revision"],
        "reference_dofs": ref["dofs"],
        "h_m": h,
        "windows": [],
    }
    fem[..., 3] -= section(fem, 0.86, h)[..., 3].mean()
    fem_nearest, fem_extrapolated = pressure_force_samples(fem[..., 3], wet, h)
    wall_reference = ref["pressure_drag_n"]
    result["reference_pressure_drag_n"] = wall_reference
    result["fem_nearest_pressure_drag_n"] = fem_nearest
    result["fem_extrapolated_pressure_drag_n"] = fem_extrapolated
    for i, f in enumerate(frames):
        w = run["windows"][i]
        q = block_outputs(
            f,
            wet,
            h,
            case["inlet_speed_m_s"],
            block_y=ref.get("block_y_m", (0.16, 0.26)),
            clearance=ref.get("span_clearance_m", 0.01),
            scheme=scheme,
        )
        q["drag_n"] = w["mean_drag_n"]
        q["max_sampled_div_per_s"] = w["max_sampled_div_per_s"]
        assert (
            q["max_sampled_div_per_s"]
            <= case["max_fractional_volume_imbalance_per_step"]
            / case["time_step_s"]
            * 1.001
        )
        np.testing.assert_allclose(
            q["pressure_drag_n"] + q["viscous_drag_n"], q["drag_n"], rtol=5e-6
        )
        f[..., 3] -= section(f, 0.86, h)[..., 3].mean()
        nearest, extrapolated = pressure_force_samples(f[..., 3], wet, h)
        np.testing.assert_allclose(nearest, q["pressure_drag_n"], rtol=1e-6)
        q["pressure_force_sampling"] = {
            "fem_nearest_minus_integrated_pct": 100
            * (fem_nearest / wall_reference - 1),
            "mac_minus_fem_nearest_pct": 100 * (nearest - fem_nearest) / wall_reference,
            "mac_extrapolated_n": extrapolated,
            "mac_extrapolated_minus_integrated_pct": 100
            * (extrapolated / wall_reference - 1),
        }
        q["field"] = errors(f, fem, wet, ref["dp_pa"])
        q["relative_error_pct"] = {
            k: 100 * (q[k] / ref[k] - 1)
            for k in (
                "dp_pa",
                "drag_n",
                "pressure_drag_n",
                "gap_flow_m3_s",
                "lower_passage_m3_s",
            )
            if k in ref
        }
        q["share_error_pp"] = 100 * (q["share"] - ref["share"])
        q["end_time_s"] = w["end_step"] * case["time_step_s"]
        result["windows"].append(q)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("reference", type=Path)
    args = ap.parse_args()
    print(json.dumps(measure(args.run, args.reference), indent=2, allow_nan=False))
