"""Validate prescribed end-face pressure, developing channel flux and finite-body fields."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_field_export import inspect, read_field
from reference_pressure_ports import reference_run

ROOT = Path(__file__).resolve().parents[1]


def poiseuille_start(case, time_s, level=1):
    """Exact velocity at cell centres and exact continuous cross-sectional mean."""
    h = float(np.float32(case["cell_size_m"]))
    H = 40 * h
    nu = float(np.float32(case["kinematic_viscosity_m2_s"]))
    g = (
        float(np.float32(case["inlet_pressure_pa"]))
        - float(np.float32(case["outlet_pressure_pa"]))
    ) / (96 * h * case["density_kg_m3"])
    y = (np.arange(40 * level) + 0.5) * h / level
    odd = np.arange(1, 2048, 2, dtype=float)
    rise = -np.expm1(-nu * (odd * np.pi / H) ** 2 * time_s)
    profile = (
        4
        * g
        * H**2
        / (nu * np.pi**3)
        * ((rise / odd**3) @ np.sin(odd[:, None] * np.pi * y[None, :] / H))
    )
    mean = 8 * g * H**2 / (nu * np.pi**4) * (rise / odd**4).sum()
    return profile, mean


def discrete_start(case, steps, level=1):
    # Diagonalize the 1-D discrete diffusion operator. The half-cell no-slip
    # walls contribute the second ghost difference at each end row.
    ny = 40 * level
    h = float(np.float32(case["cell_size_m"])) / level
    dt = float(np.float32(case["time_step_s"])) / level**2
    nu = float(np.float32(case["kinematic_viscosity_m2_s"]))
    g = (case["inlet_pressure_pa"] - case["outlet_pressure_pa"]) / (
        case["density_kg_m3"] * 96 * h * level
    )
    matrix = (
        np.diag(np.full(ny, -2.0))
        + np.diag(np.ones(ny - 1), 1)
        + np.diag(np.ones(ny - 1), -1)
    )
    matrix[0, 0] = matrix[-1, -1] = -3.0
    w, V = np.linalg.eigh(nu * matrix / h**2)
    return V @ (((1 + dt * w) ** (steps * level**2) - 1) / w * (V.T @ np.full(ny, g)))


def measure(binary, case, steps, work):
    path = work / "case.json"
    path.write_text(json.dumps(case))
    report = json.loads(
        subprocess.check_output(
            [binary, "--case", path, "--steps", str(steps), "--json"]
        )
    )
    file = work / "accepted.vti"
    with file.open("wb") as f:
        subprocess.run(
            [binary, "--case", path, "--steps", str(steps), "--vti"],
            stdout=f,
            check=True,
        )
    meta, arrays = read_field(file)
    check = inspect(meta, arrays)
    assert (
        report["steps"] == steps
        and report["final_flow"]["momentum_transport_number"] <= 1
    )
    return report, arrays, check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--binary", type=Path, default=ROOT / "target/release/lightweight-cfd"
    )
    p.add_argument(
        "--splitter-refinements",
        nargs="+",
        type=int,
        help="also run the fixed-head A/B grid comparison at these linear refinement factors",
    )
    args = p.parse_args()
    binary = args.binary.resolve()
    template = json.loads((ROOT / "web/samples/pressure-splitter.json").read_text())
    records = {}
    with TemporaryDirectory() as temp:
        work = Path(temp)
        duct = {**template, "geometry": {"type": "empty"}, "inlet_pressure_pa": 0.00216}
        for step in [16, 160, 800, 4000, 16000]:
            r, a, _ = measure(binary, duct, step, work)
            profile, mean = poiseuille_start(
                duct, step * float(np.float32(duct["time_step_s"]))
            )
            u = a["u_xface_m_s"][0, :, 48]
            rms = np.linalg.norm(u - profile) / np.linalg.norm(profile)
            bulk = r["final"]["inlet_speed_m_s"]
            records[f"duct_{step}"] = {
                "time_s": r["final"]["time_s"],
                "mean_m_s": bulk,
                "exact_mean_m_s": mean,
                "profile_relative_l2": rms,
                "relative_flow_error": bulk / mean - 1,
                "method": r["pressure_paths"][0]["path"],
            }
            discrete = discrete_start(duct, step)
            records[f"duct_{step}"]["matched_discrete_profile_relative_l2"] = float(
                np.linalg.norm(u - discrete) / np.linalg.norm(discrete)
            )
            records[f"duct_{step}"]["continuum_profile_within_two_percent"] = bool(
                rms < 0.02
            )
            records[f"duct_{step}"]["refined_discrete_continuum_l2"] = {}
            for level in (2, 4):
                y, _ = poiseuille_start(
                    duct, step * float(np.float32(duct["time_step_s"])), level
                )
                fine = discrete_start(duct, step, level)
                records[f"duct_{step}"]["refined_discrete_continuum_l2"][level] = float(
                    np.linalg.norm(fine - y) / np.linalg.norm(y)
                )
            assert (
                records[f"duct_{step}"]["matched_discrete_profile_relative_l2"] < 5e-4
                and abs(bulk / mean - 1) < 0.01
            )
        stl = ROOT / "web/samples/tapered-block-mm.stl"
        volume = json.loads(
            subprocess.check_output(
                [binary, "--stl", stl, "--scale-to-m", ".001", "--case-only"]
            )
        )
        negative = {**template, "inlet_pressure_pa": -0.18}
        thermal = json.loads((ROOT / "web/samples/heated-block.json").read_text())[
            "thermal"
        ]
        heated = {**negative, "thermal": {**thermal, "inlet_temperature_k": 303}}
        buoyant = {
            **heated,
            "thermal": {
                **heated["thermal"],
                "buoyancy": {
                    "reference_temperature_k": 300,
                    "expansion_per_k": 0.003,
                    "gravity_m_s2": [-3, -9.81, 0],
                },
            },
        }
        opts = [
            ("splitter", template, 160),
            (
                "offset",
                {
                    **template,
                    "geometry": {
                        **template["geometry"],
                        "y_min_m": 0.06,
                        "y_max_m": 0.36,
                    },
                },
                160,
            ),
            ("reverse", negative, 160),
            ("heat_reverse", heated, 96),
            ("buoyant_reverse", buoyant, 96),
            (
                "finite_stl",
                {
                    **volume,
                    "inlet": "pressure",
                    "inlet_speed_m_s": 0,
                    "inlet_pressure_pa": 0.18,
                    "max_fractional_volume_imbalance_per_step": 2e-6,
                },
                96,
            ),
        ]
        for name, case, steps in opts:
            r, a, conservation = measure(binary, case, steps, work)
            ref = reference_run(case, steps, case["time_step_s"], include_faces=True)
            solid = np.broadcast_to(ref["solid"], a["solid_mask"].shape)
            np.testing.assert_array_equal(solid, a["solid_mask"])
            wet = ~solid
            v = ref["faces"]
            dv = []
            for actual, exact in zip(
                (a["u_xface_m_s"], a["v_yface_m_s"][:, 1:], a["w_zface_m_s"][1:]),
                (v[0], v[1, :, :, 1:], v[2, :, :, 1:]),
            ):
                dv.append(float(np.sqrt(np.mean((actual - exact) ** 2))))
            dq = a["kinematic_pressure_m2_s2"] - ref["kinematic"]
            dp_rms = float(np.sqrt(np.mean((case["density_kg_m3"] * dq[wet]) ** 2)))
            f = r["final_flow"]
            records[name] = {
                "solver_revision": r["solver_revision"],
                "steps": steps,
                "inlet_flow_m3_s": f["inlet_flow_m3_s"],
                "reference_inlet_flow_m3_s": ref["inlet_flow_m3_s"],
                "outlet_flow_m3_s": f["outlet_flow_m3_s"],
                "reference_outlet_flow_m3_s": ref["outlet_flow_m3_s"],
                "face_rms_m_s": dv,
                "pressure_rms_pa": dp_rms,
                "final_drag_error_n_per_m": r["final"]["drag_n_per_m"]
                - ref["mean_drag_n_per_m"],
                "boundary_dp_pa": r["prescribed_pressure_drop_pa"],
                "cell_section_dp_pa": f["pressure_drop_pa"],
                "max_abs_div_s_inv": conservation["max_abs_div_s_inv"],
                "transport_number": f["momentum_transport_number"],
            }
            assert max(dv) < 1e-4 and dp_rms < 0.005
            assert abs(f["inlet_flow_m3_s"] - ref["inlet_flow_m3_s"]) < 2e-6
            if "thermal" in ref:
                keys = [
                    "temperature_max_k",
                    "solid_to_fluid_w_per_m",
                    "advection_net_out_w_per_m",
                    "balance_error_w_per_m",
                ]
                delta = {k: r["final_thermal"][k] - ref["thermal"][k] for k in keys}
                records[name]["thermal_errors"] = delta
                assert (
                    abs(delta["temperature_max_k"]) < 0.003
                    and abs(delta["advection_net_out_w_per_m"]) < 0.02
                )
    if args.splitter_refinements:
        grids = {}
        for name, bounds in [("center", (0.05, 0.35)), ("offset", (0.06, 0.36))]:
            case = {
                **template,
                "geometry": {
                    **template["geometry"],
                    "y_min_m": bounds[0],
                    "y_max_m": bounds[1],
                },
            }
            grids[name] = {}
            for level in args.splitter_refinements:
                result = reference_run(
                    case, 800, 0.8, level, include_faces=True, time_substeps=level
                )
                flux = result.pop("faces")[0, :, :, 48 * level].clip(min=0)
                result.pop("kinematic")
                result.pop("solid")
                result["lower_forward_fraction"] = float(
                    flux[:, : 20 * level].sum() / flux.sum()
                )
                grids[name][level] = result
        records["splitter_grids"] = grids
    print(json.dumps(records, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
