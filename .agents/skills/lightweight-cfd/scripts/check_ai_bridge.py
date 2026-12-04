"""Compare cold and AI-started steady results to an independently advanced FP64 solution."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from check_field_export import inspect, read_field
from reference_pressure_ports import PressureChannel, physical_mask


def verify(binary, cold_path, ai_path, reference_steps):
    cold, ai = (json.loads(path.read_text()) for path in (cold_path, ai_path))
    case = cold["case"]
    if (
        case.get("initial_flow")
        or case != {k: v for k, v in ai["case"].items() if k != "initial_flow"}
        or ai["case"].get("initial_flow", {}).get("method") != "ai_volume_prediction"
        or cold["steady"]["policy"] != ai["steady"]["policy"]
        or cold["solver_revision"] != ai["solver_revision"]
        or any(r["steady"]["status"] != "settled" or r["changes"] for r in (cold, ai))
        or reference_steps <= max(cold["steps"], ai["steps"])
    ):
        raise ValueError(
            "Expected settled rest and AI runs for the same case, revision and policy, and a longer reference"
        )
    oracle = PressureChannel(case, physical_mask(case))
    for _ in range(reference_steps):
        oracle.step()
    ref_u = oracle.velocity[0, 0]
    ref_v_top = oracle.velocity[1, 0, :, 1:]
    wet = ~oracle.solid[0]
    gauge_pa = oracle.q[0][wet] * case["density_kg_m3"]
    policy = cold["steady"]["policy"]
    u_limit = policy["velocity_absolute_m_s"] + policy["relative_change"] * max(
        abs(ref_u).max(), abs(ref_v_top).max()
    )
    p_limit = (
        policy["pressure_absolute_pa"] + policy["relative_change"] * abs(gauge_pa).max()
    )
    reference_flow = ref_u[:, -1].sum() * 8 * oracle.h**2
    flow_limit = policy["flow_absolute_m3_s"] + policy["relative_change"] * abs(
        reference_flow
    )
    results = {}
    with tempfile.TemporaryDirectory() as folder:
        for name, run, path in [("cold", cold, cold_path), ("ai", ai, ai_path)]:
            snapshot = Path(folder) / "replay.vti"
            with snapshot.open("wb") as out:
                subprocess.run(
                    [binary, "--case", path, "--vti"], stdout=out, check=True
                )
            meta, a = read_field(snapshot)
            inspect(meta, a)
            if (
                meta["solver_revision"] != run["solver_revision"]
                or meta["run"]["case"] != run["case"]
            ):
                raise ValueError(
                    "Reference comparison requires replay by the same version on the same case"
                )
            du = max(
                abs(a["u_xface_m_s"] - ref_u).max(),
                abs(a["v_yface_m_s"][:, 1:] - ref_v_top).max(),
                abs(a["w_zface_m_s"]).max(),
            )
            dp = abs(
                a["kinematic_pressure_m2_s2"][:, wet].astype(float)
                * case["density_kg_m3"]
                - gauge_pa
            ).max()
            dq = run["steady"]["final_flow"]["outlet_flow_m3_s"] - reference_flow
            peak, limit = (
                run["steady"][k]
                for k in ("peak_divergence_s_inv", "divergence_tolerance_s_inv")
            )
            if du > u_limit or dp > p_limit or abs(dq) > flow_limit or peak > limit:
                raise ValueError(
                    f"{name} failed accuracy check: du={du}, dp={dp}, dq={dq}, peak divergence={peak}"
                )
            results[name] = {
                "steps": run["steps"],
                "max_face_velocity_error_m_s": float(du),
                "max_pressure_error_pa": float(dp),
                "outlet_error_m3_s": float(dq),
                "outlet_relative_error": float(dq / reference_flow)
                if reference_flow
                else None,
                "peak_divergence_s_inv": peak,
                "divergence_limit_s_inv": limit,
            }
    return {
        "reference_steps": reference_steps,
        "reference": "same-grid FP64 sparse-direct pressure, started from rest",
        "velocity_limit_m_s": float(u_limit),
        "pressure_limit_pa": float(p_limit),
        "outlet_limit_m3_s": float(flow_limit),
        "reference_outlet_m3_s": float(reference_flow),
        **results,
    }


def main():
    """@entry Check independently recomputed velocity, pressure and flow at both stopping points."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cold_run", type=Path)
    p.add_argument("ai_run", type=Path)
    p.add_argument("--reference-steps", type=int, default=6000)
    p.add_argument(
        "--binary",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "target/release/lightweight-cfd",
    )
    args = p.parse_args()
    print(
        json.dumps(
            verify(args.binary, args.cold_run, args.ai_run, args.reference_steps),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
