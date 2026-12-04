"""@entry Inspect pressure and signed branch flux on fixed metric stations of native VTI files."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_field_export import inspect, read_field


def collect_stations(h, u, p, wet, face):
    stations = []
    for x in [0.10, 0.48, 0.86]:
        i = round(x / h)
        mask = wet[:, :, i - 1] & wet[:, :, i]
        column = 0.5 * (u[:, :, i - 1] + u[:, :, i]) * mask
        q = column.sum() * h**2
        lower = column[:, : round(0.20 / h)].sum() * h**2
        stations.append(
            {
                "q": q,
                "lower": lower,
                "p": (0.5 * (p[:, :, i - 1] + p[:, :, i]))[mask].mean(),
                "mac_face_q": face[:, :, i].sum() * h**2,
                "mac_face_lower": face[:, : round(0.20 / h), i].sum() * h**2,
            }
        )
    return stations


def reference(path):
    meta, fields = read_field(path)
    conservation = inspect(meta, fields)
    h = meta["spacing_m"][0]
    u = fields["velocity_m_s"][..., 0].astype(float)
    p = fields["pressure_pa"].astype(float)
    wet = fields["solid_mask"] == 0
    face = fields["u_xface_m_s"].astype(float)
    stations = collect_stations(h, u, p, wet, face)
    return {
        "grid": meta["grid_cells"],
        "steps": meta["step"],
        "time_s": meta["time_s"],
        "revision": meta["solver_revision"],
        "dp": stations[0]["p"] - stations[2]["p"],
        "share": stations[1]["lower"] / stations[1]["q"],
        "stations": stations,
        "max_w": np.abs(fields["velocity_m_s"][..., 2]).max().item(),
        "conservation": conservation,
    }


def independent(path):
    from check_volume_reference import rollout

    case = json.loads(path.read_text())
    runs = []
    for row in rollout(case, {760, 1600}, include_fields=True):
        positive = row["faces"][0]
        face = np.pad(positive, ((0, 0), (0, 0), (1, 0)))
        face[:, :, 0] = case["inlet_speed_m_s"]
        u = 0.5 * (face[:, :, 1:] + face[:, :, :-1])
        stations = collect_stations(
            case["cell_size_m"],
            u,
            row["kinematic"] * case["density_kg_m3"],
            ~row["solid"],
            face,
        )
        runs.append(
            {
                "step": row["step"],
                "dp": stations[0]["p"] - stations[2]["p"],
                "share": stations[1]["lower"] / stations[1]["q"],
            }
        )
    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fields", type=Path, nargs="*")
    parser.add_argument("--independent-case", type=Path)
    args = parser.parse_args()
    result = (
        independent(args.independent_case)
        if args.independent_case
        else [reference(p) for p in args.fields]
    )
    print(json.dumps(result, indent=2))
