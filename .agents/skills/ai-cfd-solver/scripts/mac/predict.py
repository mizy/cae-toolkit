"""@entry Query the original PyTorch model on a MAC geometry, in the browser model's SI convention."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from steady import Decoder, Encoder, load


@torch.inference_mode()
def predict(checkpoint, case):
    model = load(checkpoint)
    cfg = json.loads(case.read_text())
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        subprocess.run(
            [
                "node",
                str(Path(__file__).with_name("inputs.mjs")),
                str(case),
                work,
                str(model.side),
            ],
            check=True,
        )

        def data(name, width):
            return torch.from_numpy(
                np.fromfile(root / (name + ".bin"), "<f4").reshape(-1, width)
            )

        upper = data("upper", 3).ravel()
        state = Encoder(model)(
            data("surface", 10), upper, data("conditions", 5).ravel()
        )
        xyz, feat = data("coords", 3), data("features", 13)
        dec = Decoder(model)
        values = torch.cat(
            [
                dec(*state, upper, q, d)
                for q, d in zip(xyz.split(2048), feat.split(2048), strict=True)
            ]
        ).numpy()
        wet = np.fromfile(root / "wet.bin", "<u4")
    return cfg, wet, values


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("case", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    cfg, wet, v = predict(a.checkpoint, a.case)
    from case_data import write_npz

    write_npz(
        a.out,
        format="ai-cfd-mac-centres-v1",
        grid_cells=cfg["grid_cells"],
        x_fastest_fluid_indices=wet,
        velocity_m_s=v[:, :3] * cfg["inlet_speed_m_s"],
        pressure_pa=cfg["outlet_pressure_pa"]
        + 0.5 * cfg["density_kg_m3"] * cfg["inlet_speed_m_s"] ** 2 * v[:, 3],
    )
