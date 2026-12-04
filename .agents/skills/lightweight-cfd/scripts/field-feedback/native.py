"""@entry Run the independent PyTorch predictor and the native MAC steady monitor with cold recovery."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

ai = Path(__file__).resolve().parents[3] / "ai-cfd-solver"
sys.path.insert(0, str(ai / "scripts/mac"))
from predict import predict


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("case", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--checkpoint", type=Path, default=ai / "assets/mac-steady-v1/trained.pt"
    )
    p.add_argument("--cold", action="store_true")
    p.add_argument("--policy", default="-")
    args = p.parse_args()
    torch.set_num_threads(1)
    cfg = json.loads(args.case.read_text())
    if (
        cfg.get("span") != "full"
        or cfg.get("inlet") != "uniform"
        or cfg.get("geometry", {}).get("type") != "voxel_body"
        or cfg.get("thermal")
        or cfg.get("cell_edges_m")
    ):
        raise ValueError(
            "Native bridge expects a full isothermal uniform-inlet Cartesian voxel case"
        )
    cfg.setdefault("grid_cells", [96, 40, 8])
    cfg.setdefault("outlet_pressure_pa", 0)
    cfg.setdefault("density_kg_m3", 1)
    cfg["max_fractional_volume_imbalance_per_step"] = min(
        cfg.get("max_fractional_volume_imbalance_per_step", float("inf")),
        cfg["time_step_s"] * 0.0005,
    )
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        case = root / "case.json"
        case.write_text(json.dumps(cfg))

        def solve(seed):
            return json.loads(
                subprocess.check_output(
                    [str(args.binary.resolve()), str(case), str(seed), args.policy],
                    text=True,
                )
            )

        if args.cold:
            result = solve("-")
        else:
            try:
                _, wet, values = predict(args.checkpoint, case)
                wet.astype("<u4").tofile(root / "wet.bin")
                values.astype("<f4").tofile(root / "volume.f32")
                subprocess.run(
                    [
                        "node",
                        str(ai / "scripts/mac/inputs.mjs"),
                        str(case),
                        td,
                        "--pack",
                    ],
                    check=True,
                )
                result = solve(root / "seed.f32")
                if result["status"] != "settled":
                    raise ValueError(result["status"])
                result["fallback"] = False
            except (
                ValueError,
                RuntimeError,
                OSError,
                subprocess.SubprocessError,
            ) as err:
                result = solve("-")
                result.update(fallback=True, rejected_reason=str(err))
            if args.checkpoint.exists():
                result["checkpoint_sha256"] = hashlib.sha256(
                    args.checkpoint.read_bytes()
                ).hexdigest()
        result.update(case=cfg, total_ms=(time.perf_counter() - start) * 1000)
        args.out.write_text(json.dumps(result, indent=2))
        if result["status"] != "settled":
            raise SystemExit("native steady solve: " + result["status"])


if __name__ == "__main__":
    main()
