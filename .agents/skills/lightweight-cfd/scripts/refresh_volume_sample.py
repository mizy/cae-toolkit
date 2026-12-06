"""@entry Generate a matched native volume snapshot and total drag/lift histories for the selected case."""

import argparse
import base64
import csv
import gzip
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("--refined", action="store_true")
    parser.add_argument(
        "--case", type=Path, help="use an existing case instead of the tapered STL"
    )
    parser.add_argument("--stem", help="sample name for the saved field and history")
    parser.add_argument("--steps", type=int, help="accepted physical steps")
    args = parser.parse_args()
    samples = Path(__file__).resolve().parents[1] / "web" / "samples"
    spacing, steps = (5, 384) if args.refined else (10, 192)
    stem = "tapered-refined" if args.refined else "tapered-preview"
    cmd = [
        str(args.solver.resolve()),
        "--stl",
        str(samples / "tapered-block-mm.stl"),
        "--scale-to-m",
        ".001",
        "--steps",
        str(steps),
    ]
    if args.case:
        if not args.stem or not args.steps:
            parser.error("--case requires --stem and --steps")
        stem, steps = args.stem, args.steps
        cmd = [
            str(args.solver.resolve()),
            "--case",
            str(args.case),
            "--steps",
            str(steps),
        ]
    rect = bool(args.case and json.loads(args.case.read_text()).get("cell_edges_m"))
    vti = subprocess.check_output([*cmd, "--vtr" if rect else "--vti"])
    manifest = ET.fromstring(vti).find('.//DataArray[@Name="manifest_utf8"]')
    meta = json.loads(base64.b64decode(manifest.text)[4:])
    if meta["step"] != steps or (
        not args.case and abs(meta["spacing_m"][0] * 1000 - spacing) > 1e-5
    ):
        raise ValueError("selected native binary does not match requested lattice")
    rows = list(csv.DictReader(subprocess.check_output(cmd, text=True).splitlines()))
    if [int(r["step"]) for r in rows] != list(range(1, steps + 1)):
        raise ValueError("incomplete drag history")
    span = (
        meta["cell_edges_m"][2][-1]
        if rect
        else meta["grid_cells"][2] * meta["spacing_m"][2]
    )
    data = {
        "solver_revision": meta["solver_revision"],
        "steps": steps,
        "run": meta["run"],
        "accepted_batches_fnv1a64": meta["accepted_batches_fnv1a64"],
        "lift_n": [float(r["lift_N_per_m"]) * span for r in rows],
        "drag_n": [float(r["drag_N_per_m"]) * span for r in rows],
    }
    (samples / f"{stem}-drag.json").write_text(
        json.dumps(data, separators=(",", ":")) + "\n"
    )
    (samples / (stem + (".vtr.gz" if rect else ".vti.gz"))).write_bytes(
        gzip.compress(vti, compresslevel=6, mtime=0)
    )


if __name__ == "__main__":
    main()
