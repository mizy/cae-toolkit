"""@entry Run the production VOF solver against SPHERIC Test 02 at matched time steps."""

import argparse
import json
import subprocess
from pathlib import Path

from compare_marin import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path, help="release lightweight-cfd executable")
    parser.add_argument("reference_xls", type=Path, help="official Test 02 workbook")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    sample = Path(__file__).resolve().parents[2] / "web/samples/vof-dam.json"
    base = json.loads(sample.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    solver = args.solver.resolve()
    runs = []
    trials = [
        ([48, 16, 16], "muscl_minmod"),
        ([96, 32, 32], "muscl_minmod"),
        ([120, 40, 40], "muscl_minmod"),
        ([96, 32, 32], "upwind"),
    ]
    for grid, scheme in trials:
        stem = f"{grid[0]}-{scheme}"
        case = args.output / f"{stem}-case.json"
        case.write_text(json.dumps(dict(base, grid=grid, dt_s=0.0008, momentum_scheme=scheme), indent=2) + "\n")
        report = subprocess.check_output([solver, "--case", case, "--steps", "1250", "--json"])
        path = args.output / f"{stem}.json"
        path.write_bytes(report)
        runs.append(path)
        print(f"Completed {stem}", flush=True)

    summary, figure = compare(args.reference_xls, runs, 1.0)
    (args.output / "marin-comparison.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    figure.savefig(args.output / "marin-comparison.png", dpi=145)


if __name__ == "__main__":
    main()
