#!/usr/bin/env python3
"""Compare two native builds on identical saved lattice meshes and load vectors."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np

from benchmark_print import measure_native
from native_solver import NATIVE_BIN


def compare_deck(deck, binaries, output, repetitions):
    mesh = deck / "lattice-t10.msh"
    conditions_file = deck / "t10-conditions.json"
    conditions = json.loads(conditions_file.read_bytes())
    force = np.asarray(conditions["nodal"]["load_vector"])
    results, differences = [], []
    for repetition in range(repetitions):
        pair, displacements = {}, {}
        order = tuple(binaries) if repetition % 2 == 0 else tuple(reversed(binaries))
        for name in order:
            sample, displacement = measure_native(f"{repetition + 1}-{name}", binaries[name], "cpu",
                                                  mesh, output, conditions, 1)
            if displacement is None:
                raise RuntimeError(f"{deck.name}, {name}: {sample['error']}")
            pair[name] = sample
            displacements[name] = displacement
        prior, current = displacements["before"], displacements["current"]
        prior_work, current_work = force @ prior, force @ current
        if prior_work <= 0. or current_work <= 0. or not np.isfinite(current_work + prior_work):
            raise ValueError("both saved-mesh solves must have finite positive load work")
        differences.append({
            "relative_displacement_l2_change": float(np.linalg.norm(current - prior) / np.linalg.norm(prior)),
            "relative_load_work_change": float(current_work / prior_work - 1.),
        })
        results.append(pair)
    return {
        "mesh_sha256": sha256(mesh.read_bytes()).hexdigest(),
        "conditions_sha256": sha256(conditions_file.read_bytes()).hexdigest(),
        "pairs": results, "differences": differences,
        "median_wall_seconds": {name: median(pair[name]["seconds"]["wall"] for pair in results)
                                for name in binaries},
        "median_factor_and_solve_seconds": {
            name: median(pair[name]["seconds"]["linear_solve"] for pair in results) for name in binaries
        },
    }


def main():
    """@entry Replay full CPU solves with the same decks, alternating build order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--deck", required=True, action="append", type=Path,
                        help="directory with lattice-t10.msh and t10-conditions.json")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--repetitions", type=int, default=2)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("positive repetitions are required")
    binaries = {"before": args.before.resolve(), "current": NATIVE_BIN}
    report = {"binary_sha256": {name: sha256(path.read_bytes()).hexdigest() for name, path in binaries.items()},
              "decks": {}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "comparison.json"
    for deck in args.deck:
        name = f"{deck.parent.name}-{deck.name}"
        output = args.output_dir / name
        output.mkdir(exist_ok=True)
        report["decks"][name] = compare_deck(deck, binaries, output, args.repetitions)
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(name, report["decks"][name]["median_wall_seconds"], flush=True)
    print(report_path)


if __name__ == "__main__":
    main()
