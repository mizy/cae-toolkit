#!/usr/bin/env python3
"""Compare identical compression decks through prepared CSR and native assembly."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np
import trimesh

from benchmark_ara_compression_geometry import check_tetrahedra
from benchmark_pla_lattice_compression import solve_native_platen_mesh, solve_platen_mesh
from benchmark_pla_lattice_transfer import DATASET, mesh_lattice
from native_solver import NATIVE_BIN


def compare_case(mesh, axis, modulus, repetitions):
    methods = {"prepared": solve_platen_mesh, "native": solve_native_platen_mesh}
    trials = []
    for i in range(repetitions):
        order = tuple(methods) if i % 2 == 0 else tuple(reversed(methods))
        fields = {name: {} for name in methods}
        pair = {name: methods[name](mesh, axis, modulus, displacement_output=fields[name]) for name in order}
        differences = {}
        for condition in ("sliding", "sticking"):
            old, new = (pair[name]["conditions"][condition] for name in ("prepared", "native"))
            u0, u1 = (fields[name][condition] for name in ("prepared", "native"))
            differences[condition] = {
                "relative_displacement_l2": float(np.linalg.norm(u1 - u0) / np.linalg.norm(u0)),
                "relative_upper_reaction": new["upper_reaction_n"] / old["upper_reaction_n"] - 1.,
                "relative_lower_reaction": new["lower_reaction_n"] / old["lower_reaction_n"] - 1.,
                "relative_strain_energy": new["strain_energy_j"] / old["strain_energy_j"] - 1.,
            }
        trials.append({"order": order, "timing_and_reactions": pair, "relative_differences": differences})
    walls = {name: median(trial["timing_and_reactions"][name]["wall_seconds"] for trial in trials)
             for name in methods}
    return {
        "nodes": len(mesh.nodes), "elements": len(mesh.elements),
        "mesh_sha256": sha256(mesh.nodes.tobytes() + mesh.elements.tobytes()).hexdigest(),
        "median_wall_seconds": walls, "native_speedup": walls["prepared"] / walls["native"],
        "trials": trials,
    }


def plot_wall_time(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = list(report["cases"])
    y = np.arange(len(cases))
    fig, ax = plt.subplots(figsize=(7.5, 3.5), layout="constrained")
    for method, label, shift, color in (
        ("prepared", "Python assembly and native CSR", -.18, "#8e5a4a"),
        ("native", "Native assembly and solve", .18, "#246a62"),
    ):
        values = [report["cases"][name]["median_wall_seconds"][method] for name in cases]
        bars = ax.barh(y + shift, values, height=.33, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f s", padding=4)
    maximum = max(t for case in report["cases"].values() for t in case["median_wall_seconds"].values())
    ax.set(xlim=(0., 1.17 * maximum), xlabel="Median wall time after volume meshing (s)",
           title="Same compression mesh and platen conditions")
    ax.set_yticks(y, cases)
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="x", alpha=.2)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    """@entry Compare two checked platen paths without changing the mesh or material."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--compression-benchmark", type=Path, required=True)
    parser.add_argument("--ara-reconstruction", type=Path, required=True, help="ARA geometry-benchmark.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=2)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("positive repetitions are required")
    compression = json.loads(args.compression_benchmark.read_text())
    reconstruction = json.loads(args.ara_reconstruction.read_text())
    digest = sha256(args.compression_benchmark.read_bytes()).hexdigest()
    if compression["dataset"] != DATASET or reconstruction["compression_benchmark_sha256"] != digest:
        raise ValueError("the compression and ARA geometry reports must refer to the same benchmark")
    report = {
        "dataset": DATASET, "compression_benchmark_sha256": digest,
        "native_binary_sha256": sha256(NATIVE_BIN.read_bytes()).hexdigest(),
        "timing_scope": "Preparation and both platen solves after volume meshing",
        "coupon_modulus_mpa": compression["coupon_modulus_mpa"], "cases": {},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "comparison.json"
    for name, refinement in (("Cubic", 1), ("BCC", 1), ("ARA", None)):
        geometry = compression["geometry"][name]
        if refinement is None:
            import pyvista as pv

            variant = reconstruction["variants"][0]
            path = Path(variant["surface"])
            if sha256(path.read_bytes()).hexdigest() != variant["surface_sha256"]:
                raise ValueError("the reconstructed ARA surface checksum differs from its audited value")
            saved = pv.read(path)
            shell = trimesh.Trimesh(vertices=saved.points, faces=saved.faces.reshape(-1, 4)[:, 1:], process=False)
            quality, mesh = check_tetrahedra(shell)
            if not quality.get("passed_t10_preflight"):
                raise ValueError("the reconstructed ARA deck failed T10 preflight")
        else:
            path = args.source_dir / f"EC {name}.stl"
            if sha256(path.read_bytes()).hexdigest() != geometry["source_sha256"]:
                raise ValueError(f"the {name} source STL checksum differs from its audited value")
            mesh, _ = mesh_lattice(path, geometry["signed_triangle_volume_mm3"], refinement=refinement)
        case = compare_case(mesh, geometry["axis"], compression["coupon_modulus_mpa"], args.repetitions)
        report["cases"][name] = case
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(name, case["elements"], case["median_wall_seconds"], case["native_speedup"], flush=True)
    plot_wall_time(report, args.output_dir / "comparison.png")
    print(output)


if __name__ == "__main__":
    main()
