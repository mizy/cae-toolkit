#!/usr/bin/env python3
"""Extract the Saber et al. compression replicates and material table."""
from __future__ import annotations

import argparse
import hashlib
import json
from math import isfinite
from pathlib import Path

SOURCE = "https://doi.org/10.17632/v7p6y654ft.4"


def workbook_rows(path):
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        return list(workbook.active.values)
    finally:
        workbook.close()


def finite_number(value):
    return type(value) in (int, float) and isfinite(value)


def read_curve(path):
    heading, *rows = workbook_rows(path)
    if heading != ("Displacement (mm)", "Force (kN)"):
        raise ValueError(f"unexpected compression headings in {path.name}")
    if not all(finite_number(value) for row in rows for value in row):
        raise ValueError(f"non-numeric compression data in {path.name}")
    displacement, force = zip(*rows, strict=True)
    return {"id": path.stem, "crosshead_mm": displacement, "force_n": [1000 * value for value in force],
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def read_material(path):
    heading, *rows = workbook_rows(path)
    if heading[:3] != ("Experiment Number", "Density (g/cm³)", "Young's modulus (MPa)"):
        raise ValueError(f"unexpected material headings in {path.name}")
    ids = {f"{orientation}-{replicate}" for orientation in ("H", "V") for replicate in range(1, 4)}
    material = {name: {"young_modulus_mpa": modulus, "density_g_per_cm3": density}
                for name, density, modulus, *_ in rows if name in ids}
    if material.keys() != ids or any(not finite_number(v) or v <= 0 for row in material.values() for v in row.values()):
        raise ValueError(f"unexpected material replicates in {path.name}")
    return {"replicates": material, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    """@entry Prepare the original six force–crosshead curves in N and mm."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tubes = {shape: [read_curve(args.source_dir / f"{shape}-{i}.xlsx") for i in range(1, 4)]
             for shape in ("STWC", "N-SCMC")}
    material = read_material(args.source_dir / "Mechanical_Properties.xlsx")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"source": SOURCE, "material": material, "compression": tubes},
                                      allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
