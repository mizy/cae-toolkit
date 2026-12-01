#!/usr/bin/env python3
"""Freeze a geometry-only split and read the forty published compression tests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from prepare_pla_compression_data import SOURCE, finite_number, read_curve, workbook_rows


IDS = tuple(f"{i:02d}" for i in range(1, 41))
GEOMETRY_FIELDS = ("D (mm)", "W", "N", "A (mm)")
# Dimension ranges from the data descriptor's design space, in field order.
LOWER = np.array([10.0, 2.0, 7.0, 0.5])
UPPER = np.array([20.0, 6.0, 11.0, 1.5])
CALIBRATION_COUNT = 10


def select_calibration(geometry):
    """Start at the design center, then maximize the nearest selected distance."""
    features = (np.array([geometry[name] for name in IDS]) - LOWER) / (UPPER - LOWER)
    center = np.argmin(np.linalg.norm(features - 0.5, axis=1))
    nearest = np.full(len(IDS), np.inf)
    chosen = []
    for _ in range(CALIBRATION_COUNT):
        point = center if not chosen else np.argmax(nearest)
        chosen.append(point)
        nearest = np.minimum(nearest, np.linalg.norm(features - features[point], axis=1))
        nearest[chosen] = -np.inf
    return [IDS[index] for index in chosen]


def main():
    """@entry Prepare the Saber et al. raw data and a force-blind split."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True, help="directory containing the numbered workbooks")
    parser.add_argument("--tables-dir", type=Path, required=True, help="directory containing the two summary workbooks")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    heading, *rows = workbook_rows(args.tables_dir / "Geometric_Parameters.xlsx")
    if heading != ("Experiment Number", *GEOMETRY_FIELDS):
        raise ValueError("unexpected geometry workbook headings")
    designs = {name: dimensions for name, *dimensions in rows if name in IDS}
    if designs.keys() != set(IDS) or any(not all(map(finite_number, row)) for row in designs.values()):
        raise ValueError("the geometry workbook must contain every numbered design")
    calibration = select_calibration(designs)
    heading, *rows = workbook_rows(args.tables_dir / "Mass_and_Crash_Indicators.xlsx")
    if heading[:2] != ("Experiment Number", "m (g)"):
        raise ValueError("unexpected mass workbook headings")
    masses = {name: mass for name, mass, *_ in rows if name in IDS}
    if masses.keys() != set(IDS) or any(not finite_number(mass) or mass <= 0 for mass in masses.values()):
        raise ValueError("the mass workbook must contain every numbered design")
    cases = {name: {"dimensions": dict(zip(GEOMETRY_FIELDS, designs[name], strict=True)),
                    "split": "calibration" if name in calibration else "holdout",
                    "printed_mass_g": masses[name], "curve": read_curve(args.source_dir / f"{name}.xlsx")}
             for name in IDS}
    record = {"source": SOURCE, "split_rule": "geometry-only greedy maximin from the nominal design center",
              "calibration_sequence": calibration, "cases": cases}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print("calibration:", ", ".join(calibration))


if __name__ == "__main__":
    main()
