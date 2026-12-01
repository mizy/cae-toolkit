#!/usr/bin/env python3
"""Extract the 17 PLA loading traces drawn in Figure 12a of McCann et al."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pdfplumber


SOURCE = "https://doi.org/10.3390/app14177673"
# Experimental peak loads (kN), Table 8, in EHS01–EHS17 order.
PEAKS = (26.59, 17.88, 16.23, 16.08, 29.68, 8.76, 8.22, 4.10, 7.50,
         15.77, 44.39, 4.87, 20.73, 31.34, 3.70, 17.23, 24.72)
# Table 8 numerical columns, in specimen order. The vector-text layer of
# that page overlaps the table with a second copy and the surrounding prose.
ABS_PEAKS = (1.53, 3.30, 7.15, 0.65, 5.44, 1.80, 5.66)
CRITICAL_STRESS_MPA = (51.8, 50.0, 50.5, 49.5, 50.8, 23.7, 20.9, 14.4, 31.0, 44.2,
                       83.6, 21.0, 42.0, 50.9, 14.9, 32.1, 37.9, 9.44, 13.01, 20.31,
                       6.48, 13.33, 8.60, 16.84)
ULTIMATE_STRESS_MPA = (36.0, 37.3, 33.7, 34.0, 41.1, 25.4, 17.9, 12.9, 28.3, 42.3,
                       64.2, 18.1, 39.0, 49.1, 12.8, 28.1, 34.4, 5.28, 12.18, 17.13,
                       2.13, 8.74, 6.79, 11.00)
DESIGN_RESISTANCE_KN = (21.84, 13.75, 13.94, 13.50, 21.00, 5.34, 6.44, 3.33, 5.12,
                        9.68, 28.35, 3.81, 13.25, 18.69, 3.12, 12.23, 16.44, 1.89,
                        2.29, 5.06, 1.49, 5.35, 1.61, 5.35)


def extract_section_dimensions(page):
    sections = {}
    for line in page.extract_text().splitlines():
        name, _, body = line.partition(" ")
        if not name.startswith("EHS"):
            continue
        label, batch, nominal_major, nominal_minor, nominal_thickness = name.split("-")
        major, minor, _, _, thickness, _, variation, perimeter, area = map(float, body.split())
        sections[label] = {"batch": batch, "nominal_mm": list(map(float, (nominal_major, nominal_minor, nominal_thickness))),
                           "measured_mm": [major, minor, thickness], "wall_thickness_cov_percent": variation,
                           "midline_perimeter_mm": perimeter, "table_area_mm2": area}
    if set(sections) != {f"EHS{i:02d}" for i in range(1, 25)}:
        raise ValueError("the measured geometry table does not contain the expected 24 specimens")
    return sections


def design_references(geometry):
    rows = {}
    values = zip(PEAKS + ABS_PEAKS, CRITICAL_STRESS_MPA, ULTIMATE_STRESS_MPA, DESIGN_RESISTANCE_KN, strict=True)
    for i, (peak, critical, ultimate, design) in enumerate(values, start=1):
        name = f"EHS{i:02d}"
        rows[name] = {**geometry[name], "published_peak_n": peak * 1000,
                      "published_critical_stress_mpa": critical, "published_ultimate_stress_mpa": ultimate,
                      "published_design_load_n": design * 1000}
    return rows


def extract_plot(page):
    # The all-specimens panel is the upper-left axis in the four-panel figure.
    vertical = [line for line in page.lines if line["x0"] < 150 and line["height"] > 110]
    y_axis = min(vertical, key=lambda line: line["top"])
    origin_x, origin_y = y_axis["x0"], y_axis["bottom"]
    x_axis, = [line for line in page.lines if abs(line["x0"] - origin_x) < .01
               and abs(line["bottom"] - origin_y) < .01 and line["width"] > 150]
    curves = []
    for item in page.curves:
        if len(item["pts"]) <= 50 or abs(item["x0"] - origin_x) > .3 or abs(item["bottom"] - origin_y) > .01:
            continue
        travel = [(x - origin_x) * 8 / x_axis["width"] for x, _ in item["pts"]]
        force = [(origin_y - y) * 50000 / y_axis["height"] for _, y in item["pts"]]
        curves.append({"platen_displacement_mm": travel, "force_n": force, "plot_peak_n": max(force)})
    if len(curves) != len(PEAKS):
        raise ValueError("the all-specimens panel did not expose 17 independent vector curves")
    targets = sorted((1000 * peak, f"EHS{i:02d}") for i, peak in enumerate(PEAKS, start=1))
    result = {}
    for curve, (peak, name) in zip(sorted(curves, key=lambda row: row["plot_peak_n"]), targets, strict=True):
        if abs(curve["plot_peak_n"] - peak) > 50:
            raise ValueError(f"vector peak for {name} did not match Table 8 within 50 N")
        result[name] = {**curve, "published_peak_n": peak}
    return result


def extract_strain_plot(page):
    axes = sorted((line for line in page.lines if line["height"] > 110), key=lambda line: line["top"])
    colors = {(1.000, 0.000, 0.000): "A", (1.000, 0.753, 0.000): "B",
              (0.573, 0.816, 0.314): "C", (0.000, 0.690, 0.941): "D"}
    specs = (("EHS10", .015, 50), ("EHS01", .020, 40), ("EHS16", .010, 35))
    result = {}
    for y_axis, (name, max_strain, max_stress) in zip(axes, specs, strict=True):
        origin_x, origin_y = y_axis["x0"], y_axis["bottom"]
        x_axis, = [line for line in page.lines if abs(line["x0"] - origin_x) < .01
                   and abs(line["bottom"] - origin_y) < .01 and line["width"] > 150]
        gauges = {}
        for row in page.curves:
            if len(row["pts"]) <= 50 or abs(row["x0"] - origin_x) > .3 or abs(row["bottom"] - origin_y) > .4:
                continue
            label = colors[tuple(round(value, 3) for value in row["stroking_color"])]
            gauges[label] = {"strain": [(x - origin_x) * max_strain / x_axis["width"] for x, _ in row["pts"]],
                             "stress_mpa": [(origin_y-y) * max_stress / y_axis["height"] for _, y in row["pts"]]}
        if gauges.keys() != set("ABCD"):
            raise ValueError(f"Figure 16 did not expose four strain-gauge traces for {name}")
        result[name] = gauges
    return result


def main():
    """@entry Archive plot-derived force and platen displacement with the specimen dimensions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--design-output", type=Path, help="Also archive the 24 Table 7 and 8 design rows")
    args = parser.parse_args()
    with pdfplumber.open(args.pdf) as pdf:
        geometry = extract_section_dimensions(pdf.pages[12])
        curves = extract_plot(pdf.pages[14])
        strain_curves = extract_strain_plot(pdf.pages[17])
    cases = {name: {**section, **curves[name]} for name, section in geometry.items() if name in curves}
    result = {"source": SOURCE, "figure": "12a", "geometry_table": 7, "peak_table": 8,
              "pdf_sha256": hashlib.sha256(args.pdf.read_bytes()).hexdigest(), "cases": cases,
              "strain_figure": 16, "strain_curves": strain_curves}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.output)
    if args.design_output is not None:
        design = {"source": SOURCE, "geometry_table": 7, "design_table": 8,
                  "pdf_sha256": result["pdf_sha256"], "cases": design_references(geometry)}
        args.design_output.parent.mkdir(parents=True, exist_ok=True)
        args.design_output.write_text(json.dumps(design, indent=2, allow_nan=False) + "\n")
        print(args.design_output)


if __name__ == "__main__":
    main()
