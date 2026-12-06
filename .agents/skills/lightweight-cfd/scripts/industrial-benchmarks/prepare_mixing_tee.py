"""Extract measured OECD/NEA Vattenfall mixing-tee inputs and reference targets."""

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

REPORT_URL = (
    "https://www.oecd-nea.org/upload/docs/application/pdf/2021-03/csni-r2011-5.pdf"
)
ANL_URL = "https://publications.anl.gov/anlpubs/2011/08/70802.pdf"
MAIN_DIAMETER_M = 0.14
WATER = {
    "main": {
        "flow_m3_s": 0.009,
        "temperature_c": 19,
        "diameter_m": 0.14,
        "density_kg_m3": 998.5,
        "kinematic_viscosity_m2_s": 1.031e-6,
        "cp_j_kg_k": 4182.8,
    },
    "branch": {
        "flow_m3_s": 0.006,
        "temperature_c": 36,
        "diameter_m": 0.10,
        "density_kg_m3": 993.7,
        "kinematic_viscosity_m2_s": 7.108e-7,
        "cp_j_kg_k": 4178.0,
    },
}
# Center y of clearly identifiable measured circles in the unscaled embedded images.
# pdfimages -f 48 -l 52 -png csni-r2011-5.pdf plot
# Each calibration records (top pixel, bottom pixel, top value, bottom value).
THERMOCOUPLE_PLOTS = {
    30: (48, 0, "mean", (8, 488, 0.75, 0.35), {2: 194, 4: 275, 8: 340, 20: 401}),
    31: (49, 90, "mean", (7, 487, 0.50, 0.05), {2: 424, 4: 142, 10: 75}),
    32: (
        49,
        180,
        "mean",
        (8, 488, 0.50, -0.10),
        {2: 404, 4: 346, 6: 203, 8: 176, 10: 150},
    ),
    33: (50, 270, "mean", (7, 487, 0.50, 0.05), {2: 444, 4: 196, 6: 128, 10: 106}),
    34: (51, 0, "rms", (9, 489, 0.16, 0.0), {2: 53, 4: 194, 6: 273, 8: 322}),
    35: (51, 90, "rms", (10, 490, 0.25, 0.0), {2: 193, 4: 150, 8: 349, 10: 374}),
    36: (
        52,
        180,
        "rms",
        (10, 490, 0.20, -0.05),
        {2: 388, 4: 169, 6: 147, 8: 221, 10: 260, 15: 317, 20: 340},
    ),
    37: (52, 270, "rms", (10, 490, 0.25, 0.0), {2: 211, 10: 358}),
}
# pdfimages -f 40 -l 42 -png csni-r2011-5.pdf piv
PIV_PLOTS = {
    13: (
        1.6,
        "y",
        "mean_u",
        (65, 685, 7, 487, 1.6, 0),
        [(135, 84), (249, 165), (378, 268), (508, 143), (605, 80)],
    ),
    14: (
        4.6,
        "y",
        "mean_u",
        (66, 686, 8, 488, 1.4, 0),
        [(160, 101), (253, 105), (379, 115), (503, 107), (582, 100)],
    ),
    15: (
        1.6,
        "z",
        "mean_u",
        (80, 700, 8, 488, 1.5, -0.5),
        [(200, 37), (332, 77), (398, 200), (498, 322), (614, 300)],
    ),
    16: (
        4.6,
        "z",
        "mean_u",
        (63, 683, 7, 487, 1.4, 0),
        [(184, 72), (252, 84), (371, 122), (525, 146), (644, 164)],
    ),
    17: (
        1.6,
        "z",
        "mean_w",
        (92, 712, 4, 484, 0.10, -0.15),
        [(145, 185), (260, 207), (394, 85), (477, 179), (542, 360), (627, 361)],
    ),
    18: (
        1.6,
        "y",
        "rms_v",
        (87, 707, 7, 487, 0.35, -0.05),
        [
            (157, 271),
            (239, 158),
            (352, 60),
            (400, 52),
            (530, 129),
            (611, 263),
            (660, 336),
        ],
    ),
}
NUMBER = re.compile(r"^[+-]?\d\.\d{2}E[+-]\d{2}$")


def upstream_tables(report):
    # Keep Appendix row values exactly as printed, including repeated stations.
    text = subprocess.check_output(
        ["pdftotext", "-f", "84", "-l", "92", "-layout", str(report), "-"], text=True
    )
    groups = {}
    for section in re.split(
        r"(?:Main Pipe: InCo|Branch Pipe: InHo) \(Figure A[5-9]\)", text
    )[1:]:
        # Group name and expected column width from the public appendix order.
        if "U/Ubulk-ycl" in section:
            lines = section.splitlines()
            z_start = next(i for i, line in enumerate(lines) if "r/R-zcl" in line)
            y_start = next(i for i, line in enumerate(lines) if "r/R-ycl" in line)
            groups["main_zcl"] = numeric_rows(lines[z_start:y_start], 9)
            groups["main_ycl"] = numeric_rows(lines[y_start:], 9)
        elif "U/Ubulk" in section:
            splits = re.split(r"\b([XY]cl-(?:hot|cold))\b", section)
            for label, rows in zip(splits[1::2], splits[2::2]):
                groups[f"branch_{label.lower()}"] = numeric_rows(rows.splitlines(), 5)
    if len(groups) != 6 or any(not rows for rows in groups.values()):
        raise ValueError(
            "expected all six axial profile tables from OECD Appendix A5/A8"
        )
    return groups


def numeric_rows(lines, columns):
    fields = (line.split() for line in lines)
    return [
        row
        for row in fields
        if len(row) == columns and all(NUMBER.fullmatch(value) for value in row)
    ]


def write_upstream(path, profiles):
    columns = [
        "profile",
        "r_over_radius",
        "mean_axial_over_bulk",
        "rms_axial_over_centerline",
        "axial_skewness",
        "axial_flatness",
        "mean_transverse_over_centerline",
        "rms_transverse_over_centerline",
        "transverse_skewness",
        "transverse_flatness",
    ]
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for profile, rows in profiles.items():
            writer.writerows([profile, *row, *([""] * (9 - len(row)))] for row in rows)


def write_thermocouples(path):
    stations = {}
    radial_yz_m = {0: (0, 0.069), 90: (0.069, 0), 180: (0, -0.069), 270: (-0.069, 0)}
    for station in (2, 4, 6, 8, 10, 15, 20):
        for angle in radial_yz_m if station <= 10 else (0, 180):
            y, z = radial_yz_m[angle]
            stations[station, angle] = {
                "x_over_D": station,
                "azimuth_deg": angle,
                "x_m": round(station * MAIN_DIAMETER_M, 8),
                "y_m": y,
                "z_m": z,
                "mean_tstar_digitized": "",
                "rms_tstar_digitized": "",
                "mean_figure": "",
                "rms_figure": "",
                "peak_frequency_hz_approx": "",
            }
    for figure, (
        _page,
        angle,
        statistic,
        calibration,
        samples,
    ) in THERMOCOUPLE_PLOTS.items():
        top, bottom, high, low = calibration
        for station, y_px in samples.items():
            target = stations[station, angle]
            target[f"{statistic}_tstar_digitized"] = round(
                high + (low - high) * (y_px - top) / (bottom - top), 3
            )
            target[f"{statistic}_figure"] = figure
    for position in ((2, 270), (4, 90), (4, 270)):
        stations[position]["peak_frequency_hz_approx"] = 3.5
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=next(iter(stations.values())))
        writer.writeheader()
        writer.writerows(stations.values())


def write_piv(path):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "figure",
                "station_x_over_D",
                "sample_axis",
                "position_over_R_digitized",
                "quantity",
                "value_over_bulk_digitized",
            ]
        )
        for figure, (station, axis, quantity, calibration, pixels) in PIV_PLOTS.items():
            left, right, top, bottom, high, low = calibration
            for x_px, y_px in pixels:
                abscissa = -1 + 2 * (x_px - left) / (right - left)
                ordinate = high + (low - high) * (y_px - top) / (bottom - top)
                writer.writerow(
                    [
                        figure,
                        station,
                        axis,
                        round(abscissa, 3),
                        quantity,
                        round(ordinate, 3),
                    ]
                )


def hydraulic_checks():
    streams = {}
    capacity_w_k = []
    for name, fluid in WATER.items():
        speed = fluid["flow_m3_s"] / (math.pi * (fluid["diameter_m"] / 2) ** 2)
        streams[name] = {
            **fluid,
            "bulk_speed_m_s": speed,
            "reynolds": speed * fluid["diameter_m"] / fluid["kinematic_viscosity_m2_s"],
        }
        capacity_w_k.append(
            fluid["flow_m3_s"] * fluid["density_kg_m3"] * fluid["cp_j_kg_k"]
        )
    q_total = sum(fluid["flow_m3_s"] for fluid in WATER.values())
    hot_weight = capacity_w_k[1] / sum(capacity_w_k)
    return {
        "inlets": streams,
        "volume_balance_outlet_m3_s": q_total,
        "volume_balance_outlet_speed_m_s": q_total
        / (math.pi * (MAIN_DIAMETER_M / 2) ** 2),
        "ideal_adiabatic_complete_mix_tstar": hot_weight,
        "ideal_adiabatic_complete_mix_c": WATER["main"]["temperature_c"]
        + hot_weight * 17.0,
        "reported_asymptote_tstar_approx": 0.38,
        "mixed_temperature_reference_scope": "Calculated from the Annex A4 flow rates and inlet sensible-heat capacities. "
        "Report §5.5 separately quotes an approximate 0.38. Local thermocouple targets use the report figures.",
    }


# @entry
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "out",
        type=Path,
        help="case directory containing the OECD and Argonne PDFs in sources",
    )
    args = parser.parse_args()
    out = args.out
    sources = {"csni-r2011-5.pdf": REPORT_URL, "anl-ne-11-25.pdf": ANL_URL}
    profiles = upstream_tables(out / "sources" / "csni-r2011-5.pdf")
    write_upstream(out / "inlet-ldv.csv", profiles)
    write_thermocouples(out / "thermocouples.csv")
    write_piv(out / "downstream-piv.csv")
    manifest = {
        "status": "reference_and_boundary_checks_complete_solver_blocked",
        "sources": {
            filename: {
                "url": url,
                "sha256": hashlib.sha256(
                    (out / "sources" / filename).read_bytes()
                ).hexdigest(),
            }
            for filename, url in sources.items()
        },
        "argonne_mesh_record": "https://sigma.mcs.anl.gov/meshes/oecdnea-vattenfall-t-junction-benchmark/",
        "geometry": {
            "coordinates": "Annex A4.2: origin at centerline intersection, x downstream, positive z upward.",
            "source_dimensions": "NEA Annex A1 Fig. A3 and Table A1. Lip radius is unmeasured and below 0.2 mm.",
            "geometry_reconstruction": "Union of the two cylinder interiors, using a sharp lip approximation.",
            "main_cylinder": {
                "axis_xyz": [1, 0, 0],
                "radius_m": 0.07,
                "axial_bounds_m": [-0.42, 3.08],
            },
            "branch_cylinder": {
                "axis_xyz": [0, 0, 1],
                "radius_m": 0.05,
                "axial_bounds_m": [0, 0.31],
            },
            "ports": [
                {
                    "name": "main",
                    "kind": "inlet",
                    "center_xyz_m": [-0.42, 0, 0],
                    "outward_normal": [-1, 0, 0],
                },
                {
                    "name": "branch",
                    "kind": "inlet",
                    "center_xyz_m": [0, 0, 0.31],
                    "outward_normal": [0, 0, 1],
                },
                {
                    "name": "outlet",
                    "kind": "outlet",
                    "center_xyz_m": [3.08, 0, 0],
                    "outward_normal": [1, 0, 0],
                },
            ],
            "computational_truncation": "Start at experimentally tabulated inlet profiles (Table 4). "
            "3.08 m (22D) is a chosen outlet extension past the 20D temperature station, as in Argonne's Nek5000 domain. "
            "Validate outlet sensitivity before comparing the 20D station.",
        },
        "benchmarks": {
            "thermal": "19 C and 36 C inlets; 300 s thermocouple measurement; negligible external heat loss per Annex A1.",
            "velocity": {
                "experiment": "PIV isothermal per NEA §3.2.3. Match hydro comparisons to that protocol.",
                "stations_x_over_d": [1.6, 2.6, 3.6, 4.6],
                "line_directions": ["y", "z"],
                "transient_sample_hz": 60,
                "record_s": 12,
                "record_count": 2,
                "source": "NEA §3.4.2 and Figs. 13–18 for selected experiment markers in downstream-piv.csv. "
                "Raw downstream files were not acquired.",
                "digitization_uncertainty_nondimensional_estimate": 0.01,
            },
            "upstream_ldv": {
                "source": "NEA Annex A5/A8 upstream digital data on numbered pp. 84–89; see normalization in Annex A3.",
                "row_counts": {name: len(rows) for name, rows in profiles.items()},
                "notes": "2006 profiles, prior main-to-branch flow ratio 2.0. Report requires scaling from "
                "12 to 9 L/s for the cold main inlet. Use warm branch Ycl-hot and Xcl-hot for the thermal protocol. "
                "Original labels, signs, normalization and duplicate stations are preserved in inlet-ldv.csv.",
            },
            "thermocouples": {
                "source": "NEA §3.4 Table 5 and §5.5 figures 30–37; §5.6 gives the peak locations at ~3.5 Hz.",
                "normalized_temperature": "T*=(T-19 C)/17 K",
                "mean_uncertainty_c": 0.5,
                "rms_uncertainty_percent": 8,
                "bottom_rms_uncertainty_percent": 13,
                "digitization_uncertainty_tstar_estimate": 0.003,
                "notes": "Selected clearly identifiable experiment markers only. Blank means no value retained. "
                "The report gives a 13 ms nominal step response and ~30 Hz thermocouple frequency response.",
            },
        },
        "independent_checks": hydraulic_checks(),
        "native_solver_requirements": [
            "Independent inlets on orthogonal faces with measured velocity profiles and per-port scalar temperatures.",
            "Coexistence of LES momentum, thermal advection/diffusion, and a validated thermal subgrid flux model.",
            "Resolve near-wall thermocouple positions, collect probe time series and compare statistically converged mean, RMS and spectra.",
        ],
        "solver_qois": None,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
