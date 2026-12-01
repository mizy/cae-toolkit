#!/usr/bin/env python3
"""Test whether independent tensile and compression coupons transfer to PLA flexure."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator, PPoly
from scipy.optimize import brentq

from benchmark_pla_flexure import SOURCE, SPAN_MM, THICKNESS_MM, WIDTH_MM
from benchmark_pla_flexure_path import digitize_stress_envelope


TENSILE_PEAK_STRAINS = (.015, .019, .022)  # Table 3 minimum, reported mean, maximum.
COMPRESSION_YIELD_STRAINS = {"prism": .031, "cylinder": .040}  # Table 6 means, L=4a or 4D.
_POINTS, _WEIGHTS = np.polynomial.legendre.leggauss(40)
_POINTS = (_POINTS + 1) / 2
_WEIGHTS = _WEIGHTS / 2


def _raster_record(figure, shape, axes, limits, stations, radius):
    with Image.open(figure) as image:
        pixels = np.asarray(image.convert("L"))
    if pixels.shape != shape:
        raise ValueError(f"expected the native publisher raster for {figure.name}")
    dark = pixels < 100
    left, right, top, bottom = map(int, axes)
    dark[:top] = dark[bottom + 1:] = False
    dark[:, :left] = dark[:, right + 1:] = False
    if shape == (1920, 2622):
        # Image and drawing appear below the tensile curves.
        dark[980:, 970:] = dark[623:, 1825:] = False
    envelope, sensitivity = digitize_stress_envelope(dark, axes, limits, stations, radius)
    return envelope, {
        "raster_sha256": sha256(figure.read_bytes()).hexdigest(), "axes_px_left_right_top_bottom": axes,
        "max_pixel_window_sensitivity_mpa": sensitivity,
    }


def _curve_record(stations, limits, metadata):
    return {**metadata, "strain": stations.tolist(), "lower_mpa": limits[:, 0].tolist(),
            "upper_mpa": limits[:, 1].tolist()}


def tension_curves(figure):
    stations = np.linspace(.001, .022, 85)
    limits, metadata = _raster_record(figure, (1920, 2622), (246., 2527.5, 170.5, 1649.5),
                                     (.03, 35.), stations, 18)
    if abs(limits[:, 1].max() - 31.55) > .5:
        raise ValueError("tensile raster does not match Table 3 maximum strength")
    return _curve_record(np.r_[0., stations], np.vstack((np.zeros(2), limits)), {
        **metadata, "source_figure": "12", "table_3_peak_strains": TENSILE_PEAK_STRAINS,
        "upper_raster_peak_mpa": float(limits[:, 1].max()),
    })


def compression_curves(figure, geometry):
    panels = {"prism": ("16c", (177.5, 1796.5, 1704., 2661.5)),
              "cylinder": ("16d", (2023.5, 3644.5, 1697.5, 2672.))}
    panel, axes = panels[geometry]
    raw_strain = np.linspace(.004, .052, 97)
    envelope, metadata = _raster_record(figure, (2978, 3715), axes, (.3, 60.), raw_strain, 11)
    fit = np.linspace(8., 18., 21)
    corrected = np.linspace(0., COMPRESSION_YIELD_STRAINS[geometry], 101)
    responses, offsets, moduli = [], [], []
    for curve in envelope.T:
        force, idx = np.unique(np.maximum.accumulate(curve), return_index=True)
        slope, offset = np.polyfit(fit, np.interp(fit, force, raw_strain[idx]), 1)
        moved = raw_strain - offset
        if slope <= 0 or corrected[-1] > moved[-1]:
            raise ValueError("compression raster cannot cover the toe-corrected yield interval")
        response = np.interp(corrected, moved, curve)
        response[corrected < 8 * slope] = corrected[corrected < 8 * slope] / slope
        responses.append(np.maximum.accumulate(response))
        offsets.append(float(offset))
        moduli.append(float(1 / slope))
    return _curve_record(corrected, np.sort(np.column_stack(responses), axis=1), {
        **metadata, "source_figure": panel, "toe_fit_stress_range_mpa": [8., 18.],
        "toe_offsets_strain": offsets, "toe_fit_modulus_mpa": moduli,
        "table_6_mean_compressive_yield_strain": COMPRESSION_YIELD_STRAINS[geometry],
    })


@dataclass
class CouponCurve:
    """Positive engineering stress versus strain on one side of a beam section."""
    strain: np.ndarray
    stress: np.ndarray

    def __post_init__(self):
        x = np.asarray(self.strain, dtype=float)
        s = np.asarray(self.stress, dtype=float)
        if (x.ndim != 1 or len(x) < 2 or s.shape != x.shape or not np.isfinite(x).all()
                or not np.isfinite(s).all() or x[0] != 0 or s[0] != 0 or np.any(np.diff(x) <= 0)
                or np.any(np.diff(s) < 0) or s[1] <= 0):
            raise ValueError("coupon law requires a positive monotone stress curve from the origin")
        slope = np.diff(s) / np.diff(x)
        self.area = PPoly(np.vstack((slope, s[:-1])), x).antiderivative()
        self.first_moment = PPoly(np.vstack((slope, s[:-1] + x[:-1] * slope, x[:-1] * s[:-1])), x).antiderivative()
        self.maximum_strain = float(x[-1])


def _law(record, edge):
    strain = np.asarray(record["strain"])
    low, high = np.asarray(record["lower_mpa"]), np.asarray(record["upper_mpa"])
    stress = {"lower": low, "middle": .5 * (low + high), "upper": high}[edge]
    return CouponCurve(strain, np.maximum.accumulate(stress))


def section_path(tension, compression, tensile_limit, *, thickness, width, samples=101):
    """Zero axial resultant and nominal moment of a plane-strain-profile section."""
    tensile_limit = min(tensile_limit, tension.maximum_strain)
    compression_limit = compression.maximum_strain
    limiting_side = "tensile peak strain"
    capacity = compression.area(compression_limit)
    if tension.area(tensile_limit) > capacity:
        tensile_limit = brentq(lambda strain: tension.area(strain) - capacity, 0., tensile_limit)
        limiting_side = "compressive yield strain"
    tensile = np.linspace(0., tensile_limit, samples)
    # Insert the independent markers so their loads need no interpolation near the limit.
    tensile = np.unique(np.r_[tensile, [e for e in TENSILE_PEAK_STRAINS if e < tensile_limit]])
    compressive = np.zeros_like(tensile)
    for i, value in enumerate(tensile[1:], start=1):
        target = tension.area(value)
        if target >= capacity:
            compressive[i] = compression_limit
        else:
            compressive[i] = brentq(lambda strain: compression.area(strain) - target, 0., compression_limit, xtol=1e-14)
    curvature = (tensile + compressive) / thickness
    moment = np.zeros_like(curvature)
    moment[1:] = width * (tension.first_moment(tensile[1:]) + compression.first_moment(compressive[1:])) / curvature[1:]**2
    residual = width * (tension.area(tensile[1:]) - compression.area(compressive[1:])) / curvature[1:]
    return {"tensile_strain": tensile, "compressive_strain": compressive, "curvature_per_mm": curvature,
            "moment_nmm": moment, "limit": limiting_side, "max_axial_residual_n": float(np.max(np.abs(residual)))}


def bend_section(section, radius_mm):
    """Integrate the exact elastica kinematics with this section's moment law."""
    moments, curvature = section["moment_nmm"], section["curvature_per_mm"]
    potential = PchipInterpolator(moments, curvature).antiderivative()
    energies = potential(moments) - potential(0.)
    from_energy = PchipInterpolator(np.sqrt(energies), curvature)
    offset = radius_mm + THICKNESS_MM / 2
    result = [{"travel_mm": 0., "load_n": 0., "tensile_strain": 0., "compressive_strain": 0.}]
    for i, energy in enumerate(energies[1:], start=1):
        def geometry(phi):
            difference = phi * _POINTS**2
            theta = phi - difference
            kappa = from_energy(np.sqrt(energy * np.sin(difference) / np.sin(phi)))
            weight = _WEIGHTS * 2 * phi * _POINTS / kappa
            return float(weight @ np.cos(theta)), float(weight @ np.sin(theta))

        def balance(phi):
            x, _ = geometry(phi)
            return x - (SPAN_MM / 2 - offset * np.sin(phi))

        phi = brentq(balance, 1e-10, np.pi / 2 - 1e-9)
        _, y = geometry(phi)
        normal = energy / np.sin(phi)
        result.append({"travel_mm": float(y + offset * (1 - np.cos(phi))), "load_n": float(2 * normal * np.cos(phi)),
                       "tensile_strain": float(section["tensile_strain"][i]),
                       "compressive_strain": float(section["compressive_strain"][i])})
    return result


def run_cases(coupons, experiment):
    results = []
    for geometry in ("prism", "cylinder"):
        for tension_edge, compression_edge in (("middle", "middle"), ("lower", "lower"), ("upper", "upper"),
                                                ("lower", "upper"), ("upper", "lower")):
            tensile = _law(coupons["tension"], tension_edge)
            compressive = _law(coupons[geometry], compression_edge)
            section = section_path(tensile, compressive, TENSILE_PEAK_STRAINS[-1],
                                   thickness=THICKNESS_MM, width=WIDTH_MM)
            for radius in ((0., 2.5, 5.) if tension_edge == compression_edge == "middle" else (2.5,)):
                path = bend_section(section, radius)
                markers = []
                for row in path[1:]:
                    if row["tensile_strain"] not in TENSILE_PEAK_STRAINS and row is not path[-1]:
                        continue
                    travel = row["travel_mm"]
                    if experiment["travel_mm"][0] <= travel <= experiment["travel_mm"][-1]:
                        lo = np.interp(travel, experiment["travel_mm"], experiment["lower_force_n"])
                        hi = np.interp(travel, experiment["travel_mm"], experiment["upper_force_n"])
                        markers.append({**row, "measured_envelope_n": [float(lo), float(hi)]})
                results.append({
                    "compression_coupon": geometry, "tension_curve": tension_edge, "compression_curve": compression_edge,
                    "support_radius_mm": radius, "terminating_material_marker": section["limit"],
                    "axial_resultant_error_n": section["max_axial_residual_n"], "path": path, "markers": markers,
                })
    return results


def summarize(results, experiment):
    early = []
    final_markers = []
    for case in results:
        path = case["path"]
        if path[-1]["travel_mm"] >= 1.:
            early.append(float(np.interp(1., [row["travel_mm"] for row in path], [row["load_n"] for row in path])))
        final = next((marker for marker in case["markers"] if marker["tensile_strain"] == TENSILE_PEAK_STRAINS[-1]), None)
        if final is not None:
            final_markers.append(final)
    return {
        "at_1_mm": {
            "predicted_load_range_n": [min(early), max(early)] if early else None,
            "measured_envelope_n": [float(np.interp(1., experiment["travel_mm"], experiment[key]))
                                    for key in ("lower_force_n", "upper_force_n")],
            "cases_covering_travel": len(early),
        },
        "at_maximum_reported_tensile_peak_strain": {
            "cases_reaching_marker": len(final_markers),
            "travel_range_mm": ([min(row["travel_mm"] for row in final_markers),
                                 max(row["travel_mm"] for row in final_markers)] if final_markers else None),
            "load_range_n": ([min(row["load_n"] for row in final_markers), max(row["load_n"] for row in final_markers)]
                             if final_markers else None),
            "maximum_load_ratio_to_measured_lower_envelope": max(
                (row["load_n"] / row["measured_envelope_n"][0] for row in final_markers), default=None),
        },
    }


def plot(coupons, experiment, results, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (laws, curves) = plt.subplots(1, 2, figsize=(10.5, 4.5), layout="constrained")
    colors = {"tension": "#9C543E", "prism": "#266D82", "cylinder": "#775F9D"}
    for label, record in coupons.items():
        direction = 1 if label == "tension" else -1
        x = direction * np.array(record["strain"]) * 100
        laws.fill_between(x, record["lower_mpa"], record["upper_mpa"], alpha=.32, color=colors[label],
                          label={"tension": "Tension", "prism": "Prism compression", "cylinder": "Cylinder compression"}[label])
    laws.set(xlabel="Engineering strain (%)", ylabel="Stress magnitude (MPa)", title="Independent coupon curves")
    selected = np.asarray(experiment["travel_mm"]) <= 7.
    curves.fill_between(np.asarray(experiment["travel_mm"])[selected], np.asarray(experiment["lower_force_n"])[selected],
                        np.asarray(experiment["upper_force_n"])[selected], color="#A5C9BB", alpha=.62,
                        label="Measured flexure envelope")
    for row in results:
        if row["support_radius_mm"] != 2.5 or row["tension_curve"] != "middle" or row["compression_curve"] != "middle":
            continue
        color = colors[row["compression_coupon"]]
        points = row["path"]
        curves.plot([x["travel_mm"] for x in points], [x["load_n"] for x in points], color=color,
                    label=f'{row["compression_coupon"].capitalize()} coupon transfer')
        for marker in row["markers"]:
            curves.plot(marker["travel_mm"], marker["load_n"], "o", ms=4, mfc="white", mec=color)
    curves.set(xlabel="Midspan travel (mm)", ylabel="Load (N)", title="Coupon prediction through tensile peak markers")
    for panel in (laws, curves):
        panel.grid(axis="y", alpha=.2)
        panel.legend(frameon=False, fontsize=8)
    fig.savefig(output, dpi=175)
    plt.close(fig)


def main():
    """@entry Replay coupon-derived flexure without fitting the bending curve."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tension-figure", type=Path, required=True)
    parser.add_argument("--compression-figure", type=Path, required=True)
    parser.add_argument("--flexure-benchmark", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(args.flexure_benchmark.read_text())
    if reference["source"] != SOURCE:
        raise ValueError("expected the Pastor-Artigues et al. flexure experiment")
    coupons = {"tension": tension_curves(args.tension_figure),
               **{kind: compression_curves(args.compression_figure, kind) for kind in ("prism", "cylinder")}}
    started = perf_counter()
    results = run_cases(coupons, reference["measured_envelope"])
    duration = perf_counter() - started
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"source": SOURCE, "span_mm": SPAN_MM, "thickness_mm": THICKNESS_MM, "width_mm": WIDTH_MM,
               "coupon_curves": coupons, "solve_seconds": duration,
               "comparison_summary": summarize(results, reference["measured_envelope"]), "cases": results}
    out = args.output_dir / "benchmark.json"
    out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    plot(coupons, reference["measured_envelope"], results, args.output_dir / "comparison.png")
    print(out)


if __name__ == "__main__":
    main()
