"""Prepare UC3M published cold-plate references and audit the drawn geometry."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import convolve, distance_transform_edt, gaussian_filter1d
from skimage.morphology import skeletonize

TRANSIENT = "https://doi.org/10.1016/j.icheatmasstransfer.2024.107532"
STEADY = "https://doi.org/10.1016/j.applthermaleng.2024.125377"
STEADY_PDF = (
    "https://e-archivo.uc3m.es/bitstreams/6fcda387-dc04-4318-8784-e675e984ec4f/download"
)
DESIGN = "https://doi.org/10.3390/app12073350"
DESIGN_FIGURES = (
    "https://mdpi-res.com/applsci/applsci-12-03350/article_deploy/html/images/"
)
DATA = {
    "square": {
        "figure": "plate-design-fig2.png",
        "left_top_px": (7, 5),
        "distance_mm": [53.4, 12.6, 11.7],
        "fit_pa": (6.2e-5, 0.092),
        "equal_power_re": (1169, 1547, 1816, 2032),
        "transient_t50_s": (42, 36, 33, 31),
        "transient_spread": (0.44, 0.48, 0.52, 0.54),
        # y pixels for Exp markers, 150 dpi, croppings and tick calibrations below.
        "outlet_y": (94, 147, 173, 185),
        "max_y": (79, 135, 159, 181),
        "spread_y": (429, 454, 470, 482),
        "mean_y": (28, 115, 152, 183),
        "iut_y": (461, 483, 493, 500),
    },
    "cruciform": {
        "figure": "plate-design-fig3.png",
        "left_top_px": (613, 4),
        "distance_mm": [36.8, 11.1, 8.8],
        "fit_pa": (6.8e-5, 0.122),
        "equal_power_re": (1076, 1436, 1693, 1900),
        "transient_t50_s": (38, 32, 29, 27),
        "transient_spread": (0.35, 0.37, 0.37, 0.38),
        "outlet_y": (321, 380, 406, 422),
        "max_y": (111, 169, 199, 219),
        "spread_y": (483, 510, 525, 539),
        "mean_y": (77, 156, 200, 229),
        "iut_y": (507, 539, 553, 563),
    },
}


def trace_channel(mask):
    skeleton = skeletonize(mask)
    degrees = (
        convolve(skeleton.astype(int), np.ones((3, 3), int), mode="constant") - skeleton
    )
    endpoints = np.argwhere(skeleton & (degrees == 1))
    if len(endpoints) != 2 or np.any(degrees[skeleton] > 2):
        raise ValueError("expected one unbranched channel in the source panel")
    remaining = {tuple(point) for point in np.argwhere(skeleton)}
    path = [tuple(endpoints[0])]
    while remaining:
        pixel = path[-1]
        remaining.remove(pixel)
        row, col = pixel
        neighbors = [
            (row + dr, col + dc)
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if (row + dr, col + dc) in remaining
        ]
        if not neighbors:
            break
        path.append(neighbors[0])
    if remaining or path[-1] != tuple(endpoints[1]):
        raise ValueError("channel contains disconnected pixels")
    return np.asarray(path, dtype=float)


def audit_geometry(source_dir, design):
    left, top = design["left_top_px"]
    with Image.open(source_dir / design["figure"]) as figure:
        panel = np.asarray(figure.convert("L"))[top : top + 303, left : left + 303]
    channel = (panel > 50) & (panel < 150)
    channel[:, [0, -1]] = False
    channel[-1] = channel[-2]  # Continue the two ports across the panel border.
    pixel_mm = 150 / channel.shape[0]
    path = gaussian_filter1d(trace_channel(channel), 2.0, axis=0, mode="nearest")
    xy_mm = np.column_stack((path[:, 1] + 0.5, 302.5 - path[:, 0])) * pixel_mm
    xy_mm = np.vstack(([xy_mm[0, 0], 0], xy_mm, [xy_mm[-1, 0], 0]))
    segments_mm = np.linalg.norm(np.diff(xy_mm, axis=0), axis=1)
    distance_mm = distance_transform_edt(~channel) * pixel_mm
    raster_stats = [
        float(distance_mm.max()),
        float(distance_mm.mean()),
        float(distance_mm.std()),
    ]
    return {
        "status": "geometry_only_from_published_figure",
        "plate_xyz_mm": [150, 150, 10],
        "channel_diameter_mm": 6,
        "published_channel_length_mm": 439,
        "smoothed_figural_length_mm": round(float(segments_mm.sum()), 3),
        "published_port_spacing_mm": 37.5,
        "figural_port_spacing_mm": round(float(xy_mm[-1, 0] - xy_mm[0, 0]), 3),
        "port_centers_xyz_mm_left_to_right": [[56.25, 0, 5], [93.75, 0, 5]],
        "port_outward_normals": [[0, -1, 0], [0, -1, 0]],
        "figure_pixel_mm": pixel_mm,
        "figural_centerline_xyz_mm_left_to_right": np.column_stack(
            (xy_mm, np.full(len(xy_mm), 5.0))
        )
        .round(3)
        .tolist(),
        "distance_from_published_channel_raster_mm_max_mean_std": np.round(
            raster_stats, 3
        ).tolist(),
        "reference_design_table_1_distance_mm_max_mean_std": design["distance_mm"],
        "geometry_limits": "Channel trace follows the 2022 published design image. "
        "Bend radii, as-built roughness, fittings and pressure-tap coordinates are not recovered.",
    }


def tick_value(pixel, calibration):
    top, bottom, high, low = calibration
    return high + (low - high) * (pixel - top) / (bottom - top)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def table_rows():
    steady_rows = []
    pressure_rows = []
    # Inferred from the paper's cruciform 3 mW example, Re 1693 and 26.8 kg/h.
    viscosity = 4 * (26.8 / 3600) / (math.pi * 0.006 * 1693)
    density = 997.5  # Representative 23 °C value for this independent balance.
    cp = 4180  # Representative water property in J/(kg K).
    for shape, design in DATA.items():
        a, b = design["fit_pa"]
        for re in range(250, 2001, 250):
            pressure_rows.append(
                {"shape": shape, "re": re, "pressure_drop_fit_pa": a * re**2 + b * re}
            )
        for index, re in enumerate(design["equal_power_re"]):
            outlet_ticks = (
                (31, 216, 35, 27) if shape == "square" else (275, 460, 35, 27)
            )
            t_out = tick_value(design["outlet_y"][index], outlet_ticks)
            m_dot = re * viscosity * math.pi * 0.006 / 4
            pressure_pa = a * re**2 + b * re
            steady_rows.append(
                {
                    "shape": shape,
                    "nominal_hydraulic_pumping_power_mw": index + 1,
                    "re": re,
                    "transient_t50_s": design["transient_t50_s"][index],
                    "transient_peak_dimensionless_spread": design["transient_spread"][
                        index
                    ],
                    "steady_coolant_outlet_c_digitized": round(t_out, 2),
                    "steady_top_max_c_digitized": round(
                        tick_value(design["max_y"][index], (14, 257, 48, 36)), 2
                    ),
                    "steady_top_max_minus_min_k_digitized": round(
                        tick_value(design["spread_y"][index], (335, 578, 15, 8)), 2
                    ),
                    "steady_top_mean_c_digitized": round(
                        tick_value(design["mean_y"][index], (14, 271, 41, 33)), 2
                    ),
                    "steady_top_iut_k_digitized": round(
                        tick_value(design["iut_y"][index], (353, 610, 3, 1)), 2
                    ),
                    "derived_hydraulic_pump_power_mw": round(
                        1000 * pressure_pa * m_dot / density, 3
                    ),
                    "derived_water_heat_w": round(m_dot * cp * (t_out - 23.0), 1),
                }
            )
    return (
        steady_rows,
        pressure_rows,
        {"water_mu_pa_s": viscosity, "water_rho_kg_m3": density, "water_cp_j_kg_k": cp},
    )


# @entry
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "out", type=Path, help="case directory containing a sources subdirectory"
    )
    args = parser.parse_args()
    out = args.out
    sources = {
        "uc3m-steady-125377.pdf": STEADY_PDF,
        "plate-design-fig2.png": DESIGN_FIGURES + "applsci-12-03350-g002.png",
        "plate-design-fig3.png": DESIGN_FIGURES + "applsci-12-03350-g003.png",
        "plate-transient-fig1.jpg": "https://ars.els-cdn.com/content/image/1-s2.0-S073519332400294X-gr1_lrg.jpg",
    }
    steady_rows, pressure_rows, balance_inputs = table_rows()
    write_csv(out / "equal-pumping-power.csv", steady_rows)
    write_csv(out / "pressure-fit.csv", pressure_rows)
    geometry = {
        shape: audit_geometry(out / "sources", design) for shape, design in DATA.items()
    }
    (out / "geometry.json").write_text(json.dumps(geometry, indent=2) + "\n")
    manifest = {
        "status": "reference_and_geometry_checks_complete_solver_blocked",
        "sources": {
            filename: {
                "url": url,
                "sha256": hashlib.sha256(
                    (out / "sources" / filename).read_bytes()
                ).hexdigest(),
            }
            for filename, url in sources.items()
        },
        "source_articles": {
            "steady": STEADY,
            "transient": TRANSIENT,
            "geometry_design": DESIGN,
        },
        "water_inlet_c": 23,
        "transient": {
            "ambient_c": 23,
            "plate_initial_c": 53,
            "duration_s": 300,
            "top_ir_sample_hz": 1,
        },
        "steady": {
            "ambient_setpoint_c": 24,
            "measured_ambient_c": 23.8,
            "bottom_power_w": 200,
            "bottom_uniform_flux_w_m2": 200 / 0.15**2,
            "test_duration_s": 10800,
            "averaging_window_s": 300,
            "solid_density_kg_m3": 2590,
            "solid_conductivity_xyz_w_m_k": [123.4, 123.4, 131.0],
            "top_surface": "natural convection to air",
            "lateral_faces": "insulated",
        },
        "reference_provenance": {
            "pressure_fit.csv": "2024 paper §3.2 Table 1 and equation 3. Published fits to measured points.",
            "equivalent_pump_settings": "2024 paper Table 2 and 2025 paper Table 4. Square 4 mW Re=2032 "
            "is beyond the independent pressure campaign's 2000 limit.",
            "transient_t50_s_and_spread": "2024 paper Table 3. t50 uses maximum top temperature normalized "
            "by each run's initial mean and last-30-s mean. Spread uses the common 18, 15, 14, 12 s sample times.",
            "steady_digitized": "2025 paper Figs. 5, 8, 9 Exp panels only. At 150 dpi, page 8 crop x=300 y=90; "
            "pages 11 and 12 crop x=165 y=108. Approximate plotting read uncertainty 0.1 °C/K in addition to "
            "the measurement uncertainty. Columns display two digits so samples can be recalculated.",
            "derived_balance": "Dimensional check only using Q_hyd=delta_p*m_dot/rho and "
            "Q_water=m_dot*cp*(T_out-23 C). Q_water uses the digitized experimental outlet temperature.",
        },
        "derived_balance_inputs": balance_inputs,
        "native_solver_requirements": [
            "Two disjoint patches with independent inlet/outlet conditions on the same external Cartesian face.",
            "Compare hydraulic losses at the physical experiment's pressure taps and account for fittings.",
            "For experimental CHT, solid conductivity tensor, bottom imposed surface flux, and top air convection.",
            "Resolve the circular water channel and solid/fluid interface with a mesh sensitivity study.",
        ],
        "solver_qois": None,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
