"""@entry Build local workbench archives from public measurement files and accepted MAC snapshots."""

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from planar_pressure import FRAME_KEYS, packed_field, write

MIT_FILE_MD5 = {
    "piv_mean.h5": "fa4f3206d10b0c71b0086e8a5f7c6c5f",
    "piv_phase.h5": "535bd9aae2e3ac65aeda38c1a1054099",
    "dns_mean.h5": "9f32394f6eece2cf08443f32b5bb93ca",
}
ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "web/samples"


def digest(path, algorithm="sha256"):
    with path.open("rb") as source:
        return hashlib.file_digest(source, algorithm).hexdigest()


def js_blob(value):
    data = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    return base64.b64encode(gzip.compress(data, mtime=0)).decode()


def tecplot(path):
    zones = {}
    rows = zones[None] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.lower().startswith("zone"):
            label = re.search(r"x/H=([\d.-]+)", line)
            if label:
                rows = zones[float(label[1])] = []
        elif line and re.match(r"^[-.\d]", line):
            rows.append(list(map(float, line.split())))
    return {key: np.array(values) for key, values in zones.items() if values}


def curves(experiment, cfd=None, x=0, y=1, sigma=None):
    result = {"experiment": experiment[:, [x, y]].tolist()}
    if cfd is not None:
        result["comparison"] = cfd.tolist()
    if sigma is not None:
        result["uncertainty"] = experiment[:, sigma].tolist()
    return result


def driver(directory):
    sources = {
        "cp": "cp.expnew.dat", "cf": "cf.exp.dat", "exp": "profiles.exp.dat",
        "cfd_cp": "cfl3d-cp.dat", "cfd_cf": "cfl3d-cf.dat", "cfd_u": "cfl3d-vel.dat",
    }
    data = {name: tecplot(directory / filename) for name, filename in sources.items()}
    profiles = []
    for x, measured in sorted(data["exp"].items()):
        u = data["cfd_u"][x]
        if not np.all(u[:, 0] == x):
            raise ValueError(f"mixed CFL3D stations in zone {x}")
        profiles.append({"station": x, "u": curves(measured, u[:, [2, 1]], 2, 1),
                         "v": curves(measured, None, 3, 1)})
    return {"format": 1, "kind": "driver", "profiles": profiles,
            "cp": curves(data["cp"][None], data["cfd_cp"][None]),
            "cf": curves(data["cf"][None], data["cfd_cf"][None], sigma=2),
            "source_sha256": {filename: digest(directory / filename) for filename in sources.values()},
            "reattachment": {"experiment": 6.26, "uncertainty": .10, "cfl3d_sst": 6.50}}


def armaly(directory):
    html = (directory / "armaly-feelpp.html").read_text()
    profiles = []
    for x in ("0.0", "5.41", "11.84"):
        table = re.search(r"x/S=" + re.escape(x) + r"\\\)</p></td>.*?</table>", html, re.S)[0]
        points = []
        for row in re.findall(r"<tr>(.*?)</tr>", table, re.S):
            values = re.findall(r'<p class="tableblock">([-\d.]+)</p>', row)
            if len(values) == 2:
                y, u = map(float, values)
                points.append([u * .01, y])
        if len(points) not in (16, 23, 24):
            raise ValueError(f"incorrect Armaly profile at x/S={x}")
        profiles.append({"station": float(x), "u": {"experiment": points}})
    with (directory / "armaly-compact.jsonl").open() as source:
        raw = [json.loads(line) for line in source]
    terminal = json.loads((directory / "armaly-steady.jsonl").read_text())
    first = raw[0]
    grid = first["grid"]
    case = first["case"]
    frames = []
    for frame in [*raw, terminal]:
        values = np.asarray(frame["cell_field"])
        if (frame["format"] != "lightweight-cfd-planar-field-v1"
                or any(frame[key] != first[key] for key in ("case", "grid", "device", "solver_revision"))
                or values.shape != (grid["fluid_cells"], 3) or not np.isfinite(values).all()
                or abs(frame["time_s"] - frame["step"] * case["time_step_s"]) > 1e-10
                or not 0 <= frame["peak"]["max_abs_divergence_s_inv"] <= frame["divergence_tolerance_s_inv"]
                or not 0 <= frame["peak"]["momentum_transport_number"] <= 1):
            raise ValueError(f"invalid Armaly field at step {frame['step']}")
        frames.append({**{key: frame[key] for key in FRAME_KEYS}, "field": packed_field(values)})
    timing = {key: json.loads((directory / f"armaly-{filename}-timing.json").read_text())
              for key, filename in (("startup", "compact"), ("steady", "steady"))}
    if ([f["step"] for f in raw] != list(range(0, 3201, 80)) or any(r["exit_code"] for r in timing.values())
            or terminal["steady"]["status"] not in ("settled", "budget_exhausted")):
        raise ValueError("missing completed Armaly run")
    x, y = grid["cell_edges_m"]
    leaf_bounds = [[[a,c],[b,d]] for c,d in zip(y, y[1:]) for a,b in zip(x, x[1:])]
    if [leaf["bounds_m"] for leaf in grid["cells"]] != leaf_bounds:
        raise ValueError("unexpected Armaly layout")
    return {"format": 1, "kind": "armaly", "profiles": profiles, "reattachment": {"experiment": 7.94},
            "case": case, "policy": terminal["steady"]["policy"], "startup_steps": 3200, "stride_steps": 80,
            "axes": [x,y], "layout": [c["value_index"] for c in grid["cells"]], "timing": timing,
            "source_sha256": digest(directory / "armaly-feelpp.html"),
            "startup": js_blob(frames[:-1]), "steady": {**frames[-1], "steady": terminal["steady"]}}


def square(directory):
    import h5py
    from scipy.interpolate import RegularGridInterpolator

    for name, expected in MIT_FILE_MD5.items():
        if digest(directory / name, "md5") != expected:
            raise ValueError(f"wrong Dataverse revision for {name}")
    with (h5py.File(directory / "piv_mean.h5") as measured,
          h5py.File(directory / "piv_phase.h5") as phase,
          h5py.File(directory / "dns_mean.h5") as simulation):
        xp, yp = measured["x"][:], measured["y"][:]
        if not (np.allclose(xp, xp[0]) and np.allclose(yp, yp[:, :1])
                and np.array_equal(xp, phase["x"][:]) and np.array_equal(yp, phase["y"][:])):
            raise ValueError("expected a common rectilinear PIV grid")
        grid = simulation["grid"]
        axes = (grid["y"][:], grid["x"][:])
        points = np.stack([yp, xp], axis=-1)
        np.testing.assert_equal(float(measured.attrs["Re"]), 10000.)
        valid = measured["mask"][:] == 1
        phase_mask = phase["mask"][:] == 1
        common_window = (xp >= 0) & (xp <= 5) & (abs(yp) <= 2)
        cols = np.flatnonzero((xp[0] >= -1.25) & (xp[0] <= 5.55))
        rows = np.flatnonzero(abs(yp[:, 0]) <= 2.3)
        display = (slice(rows[0], rows[-1] + 1, 3), slice(cols[0], cols[-1] + 1, 3))

        def average(key):
            values = measured[key][:]
            values[~valid] = np.nan
            return values

        def computed(key):
            values = grid[key][:]
            values[grid["body_mask"][:] != 0] = np.nan
            # NaN also invalidates any bilinear stencil touching an excluded DNS cell.
            return RegularGridInterpolator(axes, values, bounds_error=False, fill_value=np.nan)(points)

        u, v = average("U"), average("V")
        ref_u, ref_v, pressure = (computed(k) for k in ("U", "V", "P"))
        mask = common_window & valid & np.isfinite(u) & np.isfinite(v) & np.isfinite(ref_u) & np.isfinite(ref_v)
        a = u[mask] < -.02
        b = ref_u[mask] < -.02
        if not mask.any() or not (a | b).any():
            raise ValueError("MIT common wake support is empty")
        metrics = {
            "sample_count": int(mask.sum()),
            "rmse_velocity_pct": [float(100*np.sqrt(np.mean((obs[mask]-pred[mask])**2)))
                                  for obs,pred in ((u,ref_u),(v,ref_v))],
            "piv_reverse_count": int(a.sum()), "dns_reverse_count": int(b.sum()),
            "reverse_iou": float((a & b).sum()/(a | b).sum()),
        }

        def phase_channel(key, i):
            values = phase[key][i]
            values[~phase_mask] = np.nan
            return packed_field(values[display])

        fields = [packed_field(v[display]) for v in (u,v,ref_u,ref_v,pressure)]
        return {"format": 1, "kind": "square", "x": xp[display][0].tolist(),
                "y": yp[display][:,0].tolist(), "fields": js_blob(fields),
                "phases": js_blob([{"degrees": float(deg), "count": int(phase["count"][i]),
                                    "u": phase_channel("U",i), "v": phase_channel("V",i)}
                                   for i,deg in enumerate(phase["phase_deg"][:])]),
                "metrics": metrics, "diameter_mm": float(measured.attrs["D_m"])*1000,
                "inlet_m_s": float(measured.attrs["U_ref_m_s"]), "strouhal": float(measured.attrs["St_PIV"]),
                "piv_frames_used": int(measured.attrs["n_frames_used"]),
                "source_md5": MIT_FILE_MD5}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="original measurement files and native Armaly outputs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, build in (("armaly", armaly), ("driver", driver), ("mit-square", square)):
        write(args.output / f"{name}.json", build(args.directory))


if __name__ == "__main__":
    main()
