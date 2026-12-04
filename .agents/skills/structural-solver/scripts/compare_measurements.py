"""Compare tared coupon measurements with the drawer benchmark trajectories."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np

DEFAULT_BENCHMARK_DIR = Path(__file__).resolve().parents[4] / "outputs" / "drawer-slot-benchmark"
WINDOW = (.30, .35)
TAPER_WINDOW = (7.20, 7.38)
RANGE_TOL_MM = 1e-8
COUPLED = Path("print-material/contact-coupling/coupled-0.45.json")
MAPPED_MATERIAL = "mapped_0.05_0.25"


def read_traces(raw):
    data = {}
    text=raw.decode("utf-8-sig")
    if not text.strip():
        return data
    reader = csv.DictReader(StringIO(text, newline=""))
    required = {"case", "replicate", "travel_mm", "force_n"}
    if not required <= set(reader.fieldnames or ()):
        raise ValueError("CSV requires case, replicate, travel_mm and force_n columns")
    if len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError("CSV column names must be unique")
    for row in reader:
        mode = (row["case"] or "").strip()
        label = (row["replicate"] or "").strip()
        if mode not in ("pullout", "transverse", "preloaded_pullout") or not label:
            raise ValueError(f"CSV line {reader.line_num} requires a known case and a named replicate")
        fields = ["travel_mm", "force_n"]
        if mode == "preloaded_pullout":
            fields += ["held_x_mm", "force_x_n"]
        try:
            pair = [float(row[key]) for key in fields]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"CSV line {reader.line_num} requires numbers in {', '.join(fields)}") from exc
        if not np.isfinite(pair).all():
            raise ValueError(f"CSV line {reader.line_num} has nonfinite travel or force")
        data.setdefault((mode, label), []).append(pair)
    return data


def require_loading_trace(mode, label, travel):
    if len(travel)<2 or np.any(np.diff(travel)<=0.) or not -.01<=travel[0]<=.01:
        raise ValueError(f"{mode}/{label} must give one monotone loading trace starting near zero")


def measurement_brackets(travel, stations):
    """Raw sample brackets at fixed stations, with NaN for uncovered travel."""
    right = np.searchsorted(travel, stations)
    lo = travel[np.maximum(right-1,0)]
    hi = travel[np.minimum(right,len(travel)-1)]
    hit = (abs(stations-lo)<=RANGE_TOL_MM)|(abs(stations-hi)<=RANGE_TOL_MM)
    covered = (stations>=travel[0]-RANGE_TOL_MM)&(stations<=travel[-1]+RANGE_TOL_MM)
    return np.where(covered,np.where(hit,0.,hi-lo),np.nan)


def compare_series(repeats, simulation, reference_mesh):
    results = []
    for (mode, label), rows in repeats.items():
        travel, force = np.asarray(rows).T
        require_loading_trace(mode,label,travel)
        if mode == "pullout":
            cover = (travel >= 0) & (travel <= 11.)
            start,end=max(0.,travel[0]),min(11.,travel[-1])
            if end<=start:
                raise ValueError(f"{mode}/{label} has no positive travel")
            force_in_range=np.r_[force[cover],np.interp([start,end],travel,force)]
            complete=travel[0]<=RANGE_TOL_MM and travel[-1]>=11.-RANGE_TOL_MM
            results.append({"case":mode,"replicate":label,"simulated_force_n":0.,
                            "measurement_peak_force_n_in_simulation_range":float(np.max(force_in_range)),
                            "maximum_absolute_error_n":float(np.max(np.abs(force_in_range))),
                            "comparison_interval_mm":[float(start),float(end)],
                            "comparison_status":"complete" if complete else "partial",
                            "covers_full_extraction":bool(travel[-1] >= 11. - RANGE_TOL_MM),
                            "scoring_window_covered":bool(complete)})
            continue
        e = np.linspace(*WINDOW, 11)
        brackets=measurement_brackets(travel,e)
        if np.any(~np.isfinite(brackets)):
            results.append({"case":mode,"replicate":label,"missing_window_mm":list(WINDOW),
                            "comparison_status":"incomplete comparison window","scoring_window_covered":False,
                            "covered_stations_mm":e[np.isfinite(brackets)].tolist()})
            continue
        t, f = simulation
        fm, fs = [np.interp(e, a, b) for a,b in [(travel,force),(t,f)]]
        # This is the intercept of a local straight-line fit, so it can be
        # compared without selecting a gauge-dependent first nonzero sample.
        km, bm = np.polyfit(e, fm, 1)
        ks, bs = np.polyfit(e, fs, 1)
        results.append({"case":mode,"replicate":label,"simulation_mesh_target_mm":reference_mesh,
                        "comparison_window_mm":list(WINDOW),
                        "comparison_status":"complete","scoring_window_covered":True,
                        "measurement_maximum_station_bracket_mm":float(brackets.max()),
                        "force_n_at_0p30":{"measured":float(fm[0]),"simulation":float(fs[0])},
                        "force_n_at_0p35":{"measured":float(fm[-1]),"simulation":float(fs[-1])},
                        "measured_slope_n_per_mm":float(km),"simulated_slope_n_per_mm":float(ks),
                        "absolute_force_rmse_n":float(np.sqrt(np.mean((fs-fm)**2))),
                        "mean_signed_force_error_n":float(np.mean(fs-fm)),
                        "force_error_relative_at_0p35":float(fs[-1]/fm[-1]-1) if fm[-1]>0 else None,
                        "stiffness_relative_error":float(ks/km-1) if km>0 else None,
                        "post_contact_fit_intercept_mm":{"measured":float(-bm/km) if km>0 else None,"simulation":float(-bs/ks)}})
    return results


def error_stats(measured, reference):
    delta = reference - measured
    return {"rmse_n":float(np.sqrt(np.mean(delta**2))),"maximum_absolute_error_n":float(np.max(np.abs(delta))),
            "mean_signed_error_n":float(np.mean(delta))}


def compare_preloaded(repeats, reference, benchmark_dir):
    rows = reference["rows"]
    z_sim = np.array([row["lift_mm"] for row in rows])
    fz_sim = np.array([row["force_z_n"] for row in rows])
    fx_sim = np.array([row["force_x_n"] for row in rows])
    side = json.loads((benchmark_dir/"tenon-faces.json").read_text())
    nx = next(row["intrinsic_normal"][0] for row in side if row["id"]=="cad-27")
    results = []
    for (mode, label), points in repeats.items():
        z, fz, held_x, fx = np.asarray(points).T
        require_loading_trace(mode,label,z)
        row = {"case":mode,"replicate":label,
               "held_x_target_mm":reference["held_x_mm"], "simulation_sliding_mu":reference["assumed_sliding_mu"],
               "covers_full_extraction":bool(z[-1]>=11.-RANGE_TOL_MM), "scoring_window_covered":False}
        upper = min(z[-1],z_sim[-1])
        if upper <= z_sim[0]:
            results.append({**row,"comparison_status":"no covered sliding interval"})
            continue
        sample = np.linspace(z_sim[0],upper,201)
        measured_z = np.interp(sample,z,fz)
        measured_x = np.interp(sample,z,fx)
        in_window = (z>=sample[0])&(z<=sample[-1])
        grips = np.r_[held_x[in_window],np.interp([sample[0],sample[-1]],z,held_x)]
        # For the paired straight flanks, F_x = n_x * sum(N) and F_z = mu * sum(N).
        # Stay upstream of the taper and weight by measured transverse reaction.
        straight = (sample<=6.) & (measured_x>0.)
        sx, sz = measured_x[straight], measured_z[straight]
        mu = float(nx*(sx@sz)/(sx@sx)) if len(sx)>=2 else None
        row.update({
            "comparison_status":"force residuals on the covered sliding interval",
            "common_interval_mm":[float(sample[0]),float(sample[-1])],
            "maximum_held_x_deviation_mm":float(np.max(abs(grips-reference["held_x_mm"]))),
            "axial_force_error":error_stats(measured_z,np.interp(sample,z_sim,fz_sim)),
            "transverse_force_error":error_stats(measured_x,np.interp(sample,z_sim,fx_sim)),
            "effective_sliding_mu_diagnostic":mu,
            "covers_sampled_taper_release":bool(upper>=7.38-1e-8),
        })
        brackets=measurement_brackets(z,z_sim)
        sampled=np.isfinite(brackets)
        stations=z_sim[sampled]
        z_at_station=np.interp(stations,z,fz)
        x_at_station=np.interp(stations,z,fx)
        window=(stations>=TAPER_WINDOW[0]-RANGE_TOL_MM)&(stations<=TAPER_WINDOW[1]+RANGE_TOL_MM)
        row["scoring_window_covered"]=bool(np.all(sampled))
        row["fixed_stations"]={"count":int(sampled.sum()),"reference_count":len(z_sim),
                               "axial_force_error":error_stats(z_at_station,fz_sim[sampled]),
                               "transverse_force_error":error_stats(x_at_station,fx_sim[sampled])}
        row["taper_exit_stations"]=[
            {"lift_mm":float(s),"measured_force_z_n":float(m),"simulated_force_z_n":float(f),
             "measurement_bracket_mm":float(g)}
            for s,m,f,g in zip(stations[window],z_at_station[window],fz_sim[sampled][window],brackets[sampled][window],strict=True)
        ]
        row["raw_measurement_points_in_taper_exit"]=int(((z>=TAPER_WINDOW[0]-RANGE_TOL_MM)&(z<=TAPER_WINDOW[1]+RANGE_TOL_MM)).sum())
        results.append(row)
    return results


def toolpath_references(mu, benchmark_dir=DEFAULT_BENCHMARK_DIR):
    coupled_report=benchmark_dir/COUPLED
    raw=coupled_report.read_bytes()
    reference=json.loads(raw)
    geometry=json.loads((benchmark_dir/"geometry.json").read_text())
    nominal=json.loads((benchmark_dir/"pullout.json").read_text())
    gcode=benchmark_dir/"print-coupon"/"slicing"/"plate_1.gcode"
    if (reference["source_sha256"] != geometry["sha256"]
            or reference["source_sha256"] != nominal["source_sha256"]
            or reference["gcode_sha256"] != sha256(gcode.read_bytes()).hexdigest()
            or reference["mesh_mm"] != .45):
        raise ValueError("toolpath reference does not match the benchmark geometry, slice or mesh")
    if any(row["force_n"]!=0. for row in nominal["curve"]):
        raise ValueError("the nominal unpreloaded reference must have zero axial force")
    coupled=reference["cases"][MAPPED_MATERIAL]
    transverse_case=coupled["transverse"]["curves"][f"{mu:.2f}"]["curve"]
    axial=coupled["preloaded_extraction"]
    t,f=np.asarray([(row["travel_mm"],row["force_n"]) for row in transverse_case]).T
    z=np.array([row["lift_mm"] for row in axial["rows"]])
    axial_forces=np.array([[row["force_z_n"],row["force_x_n"]] for row in axial["rows"]])
    if (len(t)!=8 or not np.all(np.diff(t)>0.) or t[0]>WINDOW[0] or t[-1]<WINDOW[1]
            or not np.isfinite(f).all() or len(z)!=22 or not np.all(np.diff(z)>0.)
            or not np.isfinite(axial_forces).all() or not np.allclose(z[[0,-1]],[.10,11.],atol=RANGE_TOL_MM,rtol=0.)
            or axial["stations_invalid_for_prescribed_sliding"] or not axial["rows"][-1]["released_by_exact_cad"]):
        raise ValueError("toolpath reference does not contain verified and ordered comparison stations")
    metadata={"family":"toolpath","material_case":MAPPED_MATERIAL,"mesh_mm":reference["mesh_mm"],
              "coupled_report":str(coupled_report.relative_to(benchmark_dir)),"coupled_report_sha256":sha256(raw).hexdigest(),
              "source_sha256":reference["source_sha256"],"gcode_sha256":reference["gcode_sha256"],
              "transverse_mu":mu,"preloaded_axial_mu":axial["assumed_sliding_mu"],
              "preloaded_held_x_mm":axial["held_x_mm"],
              "transverse_scoring_window_mm":list(WINDOW),"transverse_reference_force_at_0p35_n":float(f[-1]),
              "preloaded_scoring_stations_mm":z.tolist(),"preloaded_taper_window_mm":list(TAPER_WINDOW),
              "preloaded_reference_force_at_0p10_n":float(axial_forces[0,0]),
              "unpreloaded_axial":"nominal clearance, zero reaction"}
    return (t,f),axial,metadata


# @entry
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--reference", choices=("legacy", "toolpath"), default="legacy")
    parser.add_argument("--transverse-mu", type=float, choices=(0.,.15,.30),
                        help="Preselected coefficient for the toolpath transverse curve (default 0.30)")
    parser.add_argument("--synthetic", action="store_true", help="Mark software-check data explicitly")
    args = parser.parse_args()
    if args.reference=="legacy" and args.transverse_mu is not None:
        parser.error("--transverse-mu requires --reference toolpath")
    if args.output and args.output.resolve()==args.measurements.resolve():
        parser.error("--output must be different from the measurement CSV")
    raw=args.measurements.read_bytes()
    repeats=read_traces(raw)
    if args.reference=="toolpath":
        mu=.30 if args.transverse_mu is None else args.transverse_mu
        simulation,axial,metadata=toolpath_references(mu,args.benchmark_dir)
        reference_mesh=metadata["mesh_mm"]
    else:
        metadata={"family":"legacy","transverse_mu":0.}
    if not repeats:
        payload = {"validation_status":"no measurements","compared_traces":[]}
    else:
        standard = {key:rows for key,rows in repeats.items() if key[0] != "preloaded_pullout"}
        conditioned = {key:rows for key,rows in repeats.items() if key[0] == "preloaded_pullout"}
        results = []
        if standard:
            if args.reference=="legacy":
                transverse = json.loads((args.benchmark_dir/"transverse.json").read_text())
                reference = min(transverse["grids"], key=lambda g:g["mesh_target_mm"])
                curve = reference["curve"]
                reference_mesh=reference["mesh_target_mm"]
                simulation = (np.array([r["travel_mm"] for r in curve]),np.array([r["force_n"] for r in curve]))
            results.extend(compare_series(standard,simulation,reference_mesh))
        if conditioned:
            if args.reference=="legacy":
                axial = json.loads((args.benchmark_dir/"preloaded-extraction-0.45.json").read_text())
                if not axial["complete"]:
                    raise ValueError("the preloaded simulation reference is incomplete")
            results.extend(compare_preloaded(conditioned,axial,args.benchmark_dir))
        payload = {"validation_status":"synthetic comparison" if args.synthetic else "comparison performed for available measurements",
                   "measured_file":str(args.measurements.resolve()),"measured_file_sha256":sha256(raw).hexdigest(),
                   "compared_traces":results,
                   "complete_scoring_windows_by_case":{
                       mode:sum(row["scoring_window_covered"] for row in results if row["case"]==mode)
                       for mode in dict.fromkeys(row["case"] for row in results)}}
    if repeats or args.reference=="toolpath":
        payload["reference"]=metadata
    encoded = json.dumps(payload,indent=2,allow_nan=False)+"\n"
    if args.output is not None:
        args.output.write_text(encoded)
    print(encoded,end="")


if __name__ == "__main__":
    main()
