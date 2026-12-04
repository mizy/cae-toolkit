"""Compare the sample particle outcomes at the same physical time and ramp."""
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "web/samples"


def trace(run_path):
    args = [ROOT / "target/release/lightweight-cfd", "--particles", run_path, SAMPLES / "particle-cloud.json"]
    return json.loads(subprocess.check_output(args))


def main():
    run_path = SAMPLES / "square-particle-run.json"
    original = trace(run_path)
    finer = json.loads(run_path.read_text())
    finer["case"]["time_step_s"] /= 2
    finer["steps"] *= 2
    # Preserve the original ramp in physical seconds. Both solvers apply the
    # built-in min(step/60,1) multiplier to the current inlet target.
    speed = finer["case"]["inlet_speed_m_s"]
    finer["case"]["inlet_speed_m_s"] = speed / 2
    finer["changes"] = [
        {"step": step, "inlet_speed_m_s": speed * step / 120} for step in range(61, 121)
    ]
    with TemporaryDirectory() as directory:
        path = Path(directory) / "half-dt.json"
        path.write_text(json.dumps(finer))
        refined = trace(path)
    coarse_rows = original["snapshots"][-1]["particles"]
    fine_rows = refined["snapshots"][-1]["particles"]
    assert len(coarse_rows) == len(fine_rows)
    max_error = max(abs(a[k] - b[k]) for a, b in zip(coarse_rows, fine_rows) for k in range(3))
    print(json.dumps({
        "revision": original["solver_revision"], "coarse_dt_s": original["carrier_run"]["case"]["time_step_s"],
        "fine_dt_s": finer["case"]["time_step_s"], "coarse_counts": original["counts"],
        "fine_counts": refined["counts"], "changed_final_fates": sum(a[3] != b[3] for a, b in zip(coarse_rows, fine_rows)),
        "max_final_position_component_difference_m": max_error,
    }))


if __name__ == "__main__":
    main()
