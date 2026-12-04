"""@entry Compute training/validation MAC labels and separate 5 mm held-out verification."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "duct-webgpu"))
from reference import read_field, reference

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
parser.add_argument("base")
parser.add_argument("refined")
parser.add_argument("--test-fields", action="store_true", help="post-training 10 mm fields for a blind audit")
args = parser.parse_args()
out = args.directory
groups = json.loads((out / "manifest.json").read_text())["groups"]
meta = {}
for group in (("heldout",) if args.test_fields else ("heldout", "training", "validation")):
    for y, angle in groups[group]:
        name = f"y{y}a{angle}"
        fine = group == "heldout" and not args.test_fields
        cfg = out / f"{name}-{2 if fine else 1}.json"
        result = []
        for steps in ([6400, 9600] if fine else [2000]):
            start = time.perf_counter()
            binary = args.refined if fine else args.base
            with tempfile.NamedTemporaryFile(suffix=".vti") as snapshot:
                subprocess.run([binary, "--case", str(cfg), "--steps", str(steps), "--vti"],
                               stdout=snapshot, check=True)
                snapshot.flush()
                if fine:
                    record = reference(Path(snapshot.name))
                else:
                    info, field = read_field(Path(snapshot.name))
                    seed = np.stack([field["u_xface_m_s"][:, :, 1:], field["v_yface_m_s"][:, 1:],
                                     field["w_zface_m_s"][1:], field["pressure_pa"]], axis=-1)
                    seed.astype("<f4").tofile(out / (name + (".audit.f32" if args.test_fields else ".f32")))
                    record = dict(steps=steps, revision=info["solver_revision"])
                record["seconds"] = time.perf_counter() - start
                result.append(record)
                print(group, name, steps, round(record["seconds"], 2), record.get("dp"), flush=True)
        if fine and (abs(result[0]["dp"]/result[1]["dp"]-1)>.001 or abs(result[0]["share"]-result[1]["share"])>.0001):
            raise ValueError(f"reference drift {name}: {result}")
        meta[name] = result
        (out / ("audit-meta.json" if args.test_fields else "labels.json")).write_text(json.dumps(meta, indent=2))
