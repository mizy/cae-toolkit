"""@entry Build blind references. Use long-time window means for low pressure drops."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "duct-webgpu"))
from reference import reference

out = Path(sys.argv[1])
dest = out / "fine.json"
refs = json.loads(dest.read_text()) if dest.exists() else {}
for case in json.loads((out / "cases.json").read_text()):
    if case["split"] != "test":
        continue
    name = case["name"]
    cfg = out / (name + "-fine.json")
    if case["family"] == "splitter":
        rows = []
        for step in [6400, 9600]:
            with tempfile.NamedTemporaryFile(suffix=".vti") as tmp:
                subprocess.run(
                    [sys.argv[2], "--case", str(cfg), "--steps", str(step), "--vti"],
                    stdout=tmp,
                    check=True,
                )
                tmp.flush()
                rows.append(reference(Path(tmp.name)))
    else:
        rows = json.loads(subprocess.check_output([sys.argv[3], str(cfg)]))
    if (
        len(rows) < 2
        or abs(rows[-2]["dp"] / rows[-1]["dp"] - 1) > 0.001
        or abs(rows[-2]["share"] - rows[-1]["share"]) > 0.0001
    ):
        raise ValueError(f"Unsettled fine reference: {name}")
    refs[name] = rows
dest.write_text(json.dumps(refs, indent=2))
