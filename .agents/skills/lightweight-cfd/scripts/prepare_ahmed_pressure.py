"""@entry Build a local workbench with a reproducible Ahmed pressure A/B."""

import argparse
import gzip
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
CASE = ROOT / "examples" / "ahmed-local-pressure.json"
STL = WEB / "samples" / "ahmed-standard-25.stl"


def prepare(output: Path, steps: int):
    output.mkdir()
    assets = output / "_local-pressure"
    assets.mkdir()
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--bin", "lightweight-cfd"],
        cwd=ROOT,
        check=True,
    )
    binary = ROOT / "target" / "release" / "lightweight-cfd"
    with (assets / "native.log").open("w") as log:
        run = subprocess.run(
            [binary, "--local-mac", STL, CASE, "--steps", str(steps)],
            stdout=subprocess.PIPE,
            stderr=log,
            check=True,
            timeout=60,
        )
    field = json.loads(run.stdout)
    if field["step"] != steps or field["gaussian_pressure_kernels"] != 0:
        raise ValueError("native run did not finish the requested baseline steps")
    (assets / "baseline.json.gz").write_bytes(gzip.compress(run.stdout, mtime=0))
    subprocess.run(
        [
            "wasm-pack", "build", "--release", "--locked", "--no-opt", "--target", "web",
            "--out-dir", str(assets / "wasm"),
        ],
        cwd=ROOT,
        check=True,
    )
    manifest = {"cases": [{
        "id": "ahmed-gaussian",
        "title": "Ahmed 25° · 压力修正对照",
        "subtitle": "目标 40 m/s · 粗网格入口爬升阶段",
        "data": "baseline.json.gz",
        "surface": "../samples/ahmed-standard-25.stl",
        "runtime": "wasm/lightweight_cfd.js",
        "sliceZ": 0.935,
        "focus": {"point": [3.02, 0.30, 0.935], "height": 1.02},
    }]}
    (assets / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    settings = WEB / "workbench-inspections.json"
    inspections = json.loads(settings.read_text()) if settings.is_file() else {}
    for path in WEB.iterdir():
        if path.name not in (settings.name, assets.name):
            (output / path.name).symlink_to(path, target_is_directory=path.is_dir())
    inspections["localPressure"] = "./_local-pressure/manifest.json"
    (output / settings.name).write_text(json.dumps(inspections, indent=2) + "\n")
    print(f"{field['solver_revision']} · {steps} steps · {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for the local static site")
    parser.add_argument("--steps", type=int, default=256)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    prepare(args.output.resolve(), args.steps)


if __name__ == "__main__":
    main()
