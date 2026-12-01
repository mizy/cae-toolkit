#!/usr/bin/env python3
"""Build a self-contained macOS arm64 CLI with Python/Gmsh and Rust inside."""
import argparse
from pathlib import Path
import platform
import subprocess
import sys

import gmsh

ROOT = Path(__file__).resolve().parents[1]
NAME = "structural-solver"


def main():
    """@entry Build an executable or a directory for repeated local runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/cli-release")
    parser.add_argument("--layout", choices=("onefile", "onedir"), default="onefile",
                        help="choose a single executable or a pre-extracted directory bundle")
    args = parser.parse_args()
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        parser.error('This packaging configuration has only been validated on macOS arm64')
    output = args.output_dir.resolve()
    dist_dir = output / "directory" if args.layout == "onedir" else output
    build_dir = output / "build" / args.layout
    for crate in ("core", "native"):
        subprocess.run(["cargo", "build", "--release", "--locked", "--manifest-path", ROOT / crate / "Cargo.toml"],
                       check=True)
    binary = ROOT / "core/target/release/structural-equations"
    native = ROOT / "native/target/release/structural_solver_native"
    accelerate = native.with_name("libstructural_accelerate.dylib")
    subprocess.run(["clang", "-O3", "-dynamiclib", ROOT / "native/src/accelerate.c",
                    "-framework", "Accelerate", "-o", accelerate], check=True)
    gmsh_lib = Path(gmsh.lib._name).resolve()
    subprocess.run([
        sys.executable, "-m", "PyInstaller", "--noconfirm", f"--{args.layout}",
        "--name", NAME, "--distpath", dist_dir, "--workpath", build_dir, "--specpath", build_dir,
        "--paths", ROOT / "scripts", "--add-binary", f"{binary}:.", "--add-binary", f"{native}:.",
        "--add-binary", f"{accelerate}:.",
        "--add-binary", f"{gmsh_lib}:.",
        "--exclude-module", "matplotlib", "--exclude-module", "torch",
        "--exclude-module", "pyvista", "--exclude-module", "vtk",
        "--exclude-module", "tkinter", "--exclude-module", "sklearn",
        ROOT / "scripts/analyze.py",
    ], check=True)
    artifact = dist_dir / NAME
    print(artifact / NAME if args.layout == "onedir" else artifact)


if __name__ == "__main__":
    main()
