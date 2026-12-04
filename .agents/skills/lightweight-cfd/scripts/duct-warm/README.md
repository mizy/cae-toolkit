# Reproduce the guide-plate study

Run from the lightweight-cfd skill directory. The dataset is synthetic. Each case is defined in metres, with a shift in mm along y and a rotation in degrees about +z, pivoting at (0.48, 0.22) m. The grid has no-slip side walls and a periodic span. Use a local HTTP server with Chrome hardware WebGPU as supplied by the runner. Node must be able to import Playwright, or set PLAYWRIGHT_MODULE to the absolute path of an installed Playwright ES module. Python needs NumPy, SciPy, PyTorch and the repository's VTI reader dependencies. Set PYTHON to the corresponding interpreter.

```sh
export PYTHON="$(pwd)/../../../.venv/bin/python"
out="$(pwd)/../../../outputs/lightweight-cfd/duct-warm"
study=scripts/duct-warm
node "$study/manifest.mjs" "$out"
cargo build --release --bin lightweight-cfd --target-dir "$out/native"
cargo build --release --bin lightweight-cfd --features refined-volume --target-dir "$out/native-fine"
base="$out/native/release/lightweight-cfd"
fine="$out/native-fine/release/lightweight-cfd"
"$PYTHON" "$study/labels.py" "$out" "$base" "$fine"
node "$study/maps.mjs" "$out"
"$PYTHON" "$study/train.py" "$out"
"$PYTHON" "$study/build.py" "$out"
"$PYTHON" "$study/build.py" "$out" --steady
node "$study/run.mjs" "$out" "$out/final-ramp.json"
RESIDENT=1 node "$study/run.mjs" "$out" "$out/final-ramp-resident.json"
STEADY_INLET=1 node "$study/run.mjs" "$out" "$out/final-steady.json"
STEADY_INLET=1 RESIDENT=1 node "$study/run.mjs" "$out" "$out/final-steady-resident.json"
"$PYTHON" "$study/labels.py" --test-fields "$out" "$base" "$fine"
node "$study/quality.mjs" "$out" "$out/slice.json"
"$PYTHON" "$study/report.py" "$out" "$out/summary.json"
"$PYTHON" "$study/plot.py" "$out/slice.json" "$out/summary.json" "$out/comparison.png"
```

The manifest checks voxel-mask hashes across all groups. Training reads only the 25 training and two validation fields. The test reader loads the frozen model and the original 0 mm, 0° design. The 5 mm fields supply validation metrics and the final stopping gate. Independent late-time 10 mm snapshots in the last two commands measure raw seed field errors after freezing the model. The offline labels and fine references never serve as candidate seeds for held-out designs.

The benchmark builds temporary copies of the Rust crate. It uses the same momentum, Poisson, projection, rollback and readback kernels for all candidates. The extra Wasm bindings exchange accepted positive MAC faces and cell pressure for these experiments. The 20 mm build uses 4×4 restriction tiles and recomputes the same rectangular coarse pressure inverse. The steady-inlet build applies the target velocity starting on the first step. Seed exchange is intended only for the isothermal uniform-inlet case with unit density and zero outlet pressure used here. Every timed trial creates new solver state and destroys its devices afterwards.

One warmup and eight measured rounds use rotating method and geometry orders. All runs include target voxelization, device/pipeline creation, projection, GPU synchronization and identical field readback/convergence probes. On-demand trials fetch the old field and model files from loopback inside the timer. Resident runs preload read-only assets once, then still rebuild the mapped initial field and run inference per design. Building/loading the Wasm runtime, launching Chrome, offline training and generating reference solutions are separate. Measurements target the steady solution and do not validate transient history.
