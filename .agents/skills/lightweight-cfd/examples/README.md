# Local CFD cases and replay

From the skill directory, run the original square, a no-slip duct, or a skew prism with the same native driver.

```sh
cargo run --release -- --case examples/reference-square.json --steps 240
cargo run --release -- --case examples/duct.json --steps 240 --json
cargo run --release -- --case examples/skew-prism.json --steps 240 --json
```

Coordinates, time and all boundary inputs use SI. Polygons describe simple cross-sections extruded along the periodic span. Use one vertex per corner. The solver samples the interior at cell centres. The duct uses a parabolic inlet, where the specified speed is the prescribed section mean of the continuous profile. The initial 60 steps apply the inlet ramp. The default cell width is 0.01 m and time step is 0.0025 s. Case files may override these using `cell_size_m` and `time_step_s`. Reported pressure includes the outlet reference in pascals. Streamwise force is per unit span (N/m).

Without `--json`, the native driver streams a CSV row for every accepted step. With `--json`, stdout contains a compact replay document including the initial case, steps, inlet and pressure-mode changes, batch boundaries, grid extent, raster information, the actual pressure algorithm by step, the source revision, GPU device description, and the divergence acceptance criterion. The browser accepts both this native JSON report and its own exported run, validates the recorded controls, and stops at the recorded end step. Browser exports describe any partially retained metric history in `history_storage`. The complete controls suffice for replay. A replay with a different recorded revision prints a warning to stderr and continues. The final step records pressure extrema, maximum speed and divergence, inlet speed, force, and fine sweeps. `final_flow` contains mean static pressure drop (first fluid column minus last) and inlet/outlet volume flow per unit span (m²/s).

Save a run locally and replay its recorded controls and batch sizes:

```sh
cargo run --release -- --case examples/skew-prism.json --steps 240 --json > /tmp/skew-run.json
cargo run --release -- --case /tmp/skew-run.json --json
```

The run format is `lightweight-cfd-run-v1`. A `changes` entry uses the one-based first affected physical step, plus `inlet_speed_m_s`, `pressure`, or both. Entries must be in strictly increasing order. The optional `batches` array records run-length-encoded batch sizes with `count` (1–32) and `repeats`; the sum of count × repeats equals the run length. Each change starts on a batch boundary. A saved run replays for its recorded number of steps. Omitting `--steps` on a raw case uses 60 steps.

## Finite-span STL

The [tapered-block STL](../web/samples/tapered-block-mm.stl) is an outward-oriented synthetic surface in millimetres. The lower and upper rectangles have different dimensions. At the default 10 mm cell size it occupies 544 of 30,720 volume cells. Layers 0 and 7 are clear. Inspect its [browser example](http://127.0.0.1:8741/?example=tapered-block).

```sh
cargo run --release -- --stl web/samples/tapered-block-mm.stl --scale-to-m .001 --steps 96 --json
```

With a finite-span body the JSON report also provides total drag in N and volume flow in m³/s. The local z layout is periodic, so the case models a finite body repeated every eight cell spacings along z. Compare a force only with reference data using the same domain and boundary conditions.

## Thermal input and phase change

[Stationary conjugate cooling](../web/samples/stationary-conjugate.json) starts with a 315 K solid surrounded by 300 K fluid. [Encapsulated thermal storage](../web/samples/phase-store.json) applies a volumetric heat source and a 301–303 K melting interval. Load either JSON into the browser or native CLI. Material properties are synthetic validation values.

```sh
cargo run --release -- --case web/samples/phase-store.json --steps 240 --json
node scripts/check_dual_runtime.mjs --melting
node scripts/check_dual_runtime.mjs --freezing
node scripts/check_dual_runtime.mjs --volume --melting
```
