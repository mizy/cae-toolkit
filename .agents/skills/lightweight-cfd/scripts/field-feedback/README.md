# Independent AI field prediction and MAC feedback

The input is a physical case with a full-span Cartesian voxel body, fixed uniform velocity inlet, isothermal single-phase fluid, slip or no-slip y boundaries and periodic z. The current browser package uses 96 × 40 × 8 cells. Any supported occupancy mask in this box can be supplied. The predictor consumes occupied cells, wall and port types, physical dimensions and Reynolds number. It receives neither a design ID nor an old or reference flow. Its frozen weights come from the independent AI CFD skill.

## Run your own case

From the repository root, set the Python environment with PyTorch, SciPy and NumPy. To re-export a checkpoint, install ONNX as well. Use a Chrome installation with hardware WebGPU, Rust, wasm-pack and Node. Install the browser-side runtime and Playwright in a local output directory.

```sh
out="$PWD/outputs/ai-cfd-solver/mac-feedback"
study=.agents/skills/lightweight-cfd/scripts/field-feedback
ai=.agents/skills/ai-cfd-solver/scripts/ai_cfd.py
py="$PWD/.venv/bin/python"
npm install --prefix "$out/runtime" onnxruntime-web@1.22.0 playwright
export PLAYWRIGHT_MODULE="$out/runtime/node_modules/playwright/index.mjs"
export MAC_PACKAGES="$PWD/outputs/lightweight-cfd/duct-warm"
"$py" .agents/skills/lightweight-cfd/scripts/duct-warm/build.py "$MAC_PACKAGES" --steady --full-only
node "$study/run.mjs" "$out" solve /path/to/case.json
```

The independent checkpoint is packaged in the AI skill at `assets/mac-steady-v1`. The browser loads both ONNX graphs, checks their hashes, predicts using local WASM SIMD by default, or the hardware WebGPU provider when `ORT_BACKEND=webgpu` is set, converts the centre field into shared MAC faces, then advances the Rust solver on WebGPU. Both providers were measured on the local Apple Metal 3 machine; the small predictor was 1.3-1.5x faster on WASM, so WebGPU is an alternative execution path rather than a speedup claim. All assets and data stay local. The runner creates a temporary loopback static server. MODEL_DIR, ORT_DIST and WASM_PACKAGE can point to other compatible local builds. Use REPORT and SAMPLE_OUT to select output paths. On accepted runs the solve report identifies the feedback directory. Set RAMP=1 and build the corresponding package without --steady to retain the original 0.3 s ramp. Each solve uses the declared time step and applies at least the 0.0005/s divergence check. Stable time steps are validated by Rust. The grid is in metres and gauge pressures in the accepted frame are exported in Pa.

The public model entry is `loadPredictor(ort, assetBase)` and its per-design entry is `await predictor.predict(case)`. The returned Float32Array contains positive x/y/z face velocities in m/s and cell kinematic gauge pressure in m²/s². In this integration a frozen ONNX session can serve successive geometries. `solveWithFallback` discards a rejected seed attempt and starts a fresh cold solver. A model asset that cannot be loaded reports an initialization error. The monitor checks the full wet velocity and pressure fields and three streamwise sections. In an unbranched domain the lower-half flux fraction is a diagnostic. The case monitor returns a status even when the allotted physical time expires. An accepted external case without a fine reference is tagged with solver/steady acceptance; a fine-grid error bound requires a separate reference.

## Feed accepted fields into the model

```sh
corpus="$PWD/outputs/ai-cfd-solver/my-corpus"
"$py" "$ai" add-mac-feedback "$corpus" /path/to/an-accepted-training-sample --split train
"$py" "$ai" add-mac-feedback "$corpus" /path/to/an-accepted-validation-sample --split validation
"$py" "$ai" fit-mac-steady .agents/skills/ai-cfd-solver/assets/mac-steady-v1/trained.pt "$corpus/next.pt" "$corpus"
"$py" "$ai" export-mac-steady "$corpus/next.pt" "$corpus/next-browser"
MODEL_DIR="$corpus/next-browser" SAMPLE_OUT="$out/next-feedback" node "$study/run.mjs" "$out" solve /path/to/another-case.json
```

Choose partitions before evaluating a geometry. Training reads only train and validation samples. The intake command is idempotent and enforces a shared partition for operating conditions on an identical mask. Each steady sample carries the physical case, grid, conditioning scales, producing checkpoint hash, numerical solver revision, status, tolerance, final window, fallback reason if applicable, and hashed geometry/label arrays. The target consists of the accepted MAC cell-centre velocities and pressure. A single equilibrium is supervised as a stationary operating point. To train the original time-evolution task, use multiple time-ordered VTI snapshots and the AI skill's `import_voxel_series.py` and regular `train` command. The importer handles volume solids that cross the periodic z seam.

## Native and verification entry points

```sh
"$py" .agents/skills/lightweight-cfd/scripts/duct-warm/build.py "$out" --native
"$py" "$study/native.py" "$out/feedback_native" /path/to/case.json "$out/native-report.json"
```

Native inference uses the actual PyTorch model and the same geometry and MAC face transforms. Its Rust monitor is the existing native SteadyRun with its own steady policy. A native result records seed lineage and final assessment, including cold recovery. Native timings use a separate harness. The original workbench and default solver binaries keep their original entry points. The optional seed-enabled builds are created from temporary copies of the same Rust source.

To reproduce the study, start a new output directory, generate the predeclared datasets with `node cases.mjs OUT`, then export the parent sampled trajectory checkpoint with `ai_cfd.py export-mac-steady PARENT OUT/parent`. From the repository root run `node "$study/run.mjs" "$out" collect`, fit the parent to the collected corpus, and export to `OUT/trained`. Build the native refined-volume CLI and the `feedback_reference` example with Cargo. Pass their executable paths to `references.py OUT REFINED_CLI FINE_WINDOW_EXAMPLE`. Run the benchmark twice with `REPORT=OUT/final-direct.json` and `RAMP=1 REPORT=OUT/final-ramp.json` using the corresponding Wasm builds. Then run `REPORT=OUT/final-audit.json node run.mjs OUT audit`, `parity.py OUT PARENT`, and `results.py OUT SUMMARY.json` from this study directory with suitable absolute paths. Round zero is warm-up; each following round rebuilds case input and repeats inference and MAC correction.
