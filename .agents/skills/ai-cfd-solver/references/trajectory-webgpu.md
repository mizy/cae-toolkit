# Nonsteady volume inference in WebGPU

The live workbench binds geometry, operating conditions, initial observations and wet query coordinates to an adaptive trajectory checkpoint. Its C step graph advances one latent state at a time and keeps the next state on the GPU. A separate graph reads a single state and returns four physical channels per wet point. The training pipeline and the two geometry holdouts are documented in the [architecture](field-feedback-architecture-review.md).

## Fit the single-frame physical head

On the training host, point TRAINING_DIR at the ten training trajectories only. The weights are tied to their frozen base checkpoint digest. The default fit uses 2,400 optimizer updates.

```sh
scripts=.agents/skills/ai-cfd-solver/scripts
python "$scripts/fit_field_diffusion.py" TRAINING_DIR/*.npz --base CHECKPOINT.pt --base-sha256 BASE_SHA256 --output FIELD_DECODER.pt --device cuda
```

## Bind the production step and physical decoder

From the repository root, prepare the case with the base exporter, then export its trained physical readout to a sibling overlay. Use a separate output root for the overlays and keep the case directory names identical. A viewer bundle also needs its `view.json` and `wet-indices.u32` from data preparation.

```sh
tools=.agents/skills/ai-cfd-solver/scripts/trajectory_webgpu
python "$tools/export.py" CHECKPOINT.pt CASE.npz output/bundles/case-a --viewer-only
python "$tools/export_field_diffusion.py" CHECKPOINT.pt FIELD_DECODER.pt output/physical --case CASE.npz output/bundles/case-a
node "$tools/serve_workbench.mjs" --transient output/bundles/case-a --physical-decoder output/physical
```

The physical decoder manifest pins the case, frozen C checkpoint, decoder weights and exported graph. For each queried point the graph takes its interpolated latent features and the trajectory-wide shared noise coefficients. The output is a Float32Array in wet-point order with interleaved u/U, v/U, w/U and Cp. With the descriptor and bundle loaded, a live caller uses one six-float control per step.

```js
const runner = await createRunner(ort, bundleUrl, manifest, {
  live: true, physicalDecoderUrl: caseInfo.physicalDecoderUrl, seed: 42,
});
try {
  await runner.reset(initialState, {decode: false});
  await runner.advance(control1, {decode: false});
  const {field} = await runner.advance(control2);
  // field is the physical output of step 2. runner holds the latent state for step 3.
} finally {
  await runner.dispose();
}
```

The six values are the case's five step controls followed by its nondimensional time increment. Each new geometry or query coordinate list requires binding and exporting its step inputs and physical readout. New step control values and longer rollouts use the existing bound case.

### Prepare a new finite-span obstacle from STL

The multigeometry C model supports a resting flow, a uniform inlet ramp, and a native 96 × 40 × 8 voxel case. The Rust command rasterizes the STL without advancing the solver. The preparation step verifies the source mesh and raster hashes, constructs the boundary probes, creates zero initial observations, and describes the inlet ramp. It writes a 48 × 20 × 8 viewing grid with masked solids.

```sh
cfd=.agents/skills/lightweight-cfd/target/release/lightweight-cfd
tools=.agents/skills/ai-cfd-solver/scripts/trajectory_webgpu
"$cfd" --stl MODEL.stl --scale-to-m 0.001 --settings SETTINGS.json --case-only > case.json
python "$tools/prepare_rest_view.py" case.json MODEL.stl output/view
python "$tools/export.py" CHECKPOINT.pt output/view/field-case.npz output/view --viewer-only
python "$tools/export_field_diffusion.py" CHECKPOINT.pt FIELD_DECODER.pt output/physical --case output/view/field-case.npz output/view
node "$tools/serve_workbench.mjs" --transient output/view --physical-decoder output/physical --ort /path/to/onnxruntime-web/dist
```

Set the STL scale and position in the simulation domain, the inlet amplitude, and medium in the range represented in the training corpus. The finite-span demonstration used no-slip walls, a 0.01 m cell size, 0.0025 s native steps, zero outlet gauge pressure, baseline projection and 0.0008 m²/s kinematic viscosity. The reference speed is 1 m/s. The browser displays Cp or speed, traces instantaneous streamlines from the decoded velocity, and advances the predicted latent state on demand. The viewer-only bundle contains the inference graphs and inputs. Reference and CFD files belong to the accuracy benchmark.

## Run the joint 3D workbench

```sh
tools=.agents/skills/ai-cfd-solver/scripts/trajectory_webgpu
node "$tools/serve_workbench.mjs"
```

Open the [local AI CFD workbench](http://127.0.0.1:50620/). The default launch reads `scripts/trajectory_webgpu/current.json`, which specifies the C checkpoint, trained physical decoder, two bound trajectory cases and steady models. Both modes use the same 3D viewport. The server binds to loopback, exposes only registered inference assets, and checks that each corrector matches its base. Re-running the default command reports the existing address.

**Transient.** Select a cylinder or hexagonal prism, then press 开始推进. The C model carries its predicted latent state forward on the GPU. The time slider inspects the last 121 decoded fields. 继续推进 resumes at the newest state even after inspecting history. The inlet ramp lasts 20 steps and the final control repeats thereafter. The base training trajectories cover 120 steps (2.4 s). Beyond that time the viewport marks extrapolation.

The workbench decodes the latest state with the trained single-frame physical diffusion head. Both signs of one spatial noise draw share one conditioning pass and each takes four denoising steps at that physical time. Live C evolution and the spatial seed have independent lifetimes. Skipping a readout or changing its seed preserves the next latent state. The measurements include same-state hashes, native-field errors, wake probes and on-screen throughput. [Local measurements](../../../../outputs/ai-cfd-solver/field-decoder/README.md)

**Steady.** Select a finite block or splitter plate. The geometry-conditioned diffusion corrector is enabled by default and runs between the existing encoder and decoder. The viewport shows the resulting velocity and Cp field and advects particles in it. Both modes support signed axial velocity, speed, pressure coefficient, XY/XZ/YZ slices, streamlines and particles. The trajectory checkpoint has supervision for volume velocity and Cp. Its wall shear, Cd and Cl are unlabelled.

Expand the controls to query the cell containing a physical (x, y, z) in metres. The output includes the actual sampled cell centre, u/v/w in m/s and Cp. Pausing enables a trapezoidal average of the decoded velocity components and Cp from the oldest retained frame to the selected frame. Slices, streamlines, tracer advection and probes then use the same averaged field. Resuming switches back to instantaneous fields. A steady field is its own time average.

For a development case list, pass repeated `--transient BUNDLE` and/or `--steady CASE.json`. Pass `--physical-decoder DIR` with each bound readout stored in `DIR/<bundle-name>/decoder.json` and its sibling `decoder.onnx`. For a custom steady case, supply the compatible `--steady-model DIR` and `--steady-corrector DIR`. The default release loads both. Use `--ort DIR` for the matching ONNX Runtime Web distribution.

Run the holdout and visible-workbench checks on the same local machine with the server running.

```sh
tools=.agents/skills/ai-cfd-solver/scripts/trajectory_webgpu
node "$tools/live_benchmark.mjs" http://127.0.0.1:50620/ output/seed42 --all-frames --seed 42 --audit-feedback
node "$tools/workbench_acceptance.mjs" http://127.0.0.1:50620/ output/workbench
python "$tools/score_live_rollout.py" output/seed42 outputs/ai-cfd-solver/C-multigeometry-20261205 --reference outputs/ai-cfd-solver/C-wake-accuracy-20261206/holdout-reference
```

Repeat with seeds 43 and 44 in fresh output directories. Each run captures 121 physical fields from uninterrupted WebGPU inference. Native VTI files used by the scorer stay on the evaluation machine, outside the browser's routes. The baseline, physical-decoder comparison and native references must use identical controls, masks, cells and times. Acceptance times visible updates including postprocessing and rendering. Standalone timing includes synchronized field readback.

### Inspect a wake and train on longer rollouts

The workbench places the field controls in a collapsible dock below the full-width viewport. Select **轴向 u** for a fixed symmetric velocity range in m/s. This exposes reverse flow and keeps colours comparable across times. The velocity magnitude alone cannot show the sign of the streamwise velocity.

Pass `--all-frames` to `live_benchmark.mjs` to save every decoded field for wake time-series scoring. Use `score_live_rollout.py --reference DIR` to compare different checkpoints using the same held-out inputs and native VTI series. `score_wake.py` checks near- and mid-wake speed deficit, backflow and signed vorticity on the same centre-span plane. Run it against the actual served bundle and give it the archived and extended native snapshot folders.

The long-trajectory experiment starts from the existing C checkpoint and includes only the original ten training cases, extended from 20 to 120 updates. Run this command on the training machine. Keep the two geometry holdouts and their native snapshots on the evaluation machine.

```sh
python -u .agents/skills/ai-cfd-solver/scripts/ai_cfd.py train TRAINING_DIR/*.npz \
  --checkpoint MODEL.pt --init-checkpoint C.pt --device cuda --invariant-readout \
  --epochs 16 --save-every 4 --samples 256 --lr 0.00012 --schedule cosine \
  --volume-velocity-weight 4 --volume-time-weight 0.5 --span-fluctuation-weight 2 \
  --wake-velocity-weight 4 --rollout-curriculum 28 120 --detach-every 16 --checkpoint-steps
```

The curriculum gradually extends labels from the same rest initial condition and always feeds back the predicted latent state. A detached gradient segment keeps its incoming latent state numerically identical. The velocity objective gives extra weight to points within two body lengths behind the obstacle. It still samples from the full volume. The comparison bundles record their training horizon in `view.json`; the browser displays an extrapolation warning beyond this time.

For the paired bounded-state experiment, add `--latent-rms-limit 5.78` and use a separate checkpoint. This limit is 1.25 times the largest RMS over the original checkpoint's first 20 steps in the ten training cases. Each next-state tensor is multiplied by one scalar only when its RMS crosses the limit. The same update is exported in the ONNX step. Validate the decoded velocity, pressure and oscillation separately because recurrent state amplitude alone does not measure wake accuracy.

## Offline base-model hardware benchmark

```sh
node "$tools/benchmark.mjs" output/bundle --ort /path/to/onnxruntime-web/dist \
  --modes baseline,resident,capture,folded-capture,compact-capture \
  --rounds 20 --output output/browser.json --audit
python "$tools/native_benchmark.py" CHECKPOINT.pt CASE.npz \
  --backend mlx --rounds 20 --output output/mlx.json
```

The browser command uses Playwright and an installed hardware-enabled Chrome. Use `PLAYWRIGHT_MODULE` for an existing Playwright installation outside the project. The native command uses the optional `mlx` Python package. Browser timing starts with the case already bound, includes a synchronized result readback, and excludes scoring. The node audit and GPU timestamps are collected in a separate run. The MLX warm measurement likewise starts with a bound case and ends with a NumPy copy of the entire predicted field. The browser stage fields beginning with `submit_` measure host scheduling. GPU work can still be in flight until readback resolves.
