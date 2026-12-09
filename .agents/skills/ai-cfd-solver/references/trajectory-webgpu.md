# Live volume inference in WebGPU

The workbench binds geometry, operating conditions and wet query coordinates. For transient runs, the step graph also receives an initial state and advances one latent state at a time on the GPU. The steady state comes from the geometry and operating conditions. All live scenes normalize their coarse coordinate features and use the same two-step diffusion graph for the displayed field. [Shared decoder evaluation](../../../../outputs/ai-cfd-solver/shared-field-decoder/README.md)

## Reproduce the case-bound physical diffusion experiment

On the training host, point TRAINING_DIR at the ten training trajectories only. The weights are tied to their frozen base checkpoint digest. The default fit uses 2,400 optimizer updates.

```sh
scripts=.agents/skills/ai-cfd-solver/scripts
python "$scripts/fit_field_diffusion.py" TRAINING_DIR/*.npz --base CHECKPOINT.pt --base-sha256 BASE_SHA256 --output FIELD_DECODER.pt --device cuda
```

## Bind a trajectory and prepare query coordinates

From the repository root, prepare the case with the base exporter. A viewer bundle also needs its `view.json` and `wet-indices.u32` from data preparation.

```sh
tools=.agents/skills/ai-cfd-solver/scripts/trajectory_webgpu
python "$tools/export.py" CHECKPOINT.pt CASE.npz output/bundles/case-a --viewer-only
node "$tools/serve_workbench.mjs" --transient output/bundles/case-a
```

The binding manifest pins the case, trajectory checkpoint and coordinate projection. The trajectory runner returns coarse samples in wet-point order. Pass them to the shared decoder before displaying or scoring a field.

```js
const runner = await createRunner(ort, bundleUrl, manifest, {
  live: true, physicalDecoderUrl: caseInfo.physicalDecoderUrl,
});
const bind = await loadSharedFieldDecoder(ort, descriptor.fieldDecoder);
const decode = bind(view, wetIndices);
try {
  await runner.reset(initialState, {decode: false});
  await runner.advance(control1, {decode: false});
  const field = await decode((await runner.advance(control2)).field);
  // field is the physical output of step 2. runner holds the latent state for step 3.
} finally {
  await runner.dispose();
}
```

The six values are the case's five step controls followed by its nondimensional time increment. Each new geometry or query coordinate list requires binding and exporting its step inputs and coordinate projection. The diffusion graph comes from the one release manifest. New step control values and longer rollouts use the existing bound case.

### Prepare a new finite-span obstacle from STL

The multigeometry C model supports a resting flow, a uniform inlet ramp, and a native 96 × 40 × 8 voxel case. The Rust command rasterizes the STL without advancing the solver. The preparation step verifies the source mesh and raster hashes, constructs the boundary probes, creates zero initial observations, and describes the inlet ramp. It writes a 48 × 20 × 8 viewing grid with masked solids.

```sh
cfd=.agents/skills/lightweight-cfd/target/release/lightweight-cfd
tools=.agents/skills/ai-cfd-solver/scripts/trajectory_webgpu
"$cfd" --stl MODEL.stl --scale-to-m 0.001 --settings SETTINGS.json --case-only > case.json
python "$tools/prepare_rest_view.py" case.json MODEL.stl output/view
python "$tools/export.py" CHECKPOINT.pt output/view/field-case.npz output/view --viewer-only
node "$tools/serve_workbench.mjs" --transient output/view --ort /path/to/onnxruntime-web/dist
```

Set the STL scale and position in the simulation domain, the inlet amplitude, and medium in the range represented in the training corpus. The finite-span demonstration used no-slip walls, a 0.01 m cell size, 0.0025 s native steps, zero outlet gauge pressure, baseline projection and 0.0008 m²/s kinematic viscosity. The reference speed is 1 m/s. The browser displays Cp or speed, traces instantaneous streamlines from the decoded velocity, and advances the predicted latent state on demand. The viewer-only bundle contains the inference graphs and inputs. Reference and CFD files belong to the accuracy benchmark.

## Run the joint 3D workbench

```sh
tools=.agents/skills/ai-cfd-solver/scripts/trajectory_webgpu
node "$tools/serve_workbench.mjs"
```

Open the [local AI CFD workbench](http://127.0.0.1:50620/). The default result library opens the scenes selected in `current.json`. Each scene has one AI prediction and its available reference. Switching between them retains the time, slice and reference color scale. **与 CFD 的差值** compares the selected field with the reference at the same time and coordinates. The timeline plays saved frames at the archived physical cadence and supports stepping, scrubbing and time averages. Streamline and particle trajectories use the selected result's velocity. Public COMSOL cases show the XY plane of the published two-dimensional simulation on a display sampling lattice.

`current.json` is the release entry for both live modes and the result library. `workbench.fieldDecoder` pins the shared diffusion graph for all live scenes. To publish a replacement archive for an existing scene, update `archive` and `prediction` in that entry and keep its `id`. Restart the server after editing the release manifest. The server binds to loopback and checks the pinned assets. The result library reads stored fields directly. Re-running the default command reports the existing address.

### Register another saved result

The solver skill runs the numerical or AI prediction and produces the files to read. For accepted uniform lightweight CFD VTI snapshots, pass them in physical time order.

```sh
tools=.agents/skills/ai-cfd-solver/scripts/trajectory_webgpu
python "$tools/pack_workbench_result.py" vti CASE/001.vti CASE/002.vti \
  --name '新案例' --output outputs/ai-cfd-solver/workbench-results/my-case
node "$tools/serve_workbench.mjs" --results-only --result outputs/ai-cfd-solver/workbench-results/my-case --port 50621
```

A single snapshot works as a single-frame result. Optionally give `--surface MODEL.stl` with a binary surface in metres in the same coordinate frame. Repeated `--result CASE_DIRECTORY` options select the archives for a development session. Add `--results-only` to start that viewer independently of the inference assets. For publication, add a `workbench.results` entry in `current.json` with a stable `id`, a display `name`, the selected `prediction` series ID, and a `referenceName` when the archive has a reference. Set `archive` when the archive folder name differs from `id`.

For archived AI and reference arrays on the same structured display coordinates, pack the series in one archive. Each series uses frame, wet point and channel order. The grid JSON defines the times or `--time-key` reads them from the archive. Channel order is u, v, w and pressure, with an additional water fraction for water–air. Velocity follows the scale in `view.json`.

```sh
python "$tools/pack_workbench_result.py" grid CASE/view.json CASE/wet-indices.u32 CASE/predictions.npz \
  --series reference 'CFD 参考' CFD --series candidate 'AI 预测' predicted \
  --reference reference --time-key times --name 'AI 与 CFD 对比' \
  --output outputs/ai-cfd-solver/workbench-results/my-comparison
```

**Transient.** Select a circular cylinder, hexagonal prism, water column released against a baffle, or tank with rising air pockets, then press **开始推进**. Each model advances its previous predicted state on the GPU. Pause and scrub the timeline to inspect any frame from the current run. **回放历史** plays the decoded snapshots on their physical timeline. At the newest frame it starts from the earliest available frame. **继续推进** always resumes from the newest model state, including during playback. The cylinder starts from an observed CFD field at 8.00 s. Select **涡核旋转强度** to inspect its alternating wake cores. The hexagonal prism inlet ramp lasts 20 steps and the final control repeats thereafter. Its base training trajectories cover 120 steps (2.4 s). The viewport marks later times as extrapolation.

The workbench keeps the latest 121 expanded fields in memory for display and time averaging. Older snapshots use temporary browser-local file storage. If that storage is unavailable, the timeline retains the latest 121 frames and shows the reduced history range. Reloading, restarting from the initial state or changing scenes starts a new history.

The water–air presets display the existing predicted water fraction on slices and as a three-dimensional 0.5 isosurface. Pressure is in Pa. Both presets pause after 40 steps. The shared diffusion checkpoint has no water-fraction supervision. [Shared decoder evaluation](../../../../outputs/ai-cfd-solver/shared-field-decoder/README.md)

**Steady.** Select a finite block or splitter plate. Geometry and operating conditions initialize the high-dimensional state. The coordinate projection and shared diffusion graph produce velocity and pressure. Each scene shows one prediction. A CFD archive with the same case hash and ordered cell lattice can supply a reference on the same velocity and pressure scales. **与 CFD 的差值** shows the AI prediction minus CFD at the current slice. The footer reports the prediction time and maximum change in section flux relative to the inlet, estimated from cell-centered axial velocity.

### Shared diffusion decoder

The one ONNX graph conditions on the coarse coordinate projection, its six fluid neighbours, the normalized coordinates, phase and case scales. It produces the exposed velocity and pressure. Only the transient model state feeds the following step. The current shared weights regress the cylinder, hexagonal prism and steady comparisons. [Shared decoder measurements](../../../../outputs/ai-cfd-solver/shared-field-decoder/README.md)

Both modes support signed axial velocity, speed, pressure coefficient, XY/XZ/YZ slices, streamlines and particles. The trajectory checkpoint has supervision for volume velocity and Cp. Its wall shear, Cd and Cl are unlabelled.

Expand the controls to query the cell containing a physical (x, y, z) in metres. The output includes the actual sampled cell centre, u/v/w in m/s and Cp. Pausing enables a trapezoidal average of the decoded velocity components and Cp from the oldest retained frame to the selected frame. Slices, streamlines, tracer advection and probes then use the same averaged field. Resuming switches back to instantaneous fields. A steady field is its own time average.

The cylinder and hexagonal prism display the original CFD STL in metres. The viewport cuts that surface at the selected plane and interpolates the slice colours from decoded fluid samples. The AI sampling lattice supplies probes and tracer integration. The optional slice grid shows the sampling cells. A preset with only a solid mask uses its exposed cell faces for geometry.

For a development case list, pass repeated `--transient BUNDLE` and/or `--steady CASE.json`. Lattice bundles export `decoder_single.onnx` alongside their step graph. For modal bundles, `--physical-decoder DIR` locates `DIR/<bundle-name>/basis.f32` and its manifest. For mixed directories pass `--gallery FILE.json` with `bundle` and optional `readouts` paths relative to that file. The same packaged diffusion graph applies to the whole list. For a custom steady case, supply the compatible `--steady-model DIR`. Use `--ort DIR` for the matching ONNX Runtime Web distribution.

A gallery entry may also declare `surface` with a binary STL `file` in metres and its `sha256`. Match its coordinates to the bound CFD case including placement.

Run the timing and visible-workbench checks locally with the server running. To score the C geometry holdouts, serve their matching bundles with `--transient` before capturing the fields.

```sh
tools=.agents/skills/ai-cfd-solver/scripts/trajectory_webgpu
node "$tools/live_benchmark.mjs" http://127.0.0.1:50620/ output/live --all-frames --audit-feedback
node "$tools/workbench_acceptance.mjs" http://127.0.0.1:50620/ output/workbench
```

The feedback audit compares latent states with intermediate decoding skipped and then compares the decoded field when both runs query the same state. Native VTI files used by the scorer stay on the evaluation machine. Match controls, masks, cells and times when scoring. Acceptance times visible updates including postprocessing and rendering. Standalone timing includes the shared diffusion inference and synchronized field readback.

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
