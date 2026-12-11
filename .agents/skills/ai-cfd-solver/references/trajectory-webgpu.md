# AI CFD workbench release and playback

From the repository root, start the [local AI CFD workbench](http://127.0.0.1:50620/).

```sh
node .agents/skills/ai-cfd-solver/scripts/trajectory_webgpu/serve_workbench.mjs
```

The page uses the same shell and internal layout as the lightweight CFD workbench. Opening `/` shows the searchable and category-filtered **案例库** home page. Choosing a published scene enters a single-case workspace through `?scene=`, with the active case in the shell and **案例库** linking home. Shared presets open their original experiment, benchmark or lightweight CFD views inside the workbench through `?preset=`. The case cards identify the source. Direct viewer links such as `?mode=transient&case=comsol-001` still work.

The MIT square cylinder offers an archived AI mean-velocity comparison on valid MIT PIV points. **实验 · DNS · 相位** opens the independent DNS and the 24 experimental phase averages. The phases are averaged over shedding cycles and use a phase axis. The shared checkpoint uses the published DNS box with generic encodings for spanwise periodicity and the outlet buffer. To regenerate the archived comparison and its checkpoint and metric record, run `evaluate_case_library.py` with `--mit-square-only`.

The workbench uses one case page with a shared header, command bar, timeline and result panels. The case name and dimension sit next to the logo. Choose another case from **案例库**. **运行** stays at the right of **案例库** in the page header and triggers AI prediction for cases with a live binding. **工况** shows boundary conditions, read-only case information and prediction settings. **后处理** opens beside the flow view on wide screens and below it on narrow screens. **结果** shows comparisons, timings and frame counts on demand. Drag a panel or probe by its title. Double-click the title or press Home with the title focused to reset its position.

- **一维** plots a velocity or pressure profile along the physical coordinate. Poiseuille offers steady and startup analytical fields. The startup view overlays the matched steady analytical profile and provides a movable height probe.
- **二维** stacks the reference and AI fields in the XY plane with a common physical scale. Zoom and point probes apply to both views. The transient probe plots the sampled transverse velocity over the frames available from each source.
- **三维** places the reference on the left and AI on the right. The two views share a slice, color scale and, by default, camera. **差值** displays AI minus reference. Geometry, particles, streamlines and slices can be selected in **后处理**.

The default release uses one density-warped checkpoint with 24,576 sites and 160 channels for both live modes. The browser shares the ONNX step and coordinate-query sessions across scene switches. The step returns a candidate state for the next physical step, a diffusion-refined state for field queries, and a per-site confidence gate. The published gate scale is 0.6. [Architecture baseline](architecture.md) · [Release manifest](../scripts/trajectory_webgpu/current.json)

- [实时非稳态 · COMSOL 001](http://127.0.0.1:50620/?mode=transient&case=comsol-001) is first in the live list. Its two-dimensional CFD reference has alternating wake vortices. COMSOL 003 remains available as the smaller cylinder with a weakly fluctuating reference in this window. Both start at 2.40 s and advance at 0.02 s per step. Select **同工况 CFD 参考** on the same slice and timeline through 4.40 s. **回放历史** reads previously decoded fields and **继续推进** resumes from the latest candidate state.
- [实时稳态 · AeroZoo 2201](http://127.0.0.1:50620/?mode=steady&case=aerozoo-2201) runs once on selection. Select **同工况 CFD 参考** or **与 CFD 的差值** for the OpenFOAM field on the same grid. The viewer uses the archive's original coordinates. The inlet is on the high-Y face, with flow toward −Y.
- **AI 归档** and **CFD 参考** open the fields published in `current.json`. The timeline plays at the archive's cadence, with scrubbing, stepping and time averages.

**运行** recomputes the selected mode. A completed steady field or transient sequence replaces the last AI result for that case and mode. The workbench reopens that result after a refresh. Each completed run is an independent binary under `artifacts/ai-cfd-solver/workbench-predictions/`, keyed by the model and case binding. The source archives retain their AI baselines and reference fields. The release manifest selects `artifacts/ai-cfd-solver/` for browser assets and `datasets/ai-cfd-solver/` holds the training and validation data used to rebuild them.

The paired release covers COMSOL 001/003, AeroZoo 0509/1382/2201, the Flow360 finite-span block and Windsor underbody, Ahmed 35°, MIT square, planar ramp and planar square. COMSOL transient runs predict through the reference time window. The COMSOL steady comparisons show the time-weighted mean of that CFD window. The other new transient modes use a quiescent initial observation and predict 16 steps at fixed conditions. Their archives provide mean or steady references, so the transient views open as AI-only. Poiseuille pressure driving, heat transfer, VOF and particle transport still require model inputs or outputs that the released predictor lacks.

The live preview retains the latest 121 expanded fields in memory. Older snapshots from the same preview use temporary browser-local storage when supported. **后处理** opens the slice, quantity, streamlines, particles and probe controls. **结果** exposes the current metric, latency, wet-point count, predicted frame count and physical time. [Browser verification](../../../../artifacts/ai-cfd-solver/workbench-results/case-library/paired-run-acceptance.json)

## Compare the released model with independent fields

The published 35° expansion and square wake use the same cells, color scale and pressure datum for the released AI and the independent stationary NGSolve solutions. The AI field is integrated with the same 3×3 Gauss quadrature as the reference over complete fluid cells. The square and the Flow360 finite block use the shared boundary encoding for slip and periodic faces. The Poiseuille cards show the steady analytical field while the released condition vector lacks an inlet-pressure value. Archived comparison results are generated on the local CPU with the verified release ONNX graphs.

```sh
data=datasets/ai-cfd-solver
root=artifacts/ai-cfd-solver
run=$root/corpus-expand-20261210
archives=$root/workbench-results
PYTHONPATH=.agents/skills/ai-cfd-solver/scripts .venv/bin/python \
  .agents/skills/ai-cfd-solver/scripts/trajectory_webgpu/evaluate_case_library.py \
  "$run/result/latent.pt" "$run/workbench-paired" "$data/latent-loop-20261209/aligned/data" \
  "$archives" "$archives" "$archives/case-library/evaluation.json" \
  --windsor "$data/joint-corpus-20261209/data/train-flow360-flow360-windsor.npz" "$data/field-diffusion-comparison-20261210/reference" \
  --ahmed-case "$data/external/ahmed35-openfoam/returned/result/all/case/case.foam"
```

## Generate the shared live release

Use the expanded-corpus checkpoint for both modes. The display export binds the verified graphs to the registered reference archives.

```sh
export PYTHONPATH=.agents/skills/ai-cfd-solver/scripts
run=artifacts/ai-cfd-solver/corpus-expand-20261210
prepared=datasets/ai-cfd-solver/latent-loop-20261209/aligned/data
python -m latent_loop.export "$run/result/latent.pt" "$run/release-graphs" \
  "$prepared/test-comsol-001.npz" "$prepared/valid-aerozoo-lattice22-2201.npz" --gate-scale 0.6
python -m latent_loop.export_workbench "$run/result/latent.pt" "$run/release-graphs" \
  "$prepared" "$run/workbench" --archives artifacts/ai-cfd-solver/workbench-results \
  --comsol datasets/ai-cfd-solver/public-cfd-20261207/raw/test
```

Use `--case ID:PREPARED:ARCHIVE` or `--display-case ID:NPZ:ARCHIVE` to bind additional display grids. Add `--paired ID:SCENE_ID:LENGTH_M` for each second mode. The characteristic length supplies the physical time step when the source is steady. `--windsor-cut PREPARED REFERENCE_DIRECTORY` adds the independent Flow360 underbody sampling plane. To activate a regenerated bundle, set `live.directory` relative to `storageDirectory`, the `bundle.json` SHA-256 and all case names in `current.json`, then restart the server. The server verifies both graph hashes. [Expanded release verification](../../../../artifacts/ai-cfd-solver/corpus-expand-20261210/browser.json)

## Register another saved result

The solver skill runs the numerical or AI prediction and produces the files to read. For accepted uniform lightweight CFD VTI snapshots, pass them in physical time order.

```sh
tools=.agents/skills/ai-cfd-solver/scripts/trajectory_webgpu
python "$tools/pack_workbench_result.py" vti CASE/001.vti CASE/002.vti \
  --name '新案例' --output artifacts/ai-cfd-solver/workbench-results/my-case
node "$tools/serve_workbench.mjs" --result artifacts/ai-cfd-solver/workbench-results/my-case --port 50621
```

A single snapshot works as a single-frame result. Optionally give `--surface MODEL.stl` with a binary surface in metres in the same coordinate frame. Repeated `--result CASE_DIRECTORY` options replace the result-library list for a development session while the live cases continue to use the shared latent model. For publication, add a `workbench.results` entry in `current.json` with a stable `id`, a display `name`, the selected `prediction` series ID, and a `referenceName` when the archive has a reference. Set `archive` when the archive folder name differs from `id`.

For archived AI and reference arrays on the same structured display coordinates, pack the series in one archive. Each series uses frame, wet point and channel order. The grid JSON defines the times or `--time-key` reads them from the archive. Channel order is u, v, w and pressure, with an additional water fraction for water–air. Velocity follows the scale in `view.json`.

```sh
python "$tools/pack_workbench_result.py" grid CASE/view.json CASE/wet-indices.u32 CASE/predictions.npz \
  --series reference 'CFD 参考' CFD --series candidate 'AI 预测' predicted \
  --reference reference --time-key times --name 'AI 与 CFD 对比' \
  --output artifacts/ai-cfd-solver/workbench-results/my-comparison
```

## Runtime boundary

The active workbench has one inference path. Every live case binds the shared candidate-state step graph and coordinate-query diffusion graph from `current.json`. Historical checkpoints and decoders remain available in archived result fields and reproduction notes, and are not selectable as live workbench backends.
