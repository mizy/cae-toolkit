# 3D workbench release and playback

From the repository root, start the [local AI CFD workbench](http://127.0.0.1:50620/).

```sh
node .agents/skills/ai-cfd-solver/scripts/trajectory_webgpu/serve_workbench.mjs
```

The page uses the same shell and internal layout as the lightweight CFD workbench. Opening `/` shows the searchable and category-filtered **案例库** home page. Choosing a published scene enters a single-case workspace through `?scene=`, with the active case in the shell and **案例库** linking home. Shared presets that have no published AI field open a case explanation page through `?preset=` and list related scenes. Direct viewer links such as `?mode=transient&case=comsol-001` still work.

The only product difference from the solver workbench is the engine behind the case page: this one runs a shared AI predictor and exposes **重算**, while the lightweight CFD page runs Rust + WebGPU iterations.

A paired case opens in **并排对照**. The left pane is the standard reference and the right pane is the AI prediction. The AI pane drives the shared camera. Both panes use the same slice, physical time and reference color scale. **差值** draws AI minus reference on a separate signed scale. The case header carries the case name, status, metrics, **算例** selector, analysis mode, comparison mode, variant and **重算**. The viewport toolbar uses the same **案例 / 边界条件 / 求解方式 / 后处理 / 结果** dock buttons as the solver workbench, with draggable glass panels. Double-click a panel header to reset its position. The bottom strip reports physical time, maximum speed, slice position and inference latency. **重算** is enabled for a live binding. The Poiseuille cases include steady and startup analytical playback with the AI pane labeled unavailable.

The default release uses one density-warped checkpoint with 24,576 sites and 160 channels for both live modes. The browser shares the ONNX step and coordinate-query sessions across scene switches. The step returns a candidate state for the next physical step, a diffusion-refined state for field queries, and a per-site confidence gate. The published gate scale is 0.6. [Architecture baseline](architecture.md) · [Release manifest](../scripts/trajectory_webgpu/current.json)

- [实时非稳态 · COMSOL 001](http://127.0.0.1:50620/?mode=transient&case=comsol-001) is first in the live list. Its two-dimensional CFD reference has alternating wake vortices. COMSOL 003 remains available as the smaller cylinder with a weakly fluctuating reference in this window. Both start at 2.40 s and advance at 0.02 s per step. Select **同工况 CFD 参考** on the same slice and timeline through 4.40 s. **回放历史** reads previously decoded fields and **继续推进** resumes from the latest candidate state.
- [实时稳态 · AeroZoo 2201](http://127.0.0.1:50620/?mode=steady&case=aerozoo-2201) runs once on selection. Select **同工况 CFD 参考** or **与 CFD 的差值** for the OpenFOAM field on the same grid. The viewer uses the archive's original coordinates. The inlet is on the high-Y face, with flow toward −Y.
- **AI 归档** and **CFD 参考** open the fields published in `current.json`. The timeline plays at the archive's cadence, with scrubbing, stepping and time averages.

The workbench retains the latest 121 expanded live fields in memory. Older snapshots from the same run use temporary browser-local storage when supported. Reloading or recomputing creates a new history. **后处理** opens the slice, quantity, streamlines, particles and probe controls; **结果** exposes the current metric, latency, wet-point count, predicted frame count and physical time. The 2026-12-10 glass pass uses one aurora-glass palette across the catalogue, preset pages, case header, dock windows, transport strip and statistics, with matching light-mode catalogue styling. [Browser verification](../../../../outputs/ai-cfd-solver/corpus-expand-20261210/browser-shell-glass.json)

## Compare the released model with independent fields

The published 35° expansion and square wake use the same cells, color scale and pressure datum for the released AI and the independent stationary NGSolve solutions. The AI field is integrated with the same 3×3 Gauss quadrature as the reference over complete fluid cells. The square and the Flow360 finite block use the shared boundary encoding for slip and periodic faces. The Poiseuille cards show the steady analytical field while the released condition vector lacks an inlet-pressure value. Archived comparison results are generated on the local CPU with the verified release ONNX graphs.

```sh
root=outputs/ai-cfd-solver
run=$root/field-diffusion-comparison-20261210
archives=$root/workbench-results
PYTHONPATH=.agents/skills/ai-cfd-solver/scripts .venv/bin/python \
  .agents/skills/ai-cfd-solver/scripts/trajectory_webgpu/evaluate_case_library.py \
  "$run/transient/latent.pt" "$run/workbench" "$root/latent-loop-20261209/aligned/data" \
  "$archives" "$archives" "$archives/case-library/evaluation.json" \
  --windsor "$root/joint-corpus-20261209/data/train-flow360-flow360-windsor.npz" "$run/reference" \
  --ahmed-case outputs/lightweight-cfd/ahmed35-validation/foam-bisect-i8D2sU/foam-1/returned/result/all/case/case.foam
```

## Generate the shared live release

Use the expanded-corpus checkpoint for both modes. The display export binds the verified graphs to the registered reference archives.

```sh
export PYTHONPATH=.agents/skills/ai-cfd-solver/scripts
run=outputs/ai-cfd-solver/corpus-expand-20261210
prepared=outputs/ai-cfd-solver/latent-loop-20261209/aligned/data
python -m latent_loop.export "$run/result/latent.pt" "$run/release-graphs" \
  "$prepared/test-comsol-001.npz" "$prepared/valid-aerozoo-lattice22-2201.npz" --gate-scale 0.6
python -m latent_loop.export_workbench "$run/result/latent.pt" "$run/release-graphs" \
  "$prepared" "$run/workbench" --archives outputs/ai-cfd-solver/workbench-results \
  --comsol outputs/ai-cfd-solver/public-cfd-20261207/raw/test
```

To activate a regenerated bundle, set `live.directory` and its `bundle.json` SHA-256 in `current.json`, then restart the server. The server verifies both graph hashes. [Expanded release verification](../../../../outputs/ai-cfd-solver/corpus-expand-20261210/browser.json)

## Register another saved result

The solver skill runs the numerical or AI prediction and produces the files to read. For accepted uniform lightweight CFD VTI snapshots, pass them in physical time order.

```sh
tools=.agents/skills/ai-cfd-solver/scripts/trajectory_webgpu
python "$tools/pack_workbench_result.py" vti CASE/001.vti CASE/002.vti \
  --name '新案例' --output outputs/ai-cfd-solver/workbench-results/my-case
node "$tools/serve_workbench.mjs" --result outputs/ai-cfd-solver/workbench-results/my-case --port 50621
```

A single snapshot works as a single-frame result. Optionally give `--surface MODEL.stl` with a binary surface in metres in the same coordinate frame. Repeated `--result CASE_DIRECTORY` options replace the result-library list for a development session while the live cases continue to use the shared latent model. For publication, add a `workbench.results` entry in `current.json` with a stable `id`, a display `name`, the selected `prediction` series ID, and a `referenceName` when the archive has a reference. Set `archive` when the archive folder name differs from `id`.

For archived AI and reference arrays on the same structured display coordinates, pack the series in one archive. Each series uses frame, wet point and channel order. The grid JSON defines the times or `--time-key` reads them from the archive. Channel order is u, v, w and pressure, with an additional water fraction for water–air. Velocity follows the scale in `view.json`.

```sh
python "$tools/pack_workbench_result.py" grid CASE/view.json CASE/wet-indices.u32 CASE/predictions.npz \
  --series reference 'CFD 参考' CFD --series candidate 'AI 预测' predicted \
  --reference reference --time-key times --name 'AI 与 CFD 对比' \
  --output outputs/ai-cfd-solver/workbench-results/my-comparison
```

## Runtime boundary

The active workbench has one inference path. Every live case binds the shared candidate-state step graph and coordinate-query diffusion graph from `current.json`. Historical checkpoints and decoders remain available in archived result fields and reproduction notes, and are not selectable as live workbench backends.
