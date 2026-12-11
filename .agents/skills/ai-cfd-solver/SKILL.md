---
name: ai-cfd-solver
description: Train and query one shared steady and transient AI CFD surrogate. Advance a spatial candidate state, refine the query state with conditional latent diffusion, and decode velocity and pressure at physical coordinates.
---

# AI CFD solver

The [architecture baseline](references/architecture.md) defines one model for steady and transient inference. Fixed geometry, boundary conditions and operating conditions share an encoder. The predictor estimates a candidate high-dimensional field. Transient runs carry the candidate `next_state` into the next physical step. A two-step conditional diffuser produces `query_state` for decoding velocity and pressure at requested coordinates. Steady inference uses the same weights and executes one prediction from a zero state.

Training proceeds through the separate [steady, transient and multiphase gates](references/training-stages.md). Complete the steady geometry-held-out gate before optimizing transient rollouts or multiphase fields.

## Prepare, train, evaluate and export

Install `requirements.txt` and put this skill's `scripts` directory on `PYTHONPATH`.

- `python -m latent_loop.data` prepares the registered COMSOL, AeroZoo and Flow360 archives, including their operating conditions, partitions and observation masks.
- `python -m latent_loop.train train` fits one shared checkpoint. Joint rollout training feeds back the candidate state.
- `python -m latent_loop.train evaluate` measures the physical fields and temporal probes at held-out coordinates and time windows. Both the candidate-only diagnostic and the diffusion readout use the same candidate trajectory.
- `python -m latent_loop.export` exports the shared step and query graphs. The ONNX step emits `next_state` for feedback and `query_state` for the coordinate decoder.
- Use `python -m latent_loop.fit_density` to fit the geometry-conditioned spatial density before training a warped field. See [density-driven coordinates](references/density-warp.md) for case binding, arbitrary queries and workbench export.
- Use `--profile diagnostic` with data preparation and training for the reduced S configuration. `python -m latent_loop.diagnostic audit` checks feedback identity, query separation, gradient ownership and short rollout finiteness before a C-profile accuracy run.

[Network and interface](scripts/latent_loop/network.py) · [Training and WebGPU evidence](../../../outputs/ai-cfd-solver/latent-loop-20261209/README.md)

## Training data sources

- The local prepared field corpus lives at `datasets/ai-cfd-solver/joint-corpus-20261209/data`. Raw CFD, measurement archives and retained historical inputs live under `datasets/ai-cfd-solver/`. Use `outputs/` for disposable run products. Published models, the workbench runtime and saved results live under `artifacts/ai-cfd-solver/`.
- For new steady and unsteady field models, prefer physical measurements and converged fields from Flow360 or an established CFD benchmark. Record measured and simulated labels separately, with their geometry, operating conditions, and measurement or solver settings.
- Use experimental labels at the observed coordinates and for the observed channels. Preserve the measurement mask. Use time-ordered measurements or solver snapshots with known time steps to train next-frame prediction. Hold out complete geometries or operating conditions for evaluation.
- Use lightweight CFD data for integration checks and reproducing existing runs. Reassess its use as training data after comparing the target fields with measurements or an established CFD solver under matched conditions.
- For WindsorML, use the v2 `geometry` split for geometry extrapolation. It has 239 training runs, 34 validation runs and 71 test runs. Keep the validation cases for model selection and the test cases for final scoring.

## Workbench operations

From this skill directory, run `node scripts/trajectory_webgpu/serve_workbench.mjs` and open the [local flow workbench](http://127.0.0.1:50620/). The live modes share the architecture baseline's checkpoint. The result library plays archived predictions. See the [workbench runbook](references/trajectory-webgpu.md) for release export, scene registration, playback and field inspection.

## Experiment records

Development measurements and instructions for reproducing historical checkpoints are indexed in the [experiment history](references/journey.md).
