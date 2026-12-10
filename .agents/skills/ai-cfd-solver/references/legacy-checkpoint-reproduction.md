# 归档 · 旧检查点与实验复现

此文档仅用于保留历史实验结果和检查点来源。其中的旧工作台命令不属于当前服务器、浏览器查看器或发布清单。生产入口见 [工作台运行说明](trajectory-webgpu.md)，后续训练与推理架构见 [AI CFD 架构基准](architecture.md)。命令的工作目录沿用各节说明。

## Steady field prediction for lightweight MAC

Use `ai_cfd.py add-mac-feedback` to register an accepted field in a geometry-partitioned corpus, `fit-mac-steady` to fine-tune a sampled-boundary LatentSolver trajectory checkpoint, and `export-mac-steady` to export the encoder and field decoder to ONNX for the browser. The optional export dependency is ONNX. The initial general-field checkpoint and browser graphs are in `assets/mac-steady-v1`. They predict velocities and pressure from a uniform Cartesian voxel case and its operating conditions. The [bridge instructions](../../lightweight-cfd/scripts/field-feedback/README.md) cover direct inference, MAC correction, feedback and the native path. [Measured scope and held-out geometries](../../lightweight-cfd/benchmarks/ai-cfd-general-field.md)

Use `boundary_profile: "external-freestream"` for the isolated-body steady preset with uniform +X freestream and a solid entirely inside the physical box. Pair it with a checkpoint exported for that profile. Surface inputs distinguish body walls from the six farfield faces. Local decoding retains distance to the body and the physical box independently. An optional `query_window` with cell-index `offset` and `grid_cells` crops the queries inside that box without introducing new boundaries. Evaluate edge acceleration outside the decoder's freestream transition and hold out spatial blocks there. [Isolated block reference, training and local WebGPU verification](../../../../outputs/ai-cfd-solver/open-block-wide-20261208/README.md)

## Run a small analytical example

From this skill directory, using Python with `requirements.txt` installed:

```sh
python scripts/ai_cfd.py channel /tmp/ai-cfd/train.npz --height 1.0 --amplitude 0.55
python scripts/ai_cfd.py channel /tmp/ai-cfd/test.npz --height 0.92 --amplitude 0.4
python scripts/ai_cfd.py train /tmp/ai-cfd/train.npz --checkpoint /tmp/ai-cfd/model.pt --epochs 30
python scripts/ai_cfd.py predict /tmp/ai-cfd/model.pt /tmp/ai-cfd/test.npz --window 1 5 --output /tmp/ai-cfd/prediction.npz
```

Pass multiple training cases as positional paths. Use whole held-out geometries or operating conditions for evaluation. The JSON prediction summary includes nondimensional RMSE and future-frame errors per component against holding the initial reference fixed. The bundled channel generator uses an exact transient parallel-plate solution with streamwise pressure drop, periodic velocity and a lower-wall force surface. The reported loads refer to that plate.

## Pretrain with operating-point Cd and Cl

Run these commands from the repository root with PyVista, NumPy and PyTorch installed. The mesh preparation step resolves the historical catalogue's STL/VTP sources, including full wheel assemblies and mirrored half aircraft. It takes area-weighted samples directly on triangles, with normals from the source winding. The model sees a body-centred encoding box and load surface. The 26 catalogue records with unknown reference area use a reserved zero in the static readout input.

```sh
scripts=.agents/skills/ai-cfd-solver/scripts
manifest=outputs/vehicle-label-completion-20261116/joint/prepared/dataset.json
run=outputs/ai-cfd-solver/mesh-coeff-pretrain
python "$scripts/prepare_coefficient_meshes.py" "$manifest" --source-root outputs --output "$run/meshes" --samples 256
python "$scripts/coefficient_pretrain.py" train "$manifest" --meshes "$run/meshes" --output "$run/seed42" --epochs 80 --threads 3
python "$scripts/coefficient_pretrain.py" predict "$manifest" --meshes "$run/meshes" --checkpoint "$run/seed42/best.pt" --case-id ahmedml__ahmedml-run-1
```

Each catalogue row supervises its available operating-point coefficients. Geometry, low-rank adaptation, spatial attention and the shared load decoder receive gradients. The static path requires no flow observations or timestamps. Missing targets stay masked. Per-source and pooled scores are in `report.json`, and `predictions.csv` preserves case IDs and splits. Choose a fresh training output directory for another run.

To pretrain on a known fluid domain, pass `--domain-bounds XMIN YMIN ZMIN XMAX YMAX ZMAX` to the static training command in the normalized mesh frame. The box must contain all selected geometries and draws. Legacy coefficient-only catalogues default to their cached body boxes. For trajectory training, pass `--init-checkpoint "$run/seed42/best.pt"` to `ai_cfd.py train`. The trajectory supplies its own domain. Use `--side` to change the lattice resolution during transfer. The shared layers retain their learned weights. CFD field and time-series targets are needed to assess field accuracy and dynamics.

For per-epoch surface resampling, run `prepare_surface_draws.py "$manifest" --source-root outputs --output "$cache" --samples 1024 --epochs 80`. Use that cache with `coefficient_pretrain.py train "$manifest" --meshes "$cache" --resample --validation-only --epochs 80 --output "$fit"`. Each epoch uses fresh barycentric points on area-selected native triangles. Both the lattice input and the load probes change. Repeated operating points on a geometry share the epoch's draw. The cache contains the train and validation partitions. Validation checkpoint selection always uses the canonical draw.

The paired 256/1,024-point wheel experiment uses six fixed validation draws and a fixed-256 control. `evaluate_surface_resampling.py` checks that the three runs share initialization, sample order and label exposure, then exports per-wheel predictions, within-wheel differences and rank correlations.

## Historical trajectory model and geometry encoder

1. **Encode geometry and bind the case.** With a native triangle grid, `model.geometry_encoder(grid)` returns geometry-only coarse and fine features. `model.bind(case, geometry_code=code)` conditions the field lattice and low-rank factors on this code, boundary types, domain and operating conditions. Omit the keyword to encode the grid at bind time. The bound network serves every frame. Sample-only archives use the original quadrature-based path when training in auto mode.
2. **Evolve the field.** `network.start(initial_condition)` encodes a declared uniform start or sampled flow into a frame with latent state `Z[side³, width]`. Each site stores a learned feature vector. `width` determines the number of features per site and `side` determines the spatial spacing for a given domain. Each `frame.step(dt, controls)` returns a new frame. Inside a step, stacked layers mix eight neighboring sites by multihead attention, exchange information across coarse cells and broadcast it locally. Rollout feeds the resulting state into the next step.
3. **Read physical outputs.** A point, a broadcast slice grid and an array of surface points use the same coordinate decoder. It interpolates the latent and geometry features, adds the relative vector and distance to a nearby boundary quadrature sample, its normal and boundary type, then reads the physical channels. Volume and wall pressure share weights. Wall shear can select a named patch at touching surfaces. The learned Cd/Cl head attends to latent features on the selected load surface. Window averages use the time-weighted trapezoidal mean of the decoded physical values.

### Adaptive geometry from native triangles

`prepare_geometry.py` embeds the numeric geometry grid in a trajectory case with physical wall patches. For coefficient catalogues, pass `--geometry-grid grid.json` to `prepare_coefficient_meshes.py` or `prepare_surface_draws.py` with a fresh cache directory. Both use the same native triangle assembly, including mirrored components. An example grid file in body-length units is:

```json
{"bounds":[[-0.6,-0.33,-0.1],[0.6,0.33,0.42]],"coarse_size":0.1,"ratio":4,"tolerance":0.0125}
```

Choose bounds that contain the actual assembly. To compare shape variants, reuse the same physical frame and grid file. A catalogue accepts `frame_origin_m` in its canonical oriented axes and `frame_length_m` as a pair. Clearance is added after applying this transform. The default catalogue convention centers and scales each assembly separately. Case coordinates instead use the supplier's frame and length reference.

The coarse grid covers the geometry box. For each intersected cell, the preprocessor tests a local tangent-plane approximation against distances to the original triangles. A finite lattice of probes on the plane checks for open edges and gaps. Additional volume probes check bends and nearby sheets. Only cells exceeding the configured distance tolerance produce a block of `ratio³` fine cells. Both levels store a truncated unsigned distance, an intersection flag, inside/outside sign and validity, nearest-point offset and an unoriented normal tensor. Signs default to unknown. These finite probes have a resolution limit: evaluate the narrowest openings of interest at the chosen spacing and tolerance.

The encoder applies local attention within windows of at most four fine cells per axis. It shifts the second window by half its width and passes child means and feature variations to their parent. A global Transformer mixes the coarse cells. Its attention cost grows quadratically with the coarse token count. The output retains the integer parent/child address for coordinate lookup. Once weights are frozen the same code can be passed to multiple cases or operating points. Training caches only the weight-independent input.

The field-side reader uses two rounds of cross-attention during static coefficient prediction and each physical step. It selects up to four coarse regions per round using its current state, reads their available child features and updates that state. Flat regions remain selectable. Coordinate queries also read the owning coarse cell and its local child when present. The state advances once per physical step.

Both training CLIs accept `--geometry auto|adaptive|sampled`. Auto selects adaptive for prepared grids and sampled for historical point-only inputs. Adaptive checkpoints require the corresponding native geometry cache at inference. Legacy V1/V2 checkpoints retain their original path. When transferring sampled coefficient weights to a grid-equipped trajectory, the new geometry encoder and reader start with freshly initialized parameters.

For full-catalogue static training on Apple Silicon, the coefficient trainer accepts `--device mps`. Use `--batch 32 --microbatch 4` to retain one optimizer update per 32 records while limiting live geometry activations. With `--resume`, a matching run can restart from its last completed epoch, including optimizer state and validation selection. A native grid stays fixed across surface draws. Six-draw wheel variation therefore measures sensitivity to load quadrature. Report wheel ranking alongside this metric to check whether the model distinguishes geometries.

The C++ executable can train adaptive Cd/Cl from epoch one or continue a saved checkpoint. Training, validation and wheel-draw predictions use Metal on Apple Silicon or CUDA on Linux, one host compute thread and a configurable process CPU budget. See the [native training instructions](native-coefficient-training.md) for data conversion, startup and results.

## Historical volume-model training

To reproduce the released model's lightweight CFD corpus or check integration, use `scripts/build_voxel_corpus.py` to build geometry-partitioned transient data. Train the trajectory model with `ai_cfd.py train`; its velocity and inter-frame loss weights are `--volume-velocity-weight` and `--volume-time-weight`. Fit the physical decoder with `scripts/fit_field_diffusion.py` on frozen free-running training trajectories. Archived native `ai_cfd.py predict` runs use an explicitly supplied `--field-decoder WEIGHTS`, support arbitrary wet coordinates and record the decoder weights hash and sampling seed in the NPZ. Automatic release-decoder selection has been removed from the active command.

For a steady MAC case, `scripts/mac/diffusion_steady.py` learns a single geometry- and operating-condition-dependent latent correction. Decoding the corrected latent yields the same four physical volume channels. See the [steady correction protocol](diffusion-steady.md).

## Reproduce the case-bound physical diffusion experiment

On the training host, point TRAINING_DIR at the ten training trajectories only. The weights are tied to their frozen base checkpoint digest. The default fit uses 2,400 optimizer updates.

```sh
scripts=.agents/skills/ai-cfd-solver/scripts
python "$scripts/fit_field_diffusion.py" TRAINING_DIR/*.npz --base CHECKPOINT.pt --base-sha256 BASE_SHA256 --output FIELD_DECODER.pt --device cuda
```

## Query historical trajectory checkpoints

With the skill's `scripts` directory on the Python path, coordinates, times, controls and outputs use the case reference scales.

```python
import torch
from case_data import read_case
from latent_solver import LatentSolver

case = read_case("channel.npz")
model = LatentSolver.from_checkpoint("model.pt")
with torch.inference_mode():
    network = model.bind(case)
    initial = (
        case["initial_uniform"]
        if "initial_uniform" in case
        else (case["initial_xyz"], case["initial_values"])
    )
    field = network.start(initial)
    u = field(0.5, 0.3, 0.2, "velocity")
    x = torch.linspace(0.1, 1.9, 32)[:, None]
    y = torch.linspace(0.1, 0.9, 16)[None, :]
    section_cp = field(x, y, 0.2, "Cp")  # [32, 16]
    tau = field(x, y, 0.0, "wallShearStress", patch="body")
    cd, cl = field.loads()
    for dt, controls in zip(case["times"].diff(), case["controls"]):
        field = field.step(dt, controls)
```

`"pressure"` aliases nondimensional `"Cp"`. Velocities and shear return three components. The default load surface is the case's `load_mask`. Named patches use the same reference area and axes. Accuracy of learned loads on individual parts requires labels or validation for those parts. Use `field.integrated_loads()` or CLI `predict --audit-loads` to independently integrate decoded Cp and shear and compare with direct Cd/Cl and available CFD loads.

The lattice covers the entire fluid-domain box at uniform spacing. Nearest-boundary distance is measured to the sampled quadrature sites. Coordinate density can be chosen independently of lattice resolution. The caller supplies valid fluid and wetted wall points. Training masks missing observations, including datasets with only a measured window mean. Loaded trajectory checkpoints expose unobserved instantaneous channels as NaN. V1 trajectory checkpoints retain their instantaneous readouts and compute window means using the V2 physical averaging rule. Wall tangency, conservation and long-rollout stability require independent checks. The [initial benchmark](initial-validation.md) records the earlier architecture's measured scope.

For convergence studies, pass held-out case paths with `train --validation ... --eval-every 20 --schedule cosine`. JSONL evaluation records cover the same future frames and coordinates at every checkpoint on each training and held-out case. They include component RMSE, change from the initial frame, and spanwise bias and spatial fluctuation errors. The cosine schedule reaches 1% of the starting rate after the final update.

The optional training penalties `--span-mean-weight` and `--span-fluctuation-weight` use uniformly sampled fluid points and apply to every training case in the run. The former softly favors small spatial mean w, the latter matches centered predicted and CFD w. For a verified constant-pressure/lift trajectory, `--invariant-weight` penalizes temporal readout drift. Alternatively train with `--invariant-readout` and declare `time_invariant_cp_cl=true` on compatible cases. Cp and Cl on the declared load surface then read the initial latent state. Velocity, wall shear and Cd continue reading the evolving state. See the [paired convergence experiments](convergence-and-invariants.md).

## Historical long-rollout training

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

## Workbench reproduction with historical checkpoints

Use an explicit case list in a separate workbench process. The default release uses the shared latent model.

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

The six values are the case's five step controls followed by its nondimensional time increment. Each new geometry or query coordinate list requires binding and exporting its step inputs and coordinate projection. The historical graph is pinned by [legacy-release.json](legacy-release.json). New step control values and longer rollouts use the existing bound case.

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

## Offline base-model hardware benchmark

```sh
node "$tools/benchmark.mjs" output/bundle --ort /path/to/onnxruntime-web/dist \
  --modes baseline,resident,capture,folded-capture,compact-capture \
  --rounds 20 --output output/browser.json --audit
python "$tools/native_benchmark.py" CHECKPOINT.pt CASE.npz \
  --backend mlx --rounds 20 --output output/mlx.json
```

The browser command uses Playwright and an installed hardware-enabled Chrome. Use `PLAYWRIGHT_MODULE` for an existing Playwright installation outside the project. The native command uses the optional `mlx` Python package. Browser timing starts with the case already bound, includes a synchronized result readback, and excludes scoring. The node audit and GPU timestamps are collected in a separate run. The MLX warm measurement likewise starts with a bound case and ends with a NumPy copy of the entire predicted field. The browser stage fields beginning with `submit_` measure host scheduling. GPU work can still be in flight until readback resolves.
