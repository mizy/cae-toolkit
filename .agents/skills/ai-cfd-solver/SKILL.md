---
name: ai-cfd-solver
description: Train and query an independent PyTorch surrogate for fixed-geometry unsteady incompressible flow. Evolve a spatial latent state, decode point, slice and wall fields or Cd/Cl, and average physical outputs over time.
---

# AI CFD solver

Use `scripts/ai_cfd.py` for training and inference. The CPU runtime uses NumPy, PyTorch and SciPy. The optional mesh and VTI preparation commands also use PyVista. Inputs are fixed geometry, a fluid-domain bounding box, boundary types, nondimensional operating conditions, an observed or declared initial flow and a sequence of step controls. See the units and data layout in the [case contract](references/case-format.md).

## Training data sources

- For new steady and unsteady field models, prefer physical measurements and converged fields from Flow360 or an established CFD benchmark. Record measured and simulated labels separately, with their geometry, operating conditions, and measurement or solver settings.
- Use experimental labels at the observed coordinates and for the observed channels. Preserve the measurement mask. Use time-ordered measurements or solver snapshots with known time steps to train next-frame prediction. Hold out complete geometries or operating conditions for evaluation.
- Use lightweight CFD data for integration checks and reproducing existing runs. Reassess its use as training data after comparing the target fields with measurements or an established CFD solver under matched conditions.
- For WindsorML, use the v2 `geometry` split for geometry extrapolation. It has 239 training runs, 34 validation runs and 71 test runs. Keep the validation cases for model selection and the test cases for final scoring. Current steady WebGPU models accept only `voxel_body` cases, so they cannot score the native Windsor STL surfaces without a geometry-capable field entry point.

## Steady field prediction for lightweight MAC

Use `ai_cfd.py add-mac-feedback` to register an accepted field in a geometry-partitioned corpus, `fit-mac-steady` to fine-tune a sampled-boundary LatentSolver trajectory checkpoint, and `export-mac-steady` to export the encoder and field decoder to ONNX for the browser. The optional export dependency is ONNX. The initial general-field checkpoint and browser graphs are in `assets/mac-steady-v1`. They predict velocities and pressure from a uniform Cartesian voxel case and its operating conditions. The [bridge instructions](../lightweight-cfd/scripts/field-feedback/README.md) cover direct inference, MAC correction, feedback and the native path. [Measured scope and held-out geometries](../lightweight-cfd/benchmarks/ai-cfd-general-field.md)

Use `boundary_profile: "external-freestream"` for the isolated-body steady preset with uniform +X freestream and a solid entirely inside the physical box. Pair it with a checkpoint exported for that profile. Surface inputs distinguish body walls from the six farfield faces. Local decoding retains distance to the body and the physical box independently. An optional `query_window` with cell-index `offset` and `grid_cells` crops the queries inside that box without introducing new boundaries. Evaluate edge acceleration outside the decoder's freestream transition and hold out spatial blocks there. [Isolated block reference, training and local WebGPU verification](../../../outputs/ai-cfd-solver/open-block-wide-20261208/README.md)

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

## Three model stages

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

The C++ executable can train adaptive Cd/Cl from epoch one or continue a saved checkpoint. Training, validation and wheel-draw predictions use Metal on Apple Silicon or CUDA on Linux, one host compute thread and a configurable process CPU budget. See the [native training instructions](references/native-coefficient-training.md) for data conversion, startup and results.

### Released volume prediction

The transient C training and evaluation bind adaptive geometry and advance one spatial latent state per physical step. The case-bound physical diffusion experiment reads the selected state at the same physical time and has volume labels only. The live workbench uses the shared graph described below. [C trajectory and diffusion training protocol](references/field-feedback-architecture-review.md)

To reproduce the released model's lightweight CFD corpus or check integration, use `scripts/build_voxel_corpus.py` to build geometry-partitioned transient data. Train the trajectory model with `ai_cfd.py train`; its velocity and inter-frame loss weights are `--volume-velocity-weight` and `--volume-time-weight`. Fit the physical decoder with `scripts/fit_field_diffusion.py` on frozen free-running training trajectories. Native `ai_cfd.py predict` uses the matching trained decoder for the release checkpoint, supports arbitrary wet coordinates and records the decoder weights hash and sampling seed in the NPZ. For training artifacts stored elsewhere, pass `--field-decoder WEIGHTS`.

For a steady MAC case, `scripts/mac/diffusion_steady.py` learns a single geometry- and operating-condition-dependent latent correction. Decoding the corrected latent yields the same four physical volume channels. See the [steady correction protocol](references/diffusion-steady.md).

Start `node scripts/trajectory_webgpu/serve_workbench.mjs` from the skill directory to open the [local flow workbench](http://127.0.0.1:50620/). The release manifest pins a single diffusion graph for all live scenes. Their geometry encoders or trajectory steppers supply normalized coordinate conditioning for that graph. The result library displays one saved AI field per scene and its reference on the same time and slice. [Release manifest](scripts/trajectory_webgpu/current.json) [Result registration, live export and local acceptance](references/trajectory-webgpu.md)

The finite-span circular-cylinder preset starts from an observed CFD field and evolves recovered flow modes from its own previous state. Select **涡核旋转强度** to inspect alternating wake cores. The two water–air presets use separate trained predictors and decode velocity, pressure and water fraction at each step. Select **水气界面** to inspect the reconstructed interface. [Cylinder and water–air measurements](../../../outputs/ai-cfd-solver/wake-and-vof-20261207/README.md)

### Query the base model during training and diagnosis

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

The lattice covers the entire fluid-domain box at uniform spacing. Nearest-boundary distance is measured to the sampled quadrature sites. Coordinate density can be chosen independently of lattice resolution. The caller supplies valid fluid and wetted wall points. Training masks missing observations, including datasets with only a measured window mean. Loaded trajectory checkpoints expose unobserved instantaneous channels as NaN. V1 trajectory checkpoints retain their instantaneous readouts and compute window means using the V2 physical averaging rule. Wall tangency, conservation and long-rollout stability require independent checks. The [initial benchmark](references/initial-validation.md) records the earlier architecture's measured scope.

For convergence studies, pass held-out case paths with `train --validation ... --eval-every 20 --schedule cosine`. JSONL evaluation records cover the same future frames and coordinates at every checkpoint on each training and held-out case. They include component RMSE, change from the initial frame, and spanwise bias and spatial fluctuation errors. The cosine schedule reaches 1% of the starting rate after the final update.

The optional training penalties `--span-mean-weight` and `--span-fluctuation-weight` use uniformly sampled fluid points and apply to every training case in the run. The former softly favors small spatial mean w, the latter matches centered predicted and CFD w. For a verified constant-pressure/lift trajectory, `--invariant-weight` penalizes temporal readout drift. Alternatively train with `--invariant-readout` and declare `time_invariant_cp_cl=true` on compatible cases. Cp and Cl on the declared load surface then read the initial latent state. Velocity, wall shear and Cd continue reading the evolving state. See the [paired convergence experiments](references/convergence-and-invariants.md).
