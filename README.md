# CAE Toolkit

Personal engineering toolkit for CAD surface meshing, vehicle and aircraft aerodynamic coefficient prediction, and linear static structural analysis.

All logic lives inside **agent skills** under `.agents/skills/<skill-name>`. Each skill owns its `SKILL.md`, scripts, references, assets, and documentation.

## CAD surface meshing

### mesh-watertight-repair

Build, audit, and validate a geometry-driven watertight exterior shell from a mesh input.

```bash
cd .agents/skills/mesh-watertight-repair
python scripts/two_stage_watertight_remesh.py /path/to/input.vtp \
  --output-dir /tmp/watertight-output
```

### surface-tessellation

Convert CAD (STEP, IGES, BREP) or mesh (STL, OBJ, VTP, VTK, GLB, GLTF) into triangle-only VTP surface meshes.

```bash
cd .agents/skills/surface-tessellation
python scripts/cad_tessellate.py tessellate /path/to/model.step \
  --output-dir /tmp/tessellation \
  --mesh-size 0.05 \
  --angle-deg 18 \
  --chord 0.005
```

### cad-surface-mesher

Target-driven CAD surface mesh audit and visual QA.  
Orchestrates `surface-tessellation` (CAD/mesh → VTP), `mesh-watertight-repair` (mesh → watertight shell), and its own `scripts/audit_surface_mesh.py` for deterministic audit and screenshot generation.

```bash
cd .agents/skills/cad-surface-mesher
python scripts/audit_surface_mesh.py /path/to/car.vtp --output-dir /tmp/cad-surface-audit
```

## Aerodynamic coefficient prediction

### predict-vehicle-cd

Estimate a single vehicle Cd. The [learned predictor](.agents/skills/predict-vehicle-cd/references/learning.md#commands)
uses five complete depth/mask views and declared conditions. The geometry-similarity
predictor provides a mesh-only baseline.

```bash
cd .agents/skills/predict-vehicle-cd
python scripts/vehicle_cd_similarity.py predict /path/to/car.vtp \
  --library assets/reference-library/reference_cars.json \
  --output-dir /tmp/cd_estimate
```

### predict-aircraft-coefficients

Train and evaluate aircraft Cd and Cl predictors using five-view geometry and declared flight conditions. See the [aircraft training workflow](.agents/skills/predict-aircraft-coefficients/SKILL.md).

车辆与飞机气动系数的实际训练来源、样本划分和未训练候选，见[训练数据清单](.agents/skills/cad-surface-mesher/docs/aerodynamic-training-datasets.md)。

## Browser and native CFD

[Lightweight CFD](.agents/skills/lightweight-cfd/SKILL.md) runs and replays SI flow cases in WebGPU and native Rust/wgpu. It supports channels, polygon obstacles and finite-span 3D STL geometry, with pressure, speed, force and sectional flow comparisons.

## AI CFD solver

[AI CFD Solver](.agents/skills/ai-cfd-solver/SKILL.md) trains an independent
PyTorch surrogate for fixed-geometry unsteady flow. It evolves a high-dimensional
latent field, decodes point, slice and wall queries, and reads aerodynamic
coefficients directly. Time-window means are computed from the decoded outputs.

The released transient model advances one latent state per time step and decodes velocity and pressure with single-frame conditional diffusion. The steady and transient cases share the [local 3D workbench](http://127.0.0.1:50620/).
From the repository root, start it with `node .agents/skills/ai-cfd-solver/scripts/trajectory_webgpu/serve_workbench.mjs`.

See the [development journey and measurements](.agents/skills/ai-cfd-solver/references/journey.md).

## Structural analysis

### structural-solver

Linear static analysis of tetrahedral solids and planar thin shells, with deformation and stress reports. See the [solver CLI](.agents/skills/structural-solver/SKILL.md) and the [browser WebGPU workflow](.agents/skills/structural-solver/web/README.md).

## Dependencies

```bash
python -m pip install -r requirements.txt
```

Optional `trimesh` improves GLB/GLTF loading.

## Repository Layout

```text
.agents/skills/predict-vehicle-cd/          Cd prediction (standalone)
.agents/skills/predict-aircraft-coefficients/ Aircraft Cd and Cl prediction
.agents/skills/mesh-watertight-repair/      Mesh → watertight exterior shell
.agents/skills/surface-tessellation/        CAD/mesh → VTP surface mesh
.agents/skills/structural-solver/           Linear static FEM and postprocessing
.agents/skills/cad-surface-mesher/          CAD surface meshing orchestrator
  ├── SKILL.md                              AI agent entrypoint
  ├── scripts/                              Shared scripts (audit, etc.)
  └── docs/                                 Roadmap and cross-feature notes
```
