---
name: structural-solver
description: Structural analysis of tetrahedral solids and planar triangular thin shells. Supports linear stiffness and stress, deformation visualization, and nonlinear elastic displacement paths for solids.
---

# Structural Solver

Linear static elasticity (small strain, isotropic material) for parametric parts,
single STEP solids and tetrahedral meshes.
For the experimental browser WebGPU solver and its example, see
[`web/README.md`](web/README.md). It solves an exported FEM system and is not a
replacement for the native workflow.
The solver is self-contained: gmsh builds box meshes, the hinge uses a deterministic
numpy mesher (gmsh OCC boolean meshing of knuckle cylinders hangs, so the hinge avoids it),
rendering uses pyvista offscreen.

## Shared Rust + wgpu equation core

`core/` owns the CSR equation contract, CPU f64 PCG, GPU PCG WGSL kernels and
true-residual correction. It builds as a native binary and as WASM for `web/`.
Prepared model cases can opt in to reusing a reference displacement on CPU.
The Rust solver recomputes the residual on the loaded CSR and applies its
CPU tolerance before accepting the result.
GPU vectors stay resident across batches of up to 512 iterations. The solver
uses workgroup reductions and checks the original f64 residual at each readback.
It keeps the search direction while the update still tracks that residual.
The browser page accepts model + conditions and uses the local `serve_web.py`
service for automatic initial solid T10 meshing/assembly, then solves in WASM
and WebGPU. See [`web/README.md`](web/README.md) for build/run instructions.

`native/` owns Rust FEM assembly and stress recovery. The default `solve.py`
backend uses sparse Cholesky for T10 on CPU and retries sparse LU if the
factorization fails. `--backend auto` tries `core/` on GPU before native CPU.
Native assembly accumulates 3×3 stiffness blocks by node and builds the
constrained CSR directly. The original blocks provide reactions and energy.
`--backend gpu` requires the native binary and a converged T10 solve. The CLI
uses SciPy when native CPU execution fails or the input uses T4. Build both
Rust packages after checkout. Binaries and generated WASM are local outputs.

On Apple Silicon, the FEM and prepared CSR entry points both try Accelerate
sparse Cholesky for matrices with at least five million stored nonzeros.
The factor handles all right-hand sides together and checks each residual
against the original CSR. Faer supplies the default and fallback direct solver.

When the assembled equilibrium check exceeds `1e-7` on a CPU T10 solve
using faer, the solver re-evaluates internal forces by element quadrature.
It forms geometry and displacement gradients from local corner differences
and midside offsets, then uses the retained sparse factor for the residual
correction. Each accepted correction reduces the equilibrium error and
checks load work against strain energy. The native summary records the
number of accepted corrections and the free residual before and after.

The native CPU nodal boundary accepts optional
`prescribed_displacements_m` pairs `[dof, value]` on constrained DOFs.
The assembly applies the displacement contribution to the free right-hand
side and returns the reactions per constrained DOF. Native straight-sided
tetrahedra use the corner Jacobian, while curved T10s use their midside
offsets. The summary includes the free residual and strain energy.

The thin-shell case below uses the Python CPU solver. Beam elements and automatic
midsurface extraction are outside the supported CLI inputs.

## Quick Start

```bash
cd .agents/skills/structural-solver
../../../.venv/bin/python scripts/solve.py solve \
  --geometry hinge --units mm --material steel --order 2 --mesh-size 1.5 \
  --fix x_min --load "x_max: fz=-100" --convergence \
  --output-dir outputs/hinge --name hinge
```

Outputs in `outputs/hinge/`:

- `hinge_deformed.vtp` — displaced surface geometry (scaled for visibility) with
  point arrays `displacement` (true mm), `displacement_magnitude`, `von_mises_stress` (MPa)
- `hinge_mesh.vtp` — original surface geometry with the same arrays
- `hinge_volume.vtu` — full-volume tetrahedral mesh with the same arrays
- `hinge_report.json` — authoritative numeric report
- `hinge_report.html` — self-contained report: interactive 3D viewer (drag rotate /
  right-drag pan / wheel zoom; toggles for original wireframe, deformed mesh colored
  by displacement, red load arrows with force labels, red fixed-constraint markers,
  axes; pure Canvas2D renderer, no WebGL requirement, works offline in any browser),
  plus static deformation overlay, |u|
  and von-Mises plots, field table (delta, k, max sigma, strain energy), load/fix
  list, analytical benchmarks (tension bar, cantilever), and gates table
- `hinge_*.png` — rendered images

## Supported inputs

- `--geometry box:Lx,Ly,Lz` (gmsh OCC, any units)
- `--geometry hinge` (numpy rectangular-knuckle hinge, mm only; see plan.md)
- `--mesh file.msh` (ASCII Gmsh MSH 2.2 with T4 or T10; order detected from the file)
- `--step part.step` (single solid, including through-holes and cavities; CAD-face selection)

Use `--units m` for m/N/Pa or `--units mm` for mm/N/MPa. For MSH files, this also specifies
the input coordinate units. STEP units are read from the file and converted to meters on import.

## STEP solid with CAD face loads

From this skill directory, list the available face IDs, surface types, centers,
bounding boxes and areas. `--units` sets the coordinate and area units of the list.

```bash
../../../.venv/bin/python scripts/solve.py inspect-step part.step --units mm
```

Use the mounting and loaded faces from that list. The IDs identify faces of this
import. List them again after changing or re-exporting the STEP.

```bash
../../../.venv/bin/python scripts/solve.py solve --step part.step --units mm \
  --mesh-size 1.5 --fix cad-5 --load 'cad-10: fx=10,fz=-10' \
  --young-modulus 2400 --poisson-ratio 0.36 --backend cpu --convergence \
  --name bracket --output-dir outputs/bracket
```

`--fix` clamps all translations on the selected face. `--load` integrates a
constant vector traction over the selected face to produce the requested total
force in global coordinates. Both flags are repeatable and the combined force
must have a nonzero resultant. CAD loads report the effective displacement as
nodal load work divided by the magnitude of that resultant. `--convergence`
compares this displacement with a run at twice the requested mesh size.

For a displacement-driven mesh study, start with `--mesh-size` and use
`--refine-tolerance PERCENT`. For example, `--mesh-size 3 --refine-tolerance 1`
starts at 3 mm in a millimeter run and reduces the target size by 25% per step.
It stops when the adjacent-grid displacement change is below 1% and both grids
pass reaction and energy checks. The finer grid must contain more elements and
nodes. Use `--max-refinements` to bound the number of finer grids after the
starting grid. The default is three. The CLI reports a failed gate if the limit
is reached without passing. Both outcomes write the last grid's fields when
an output directory is supplied. JSON and HTML include the size, displacement,
peak stress and wall time for each grid. Peak stress has its own change column.
The displacement check quantifies mesh sensitivity for the selected load case.

Use `--stress-probe='xmin,ymin,zmin:xmax,ymax,zmax'` to track stress over a
fixed box in the requested length units. Choose a box inside the solid and
repeat the flag for additional locations. The solver evaluates the displacement
gradient at 1,728 Gauss points in each box and reports the volume-average von
Mises stress and the average tensor in Voigt order `xx, yy, zz, xy, yz, zx`.
The box is rejected if a quadrature point lies outside the mesh. In a refinement
study the same physical sample points are used on each grid. The report shows
probe changes alongside peak stress and the load-point displacement gate.

The scalar material input uses an isotropic elastic modulus and Poisson's ratio.
Use measured effective values for the relevant printing process. The solid
represents the material as a continuum. Layer failure and contact require
their own models.

For the local drawer joint benchmark archive, run `scripts/compare_measurements.py`
with a tared force–displacement CSV and `--reference toolpath`. The command
accepts `--benchmark-dir` to locate the generated archive, verifies the STEP and
G-code provenance, and scores the recorded travel at the declared stations.
The archive contains separate transverse, unpreloaded extraction, and
displacement-held extraction trajectories. Use `--synthetic` for software checks.

Use `--bearing 'cad-10: fx=6,fy=8'` for a verified full cylindrical STEP bore.
The force is in N and perpendicular to the bore axis. The solver integrates
radial pressure over the compressed half of the bore with a cosine profile.
The pressure is uniform through the bore depth and scaled to match the requested
force projection. The report gives peak pressure, the integrated resultant and
moment about the bore center. A bearing face must have constant depth and
material outside the cylinder. `--bearing` can be repeated and combined with
other `--load` entries. The applied pressure profile is prescribed by the load
model.

Run `scripts/benchmark_step_bearing.py --output-dir OUTPUT` with the native
release build and scikit-fem to reproduce the analytical cylinder pressure and
force checks, mesh comparison and independent same-mesh displacement check.

The browser and `scripts/analyze.py` also accept measured effective properties
for their model-and-conditions workflow. Use **自定义有效材料** in the browser,
or pass `conditions.material` as an object with `young_modulus_mpa` and
`poisson_ratio`. See the [browser and standalone input examples](web/README.md).
The standalone `load_cases` interface also accepts face displacement controls
and reports actuator reactions in newtons. See the displacement example in the
same document for the supported face and component layout. Shared
`series_compliance` lets the same interface model actuator travel through a
compliant fixture and report the resulting specimen displacement.

### Nonlinear displacement paths from a printed-part model

`scripts/analyze.py` accepts proportional displacement histories on closed STL,
single-solid STEP and ASCII Gmsh MSH 2.2 files. Prepare a conditions file with
the fixed faces, the reference face motion in the selected model units, and
strictly increasing positive scale factors.

```json
{
  "material": {"young_modulus_mpa": 1506, "poisson_ratio": 0.332},
  "fixes": ["z_min"],
  "displacement_path": {
    "displacements": {"z_max": {"z": -1}},
    "scales": [0.25, 0.5, 0.75, 1]
  }
}
```

```bash
../../../.venv/bin/python scripts/analyze.py --model coupon.stl --units mm \
  --conditions compression.json --output outputs/compression.json
```

Use `--mesh-size` and inspected `cad-<id>` selectors for STEP. Gmsh volume
inputs use T4 or T10 connectivity and coordinate-extreme faces. The path uses
the CPU and elastic St. Venant–Kirchhoff kinematics. ARM64 macOS bundles
include the sparse Accelerate library. Source runs can select a local build
with `--accelerate-library`.

The report includes actuator reactions, free-DOF residuals, strain energy,
and trapezoidal work per increment. It stores the original mesh and the last
converged displacement in meters. The zero and adaptively inserted increments
have `requested: false`. If continuation stops, the command returns exit
status 1 after saving the achieved history and the first unmet requested scale.

Open the nonlinear CLI result in the existing offline 3D postprocessor.

```bash
../../../.venv/bin/python scripts/solve.py postprocess \
  --displacement-report outputs/compression.json --output outputs/compression.html
```

The curve shows signed actuator displacement and reaction for a selected
face component. Select any accepted step to inspect its reaction, residual
and energy. The 3D field shows the last converged step, labeled by its
displacement scale. Omit `--units` to use the model units for display.
Use `--volume-sections` to include interior samples of the last field.

Add `--recover-stress` to calculate the last state's Cauchy stress and
Green–Lagrange strain from the saved displacement and material properties.
Cauchy stress tensors are averaged over current cell volume, and strain
tensors over reference cell volume, with the full solver quadrature. The
viewer shows the components, von Mises stress and extreme principal values
of the respective cell means. These values are cell fields in the surface
viewer and the optional interior sections.
Interior section planes are set in the original coordinates. The viewer
applies the saved displacement field to those sections for display.

To overlay a reference, pass `--reference-curve` with a JSON object
containing `label`, `face`, `axis`, `displacement_m`, and `reaction_n`.
The face and axis identify the actuator, and the two numeric lists must
use the same signed directions as that actuator.

### Material directions for solid elements

Use `solve --orthotropic material.json` to specify the engineering constants
for T4 or T10 solids. Moduli in this JSON use MPa for either geometry unit.
Supply measured constants for the print process. The array `axes` gives the
global vectors of material directions 1, 2 and 3 as rows. They must form a
right-handed orthonormal basis. Omit it when the material axes match XYZ.
The browser accepts the same file when **正交各向异性** is selected.
For standalone STL analysis, put its contents in `conditions.material`.

```json
{
  "young_moduli_mpa": [3200, 2400, 1850],
  "poisson_ratios": {"12": 0.30, "13": 0.24, "23": 0.27},
  "shear_moduli_mpa": {"12": 1000, "13": 710, "23": 650},
  "axes": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
}
```

These are illustrative values. Convention `nu_ij` means transverse strain in
direction j under uniaxial loading in direction i. The solver derives reciprocal
Poisson ratios from the symmetric compliance and checks positive definiteness.
The results are small-strain elastic displacements and stresses. Assessing layer
failure requires strength data and a directional failure criterion.

Run `scripts/benchmark_pla_orthotropic.py --output-dir OUTPUT` to replay the
published off-axis PLA tensile modulus curves in a uniform T10 gauge model.
The script records empirical comparisons with digitized group means and a
numerical comparison with the directional compliance formula. The published
constants are fitted to those experiments. The missing 23-plane properties
are explicit assumptions in the replay, and this run checks planes 12 and 13.

## 3D HTML postprocessing

Generate a self-contained HTML report from a solved VTP surface or VTU volume:

```bash
../../../.venv/bin/python scripts/solve.py postprocess \
  --mesh outputs/hinge/hinge_mesh.vtp --mesh-units m --units mm \
  --summary outputs/hinge/hinge_report.json --output outputs/hinge/hinge_3d.html
```

Use the original geometry with its result fields. `--units` specifies the
stored field units (m/Pa or mm/MPa), and `--mesh-units` defaults to the field
length unit. The solid solver's original VTP has coordinates in meters
and displacement in the requested units. The shell solver's original VTP
uses the requested length units for both. Supply a 3-component point
array named `displacement` or `u_mm` (for mm), and optional von Mises fields
on points or cells, or open a VTP with scalar or vector fields only. The report can
also show signed displacement components and any stored
`vertical_mm`, `axial_mm`, or stress components. New solid outputs carry the
six Voigt stress components and a geometry scale on displaced outputs.
The postprocessor uses that metadata to restore the original coordinates
and derives principal stresses when the tensor is available.

Open the report in a WebGL-capable browser. It embeds its data and viewer,
starts at 1× deformation, and supports rotation, zoom, cutaway views, original
geometry overlay, animation, peak location, point/cell inspection, model-space
distance, PNG export, and full-range or P99 color scales. A VTP cutaway clips
the existing surface. Add `--volume-sections` for a tetrahedral VTU to embed
interior field samples along X, Y and Z at five positions per axis. That option
increases the report size. Stored numeric point and cell arrays can be selected
in the field menu. Switch surface, wireframe or points, isolate triangles by
threshold, or draw an isoline on a continuous point field. Point thresholds use
triangle vertex averages. Include repeatable `--conclusion` arguments to place
engineering findings at the top of the report. This command performs
postprocessing only.

## Planar thin shell

```bash
../../../.venv/bin/python scripts/solve.py shell \
  --mesh plate-midsurface.vtp --units mm --thickness 0.4 \
  --young-modulus 2000 --poisson-ratio 0.38 \
  --fix x_min --load "x_max: fz=-0.001" \
  --output-dir outputs/plate --name plate
```

Supply one planar triangular midsurface as VTP or STL, with connected mesh
vertices and uniform thickness. The plane can have any 3D orientation. Cutouts
can be represented as mesh boundaries. `--fix` clamps endpoint translations
and the midpoint normal slope on each selected boundary edge. `--load` applies a total force
in N, distributed uniformly per unit edge length in the global directions
`fx/fy/fz`. Select bounding edges with `x_min` etc., or name a VTP scalar
point array of 0/1 values. An edge is selected when both endpoints are tagged.
Both flags can be repeated. Choose a material preset with `--material` or supply
Young's modulus and Poisson's ratio as in the example.

This path assembles constant-strain triangular membrane elements and quadratic
Morley Kirchhoff–Love bending elements. Bending uses three corner displacements
and one normal slope per edge. It has no transverse shear term, so a thin
plate does not require tetrahedra through its thickness or suffer transverse
shear locking in this model.
[Morley's constant-moment plate-bending element](https://journals.sagepub.com/doi/10.1243/03093247V061020)

The JSON report records force balance, free-DOF residual and energy consistency.
The two VTP files carry translations and magnitudes as point data, with top,
bottom and maximum von Mises stress as cell data. Geometry and displacement
fields use the requested length units. The report records the normal defining
the top face. The deformed geometry defaults to 1×, using the vertex
displacements to draw the midsurface.

Use this model for small displacement and rotation in a thin, planar patch.
This CLI treats the patch as a stand-alone part. Curved shells, shell–solid
coupling, contact, transverse shear, gravity and face pressure are outside the
current shell path. A mixed-thickness assembly still uses the solid workflow.

The shell regression uses a 200 × 20 × 0.4 mm strip with E = 2000 MPa and ν = 0.
A 4 μN transverse end force gives 0.050012 mm with 720 triangles and 2,427 DOFs,
compared with 0.050000 mm from the thin cantilever solution. The membrane
regression checks axial displacement and stress on a rotated patch. Run both
via `python -m pytest tests/test_shell.py`.

## Conventions and assumptions

- Linear small-strain isotropic elasticity; T10 default (`--order 2`), T4 supported.
- Axis convention: blade 1 fixed at `x_min`, load applied on `x_max` face.
- `deformed.vtp` geometry is displaced by `display_scale × displacement` so the
  deformation is visible; the true displacement is in the point arrays.
- `k = |F| / delta` with delta = mean load-face displacement along the load direction.
- Hinge v1 model is a simplified one-body part (rectangular knuckle block, no pin,
  no screw holes) to keep gmsh booleans robust; see docs/plan.md.
- Static stiffness is the load-point translational stiffness only.

## Validation

Analytical benchmarks run inside every report:

- tension bar: delta = F·L/(E·A) — rel error < 1%
- cantilever: delta = F·L³/(3·E·I) — rel error < 5%

Gates: reaction balance |ΣR+F|/|F| < 1%, energy consistency, VTP read-back audit,
positive Jacobians, optional convergence (coarse/fine delta change < 15%).

Run the standalone accuracy and timing benchmark from the repository root.
Install scikit-fem 12.0.2 in the benchmark environment and build the native
release binary first.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_print.py \
  --output-dir outputs/structural-print-benchmarks --repetitions 3 --gpu
```

The benchmark checks the analytical tension bar and cantilever, then meshes a
synthetic STEP mounting bracket at 3, 2 and 1.5 mm. The scikit-fem reference
independently assembles P2 elasticity with higher-order quadrature on the same
mesh and prescribed nodal loads. The CPU gates check the displacement field and
load-point displacement within 0.5% of the reference, reaction imbalance below
0.1%, and a load-point displacement change below 1% between the two finest
bracket meshes. The JSON also records peak stress for mesh sensitivity review.
The bracket uses illustrative isotropic elastic properties and distributed bore
traction. The benchmark verifies numerical accuracy for that model.

Use `--before PATH` to compare a saved native release binary that supports
resolved nodal boundary conditions. Use `--before-gpu PATH --gpu` to compare
a saved GPU implementation on the same cases. Native timings include process launch,
assembly, solve, stress recovery and native file I/O. Mesh generation and
reference solve times are logged separately. The benchmark writes the input
meshes, load conditions and measured times alongside `benchmark.json`.

### Published FDM PLA flexure benchmark

Run the native T10 comparison against the six three-point bend specimens in
[Pastor-Artigues et al.](https://doi.org/10.3390/ma13010015). The script uses
the published nominal geometry, the 52 mm support span and the tensile-test
modulus as the initial material input. The mesh follows the ideal support and
load lines. The load stays in the small-deflection range. The simulated slope
is converted to apparent flexural modulus with the paper's beam formula so it
can be compared to the six published measurements.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_pla_flexure.py \
  --output-dir outputs/structural-print-experiment --repetitions 3
```

The JSON records mesh sensitivity, wall time, force balance and prediction
errors for raw-filament, printed tensile and flexure-calibrated moduli. The
flexure calibration uses specimens 1–3 and evaluates specimens 4–6 separately.
A leave-one-out check repeats the calibration for each specimen using the other
five. The script gates numerical checks, while prediction error remains an
observed experimental result. The model describes initial elastic stiffness
for one published print condition. Roller contact, layer failure and individual
specimen dimensions are outside the model.

#### Held-out PLA force–travel curves at two test speeds

Download both workbooks from [Baker's raw data](https://doi.org/10.17632/gfpmzx49mx.1)
into `SOURCE`. Run with NumPy, Matplotlib, and openpyxl.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_pla_flexure_holdout.py \
  --source-dir SOURCE --output-dir outputs/structural-pla-flexure-holdout
```

The benchmark uses samples 1–3 for calibration and reserves samples 4–5 at
both speeds for testing. It scores the load on the same 0–6.4 mm crosshead
travel grid after seating at 20 N, with 15 and 25 N as sensitivity checks.
The baseline fits the initial linear response. The calibrated curve uses
training medians for peak load, first-peak travel, and normalized loading
shape. The JSON records the errors, usable interpolation knots, and timing
for curve fitting and 129-point prediction separately from workbook loading.
The report also repeats the comparison for all ten two-sample holdouts as
a sensitivity check. These splits reuse specimens.
The evidence applies to the published bar geometry and 100% grid infill.
Crosshead travel includes fixture and machine compliance. Geometry transfer,
local stresses and post-peak failure need their own benchmarks.

#### T10 comparison with the held-out force–travel curves

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_pla_flexure_t10.py \
  --holdout-benchmark outputs/structural-pla-flexure-holdout/benchmark.json \
  --output-dir outputs/structural-pla-flexure-t10
```

Use `--accelerate-library` to time the local Accelerate build. The meshes
recreate the documented 154 × 12.7 × 8 mm bars with 128 mm between support
lines. The T10 solid uses fixed support and displacement lines and an
assumed Poisson ratio of 0.37. With fixed Poisson ratio and imposed
displacements, elastic reactions scale with Young's modulus. The benchmark
uses this relationship to match the initial slope of the three training
specimens at each speed and aligns the predicted path at the 20 N seating
load. It scores the same measured points as the preceding comparison.

The JSON reports both mesh sizes, an identical-mesh tangent reuse trial,
and the effect of solving six travel stations in place of sixteen.
The sparse path interpolates reaction between its equilibrated stations.
Reported timing separates mesh preparation, the one linear solve, and the
nonlinear path. Experimental curve error and numerical changes under mesh
refinement and travel sampling are measured separately. Failure, peak
strength, and local stresses require dedicated experimental validation.

#### Transfer independent tensile properties to open lattice geometries

Get the three bending STL files, three PLA bending workbooks, and three PLA
tensile workbooks from [Tapia's lattice dataset](https://doi.org/10.17632/dbzdkz95f8.1).
The benchmark uses the native release solver and the Python `tetgen` and
`openpyxl` packages.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_pla_lattice_transfer.py \
  --source-dir DATA --output-dir outputs/structural-pla-lattice-transfer
```

The three geometries use a common modulus from the median of the 21 independent
tensile fits, with an intercept and a 20–40% peak-stress window. The solver
transfers it unchanged to the explicit lattice STL in each of three bending
tests. The benchmark subdivides the outer skin facets along the load and
support lines while preserving the source material volume. It uses the
span measured in the workbooks and idealized vertical line fixtures.

The report compares published stiffness and three force-window fits for each
set of six bending replicates. It times T4 and T10 on the same tetrahedra
and attempts a separate refined T10 solve. The force-balance and volume
checks distinguish usable equilibrium results from failed mesh or solver
attempts. Each fixture segment must belong to an exterior tetrahedral edge.
Use `--refinement-levels 3` to measure stiffness changes on two additional
T10 grids. The report also fits an effective modulus scale and an added
series compliance on one lattice at a time, then tests each on the other
lattice. The comparison reports the last stiffness change of both meshes
alongside those transfer errors.
The material model treats each ligament and skin as fully joined isotropic
PLA. The workbook's print directions inform modulus sensitivity, while the
source dataset leaves the lattice print-axis mapping unspecified.

To measure refinement without a fresh volume mesh, run the scikit-fem
bisection benchmark against a completed lattice run and its native outputs.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_pla_lattice_nested.py \
  --benchmark-dir outputs/structural-pla-lattice-convergence \
  --output-dir outputs/structural-pla-lattice-convergence/nested
```

The script integrates T10 strain energy with the existing quadrature and
checks it against the work of the applied force. Each round marks the
elements carrying half the energy and splits those cells and their neighbors
to preserve a conforming mesh. It checks volume, exterior fixture edges,
force balance, and the direction of the stiffness change under the same
loading. The elapsed time for refinement is reported separately from each
native solve. Use `--base-stage t10_fine` for the second refinement level in
the parent benchmark.

Replay saved T10 decks with the current native release and a saved previous
binary to measure a solver change on identical equations.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_native_saved_mesh.py \
  --before PREVIOUS_NATIVE_BINARY --deck LATTICE_ROUND_DIRECTORY \
  --output-dir outputs/structural-lattice-native-comparison
```

The repeated pairs alternate binary order. The report records the mesh and
conditions hashes, wall and factorization times, and differences in the full
displacement field and load work. The nested report also repeats the
held-out geometry fit with its latest reaction-checked stiffness values.

For the ARA specimen, use the tolerance-bounded surface benchmark when tiny
STL edges leave the initial tetrahedral system poorly conditioned.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_pla_ara_conditioning.py \
  --benchmark-dir outputs/structural-pla-lattice-convergence \
  --calibration outputs/structural-pla-lattice-convergence/native-backends/continued-nested.json \
  --output-dir outputs/structural-pla-ara-diagnosis/conditioned --refinement-rounds 6
```

The operation pins the outer fixture surfaces and makes only local
link-condition edge collapses. The report records the exact self-intersection
check after STL readback and a bidirectional distance bound from the source
vertex map. The default limit is 0.001 mm. The nested sequence records
diagnostic runs with up to `1e-5` relative force and energy error. Independent
modulus predictions use the latest solve that meets the common `1e-7`
force-balance check and use the same 15–30% peak-load window as Cubic and BCC.

Compare strain-energy marking with a volume-weighted recovered-stress
indicator from the same saved ARA parent.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_pla_ara_refinement.py \
  --benchmark-dir outputs/structural-pla-lattice-convergence \
  --base-deck outputs/structural-pla-ara-diagnosis/conditioned/round-3 \
  --reference outputs/structural-pla-ara-jacobian/equilibrium/refined-continuation.json \
  --output-dir outputs/structural-pla-ara-refinement
```

Both paths mark half their respective indicator and use the same conforming
bisection and native CPU solve. Recovery averages stress over corner
patches and measures the difference from the element stress in the elastic
energy norm. The comparison uses the stored T10 stiffness as a numerical
reference, with a default 3% window and a shared 310,000-element budget.
The JSON and plot report cumulative preparation and solve time. The JSON
also applies the fixed Cubic and BCC material fits to each checked ARA
result. Use `--marking stress_recovery` to run just that refinement path.
To extend a saved path, supply its last checked directory as `--base-deck`
and set the requested element budget with `--element-limit`. The native
solve timeout can be set with `--solve-timeout SECONDS`.

The measurement audit checks common absolute loading intervals and the
previous peak-normalized window with the same native reference meshes.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_lattice_fixture_compliance.py \
  --source-dir outputs/structural-pla-lattice-transfer/source \
  --cubic-bcc outputs/structural-pla-lattice-convergence/native-backends/continued-nested.json \
  --ara outputs/structural-pla-ara-refinement/continuation/comparison.json \
  --output-dir outputs/structural-lattice-measurement-audit
```

It fits one shared stiffness scale, with an optional nonnegative series
compliance, using two geometries and scores the third. It also holds out
each geometry using fixed parameters across all absolute-force windows.
The report preserves the raw `Deformation (mm)` channel metadata and the
workbook machine fields. Coefficients describe the fitted response of the
test and model together. The contact and displacement instrumentation
require fixture records for separate identification.

#### Compression check for the same printed lattice families

Download the three `EC … MPa.xlsx` workbooks and matching `EC … .stl`
files from the same dataset. Use the bending measurement audit as the
reference for cross-load calibration.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_pla_lattice_compression.py \
  --source-dir outputs/structural-pla-lattice-compression/source \
  --bending-benchmark outputs/structural-lattice-measurement-audit/benchmark.json \
  --output-dir outputs/structural-pla-lattice-compression
```

The benchmark checks six raw curves per geometry, matches the reported
specimen thickness to the compression axis, and audits the original STL
before meshing. The elastic solves compare sliding and sticking platens
at the same 0.1 mm shortening on both T10 grids. The report preserves
observations and geometry faults for unsolved specimens. The compression
calibration compares transferred effective modulus and transferred
equivalent series compliance at matched force windows. A separate check
fits that compliance at 400–600 N and evaluates it across the other
absolute load windows. The cross-load check fits compression and bending
on separate specimens and compares their apparent elastic scales.

For the defective ARA compression STL, replay the self-union and two
explicit finite-joint assumptions before attempting an elastic solve.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_ara_compression_geometry.py \
  --source 'outputs/structural-pla-lattice-compression/source/EC ARA.stl' \
  --compression-benchmark outputs/structural-pla-lattice-compression/benchmark.json \
  --output-dir outputs/structural-pla-lattice-compression/ara-reconstruction/certified
```

The Boolean self-union resolves intersecting faces and identifies the
remaining edge contacts. The local joins are 0.005 and 0.020 mm in radius.
The report checks positive closed material, exact intersections, VTP
readback, platen areas, and sampled distances to the source. Each variant
then undergoes a T10 integration-point Jacobian preflight. The assumed
joins describe geometry sensitivity. Printed junction dimensions remain
an independent experimental input.

The Python assembly uses the corner-based affine map when all six T10
nodes are stored at the edge midpoints. It uses the full element-centered
isoparametric map for curved T10s. This avoids spurious changes in the
Jacobian across integration points on thin straight-sided cells. The
ARA report compares the preflight to the earlier uncentered calculation,
then runs both platen conditions and checks the C/BCC compliance fits
against ARA's 400–600 N measurements.

Use `--solver native` in either compression benchmark to assemble and
solve the prescribed platen conditions inside the native binary.
Replay the fields and measure the complete step on identical meshes with
`benchmark_native_prescribed_platens.py`.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_native_prescribed_platens.py \
  --source-dir outputs/structural-pla-lattice-compression/source \
  --compression-benchmark outputs/structural-pla-lattice-compression/benchmark.json \
  --ara-reconstruction outputs/structural-pla-lattice-compression/ara-reconstruction/certified/geometry-benchmark.json \
  --output-dir outputs/structural-native-prescribed-comparison
```

Each trial solves both the sliding and sticking cases after volume meshing.
The report alternates the prepared-CSR and native order and compares the
displacement field, both platen reactions, and strain energy.

To check transfer across the measured compression curves, fit a shared
series response from 250 to 600 N and predict the held-out geometry
through 800 N. The load-dependent model adds a nonnegative saturating
travel term to the fixed series compliance. All curves use their
250 N displacement as the reference.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_lattice_seating_transfer.py \
  --source-dir outputs/structural-pla-lattice-compression/source \
  --compression-benchmark outputs/structural-pla-lattice-compression/benchmark.json \
  --ara-reconstruction outputs/structural-native-prescribed-comparison/ara-native-entry-check/geometry-benchmark.json \
  --output-dir outputs/structural-lattice-seating-transfer --refine-ara
```

The interval diagnostic checks the range of the six specimens for each
force window. It also reports the smallest relative expansion of those
ranges needed to fit a shared modulus scale and nonnegative compliance.
With `--refine-ara`, the native solver checks one nested ARA compression
grid and repeats the diagnostic with its updated stiffness. The fitted
travel terms represent equivalent response corrections.

Test layer-shear sensitivity with the same compression references. The
assumed layer normal is the compression axis. The experiment keeps the
normal elastic coefficients fixed and multiplies the two corresponding
engineering shear moduli by 1, 0.5, and 0.25. Shear fractions in the
baseline strain energy give the local stiffness sensitivity for each
possible layer-normal axis.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_lattice_layer_shear.py \
  --source-dir outputs/structural-pla-lattice-compression/source \
  --compression-benchmark outputs/structural-pla-lattice-compression/benchmark.json \
  --ara-reconstruction outputs/structural-native-prescribed-comparison/ara-native-entry-check/geometry-benchmark.json \
  --seating-transfer outputs/structural-lattice-seating-transfer/benchmark.json \
  --output-dir outputs/structural-lattice-layer-shear
```

For each ratio the series term is fitted to the Cubic and BCC 600–800 N
segments. ARA remains held out. The ratio ranked first uses the training
residuals. The report also fits a shared effective modulus and series
term on the two training geometries as a calibration sensitivity. For
the fixed coupon modulus, monotonicity of the mechanical and fitted
series terms gives a continuous bound between the tested ratio endpoints.
Layer orientation and the shear ratios are sensitivity inputs.

Use the bending and compression results together to test a shared
material scale. The bending window is 15–30 N and the compression window
is 600–800 N. The fit uses Cubic and BCC in both modes with one series
term per mode. It scores ARA in both modes and applies the same
calibration to nearby force windows.

~~~bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_lattice_cross_mode_shear.py \
  --output-dir outputs/structural-lattice-cross-mode-shear --verify-midpoints
~~~

The two checked bending endpoints use the same mesh and force vectors
at shear ratios 0.25 and 1. Their fields give a two-vector projection at
0.5, with a Rayleigh–Ritz compliance lower bound and a convex secant
upper bound. The optional independent midpoint solves check the
projection for every geometry and enter the exact ratio comparison.
Selection among fully solved ratios uses only the Cubic/BCC fit.
The report resamples the four Cubic/BCC geometry-by-mode specimen
groups and reports how often each ratio is selected. ARA measurements
stay fixed throughout this repeatability check.
Use --reuse-bending with checked endpoint files in
the output directory.

Add `--verify-bcc-refinement` to compare all three ratios on the fifth and
sixth nested BCC bending grids. This requires `--verify-midpoints` and the
saved sixth-grid isotropic solution from `native-backends/BCC-round-6`.
The experiment applies the isotropic compliance ratio between the two grids
to the weaker shear cases from the fifth grid. It checks the estimates
against independent sixth-grid solutions and repeats the Cubic/BCC training
and ARA holdout with each set of compliances. It changes only BCC bending
in the calibration. The extra verification solves are saved under
`bcc-round-6` and can be replayed with `--reuse-bending`.
With the refined BCC grid, the report also holds out each of the three
geometries in turn and selects the shear ratio on the other two.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_lattice_bending_contact.py \
  --output-dir outputs/structural-lattice-bending-contact
```

This benchmark pairs the slopes for each specimen at 15–30, 30–50, and
50–70 N. It also solves two BCC grids after prescribing vertical motion
along the full loading line with the original supports. The fully
prescribed line bounds stiffness from engagement of any subset of its
nodes for this linear elastic model. The check uses the material and
series compliance fitted on Cubic and ARA, with BCC left out. It reports
line reactions and the load-work balance. Use `--reuse-line-solves` with
the checked native displacement and reaction files.
Add `--verify-pads` to test 6 mm nodal strips centered on the original
head, support lines, or both. The report records the realized strip
extents, the number and magnitude of tensile nodal reactions, and the
effect of transferring the line solution's grid correction to the pad
cases. The prescribed strips give upper stiffness bounds for the modeled
contact footprints. Their width is a sensitivity input. A feasible
displacement that lets tensile nodes separate also gives a bound for
the flat, zero-gap, compression-only nodal model. This calculation
evaluates one release direction from each prescribed solution.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_lattice_unilateral_contact.py \
  --grid 4 --output-dir outputs/structural-lattice-unilateral-contact/round-4 --verify-load
```

The compression-only check releases normal constraints across the same
nominal 6 mm strips and verifies force, separation, complementarity, and
strain energy. The model uses flat frictionless patches with zero initial
gap. Its response scales linearly with the imposed travel. `--verify-load`
checks the scaling by repeating the converged boundary condition at the
upper benchmark load. Use `--seed-from <benchmark.json>` on a finer BCC
grid to initialize from a coarser converged contact field. `--reuse`
replays matching iteration files.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_lattice_unilateral_contact.py \
  --grid 4 --roller-radius-mm 12.5 --verify-interpolation \
  --output-dir outputs/structural-lattice-roller-contact/round-4-r12p5
```

The cylindrical sensitivity case applies the geometric clearances about
the original 64 mm fixture lines and retains vertical nodal contact.
The radius is an assumed input. The path holds the Cubic/ARA calibration
fixed and reports the BCC slopes in the three measured force windows.
The optional check solves the high-travel midpoint independently of the
four stations used to fit those slopes. It checks clearance on the flat
exterior beyond the candidate strips. With a matching fully constrained
fixture reference, the report bounds interpolation error in net force
using the contact energy gap on the same elastic grid.

On macOS, add `--reuse-factor-library <libstructural_accelerate.dylib>` to
the cylinder case to factor the supported elastic grid once. It caches
only the contact-node projections of the required response columns. A
small dense system enforces each active set, and the sparse factor
recovers the full displacement and reactions. Released normal restraints
enter the same system as displacement unknowns. Their response columns
use the retained factor. The reuse route saves displacement and reactions
for the contact checks and includes assembly and factorization in its wall time.

Use `--head-tilt-deg 0.3` to add a linear clearance across the specimen
width at the head. The sign chooses the edge that contacts first. This
is a sensitivity input. A tilt run reports the loaded width and transverse
force centroid, while keeping the calibrated material and support geometry.
`--verify-interpolation` checks both the seating interval and the upper
interval for a tilted head. On a finer grid, `--seed-from` can use the
coarse roller report with the same radius and tilt to initialize each
load station. The fine solve still checks contact across all candidates.
Tilted trials with many uncached response columns use a direct solve to
screen the provisional set before caching its remaining constraints.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_lattice_seating_refinement.py \
  --reference outputs/structural-lattice-roller-contact/round-5-r12p5-head-tilt-0p3/benchmark.json \
  --accelerate-library .agents/skills/structural-solver/native/target/release/libstructural_accelerate.dylib \
  --output-dir outputs/structural-lattice-roller-contact/round-5-r12p5-seating-refinement
```

The seating refinement adds five travel stations aimed at equally spaced
forces in the first experimental window. For unloaded elastic trial
systems it evaluates nodal gaps and reactions from the retained response
columns. Accepted stations undergo full field recovery and the original
equilibrium and clearance checks. One station is also solved by the
independent native executable. The report separates cached trial timing
from preparation and the total sampling time and records stiffness bounds
using the new force stations.

For the nested mesh check, add `--finer-grid 6 --reference-seating
outputs/structural-lattice-roller-contact/round-5-r12p5-seating-refinement/benchmark.json`
and choose a separate output directory. The finer grid reuses the same
fixture, material, and travel stations. Its operator is assembled in the
native solver and mapped in Python. The solver admits the strongest new
head contacts in each provisional update and checks the complete
candidate set at convergence. The report retains both grid responses
and reconstructs the measured force windows on the finer grid. It
also inverts the local force-error envelope at each regression force,
giving a tighter stiffness interval than the worst error across a
whole segment.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_lattice_projection_batches.py \
  --reference outputs/structural-lattice-roller-contact/round-6-r12p5-seating-refinement/benchmark.json \
  --accelerate-library .agents/skills/structural-solver/native/target/release/libstructural_accelerate.dylib \
  --output-dir outputs/structural-lattice-roller-contact/round-6-r12p5-projection-batches
```

This benchmark reuses one fine-grid factor and measures different batch
widths on identical contact columns with a fresh projection cache for
each trial. It also compares copying the batch against overwriting its
owned work buffer and verifies a recovered contact state against the
saved fine-grid solution.
Use `--projection-batch-width 32` with the seating refinement to select
the widest measured batch. Response solves overwrite their own scratch
buffer. Calls through the general factor interface preserve their input.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_lattice_projection_cache.py \
  --phase prime \
  --reference outputs/structural-lattice-roller-contact/round-6-r12p5-seating-refinement/benchmark.json \
  --accelerate-library .agents/skills/structural-solver/native/target/release/libstructural_accelerate.dylib \
  --projection-cache outputs/structural-lattice-roller-contact/round-6-r12p5-projection-cache/columns \
  --output-dir outputs/structural-lattice-roller-contact/round-6-r12p5-projection-cache
```

Repeat with `--phase replay` to verify every accepted state from a fresh
process and reconstruct one full field. The roller and seating commands
also accept `--projection-cache`. The cache key includes the exact
elastic matrix and the reference and candidate DOF order. Each response
is written atomically and reused when its record passes validation.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_lattice_tilt_sensitivity.py \
  --reference outputs/structural-lattice-roller-contact/round-6-r12p5-seating-refinement/benchmark.json \
  --accelerate-library .agents/skills/structural-solver/native/target/release/libstructural_accelerate.dylib \
  --projection-cache outputs/structural-lattice-roller-contact/round-6-r12p5-projection-cache/columns \
  --output-dir outputs/structural-lattice-roller-contact/round-6-r12p5-tilt-sensitivity
```

The two tilt variants share one elastic factor and reuse the baseline
contact sets as initial guesses. Each station checks the full contact
candidate set. An accepted projected state provides the pinned motions
and reactions for full recovery with one backsolve. The report compares
both variants with the 0.30 degree assumption in the measured force
windows and verifies one recovered high-load state with the native
solver.

Add `--refine-from` with the original tilt sensitivity report and use a
separate output directory to refine the middle and high force windows.
The refinement subdivides intersecting force segments into nominal
intervals of at most 5 N. It refits all three angles using the original
and added stations and verifies a new middle-load station with the
native solver.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_lattice_stick_tangent.py \
  --reference outputs/structural-lattice-roller-contact/round-6-r12p5-tilt-window-refinement/benchmark.json \
  --accelerate-library .agents/skills/structural-solver/native/target/release/libstructural_accelerate.dylib \
  --projection-cache outputs/structural-lattice-roller-contact/round-6-r12p5-projection-cache/columns \
  --output-dir outputs/structural-lattice-roller-contact/round-6-r12p5-stick-tangent
```

Use the verified 0.35 degree contact sets closest to 50, 60, and 70 N.
At each state compare a sliding tangent with tangential increment
restraints at the active supports, or at both supports and head. The
0.1 mm probe scales the linear tangent. The separate 1 N check verifies
whether the frozen normal contacts would remain valid and estimates the
nodal friction ratio required to stick from zero tangential traction.
These results describe conditional incremental stiffness at the archived
contact sets.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_lattice_support_stick_path.py \
  --reference outputs/structural-lattice-roller-contact/round-6-r12p5-tilt-window-refinement/benchmark.json \
  --accelerate-library .agents/skills/structural-solver/native/target/release/libstructural_accelerate.dylib \
  --projection-cache outputs/structural-lattice-roller-contact/round-6-r12p5-projection-cache/columns \
  --output-dir outputs/structural-lattice-roller-contact/round-6-r12p5-support-stick-history
```

The ideal sticking path starts from the frictionless reference state just
below 50 N. A retained support stays at its previous tangential position.
An opening support releases its tangential restraint during that increment.
A newly closed support can stick from its new position on the next increment.
The normal active set is solved at every station. Independent coarse and
half-step paths report both the window stiffness and the local and integrated
tangential reaction requirements. By reciprocity,
the supplemental tangential columns can use the stored normal projection
namespace. The native solver independently verifies one sticking station.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_lattice_coulomb_path.py \
  --reference outputs/structural-lattice-roller-contact/round-6-r12p5-support-stick-history/benchmark.json \
  --accelerate-library .agents/skills/structural-solver/native/target/release/libstructural_accelerate.dylib \
  --projection-cache outputs/structural-lattice-roller-contact/round-6-r12p5-projection-cache/columns \
  --output-dir outputs/structural-lattice-roller-contact/round-6-r12p5-coulomb-path
```

The two support coefficients are assumed inputs. Each increment updates
normal contact and the pressure-limited tangential forces. Force and yaw
equilibrium leave the in-plane rigid motion free. A full-field recovery
checks the contact and elastic equations at each accepted station. The
coupled pressure iteration adapts the relaxation from successive
residuals and checks the same force tolerance at convergence. The
report compares both coefficients and repeats the 0.40 path with half
steps from the same anchor. The native check uses the recovered support
forces and restores the same rigid displacement.

Add `--recovery-batch-size 12` to carry the support displacement through
the contact projection and recover the full fields together. Every step
still checks the recovered displacement, reactions, friction and exterior
clearance before saving. Add `--compare-serial` to repeat the half-step
path on the same factor with one right-hand side per recovery and compare
the timings and the fields at all twelve stations.
The force due to prescribed displacement uses the stiffness columns of
possible restraints. The full stiffness still supplies the elastic
reaction and equilibrium check on every recovered field. Station
summaries time RHS preparation, backsolve and field verification.

The projection cache also saves the support tangential columns. Their
key includes the ordered extra observation DOFs and the existing elastic
operator key. A later run can reload them with the same `--projection-cache`.
Each run still assembles and factors the elastic matrix and recovers its
full displacement fields.

Pass `--from-first-contact` the report from that high-load run and use a
separate output directory to check load history. Both 0.40 paths begin
from the undeformed specimen touching the fixture at zero load. They
use maximum early head steps of 0.012 and 0.006 mm, followed by the
same upper steps as the high-load run. The report compares forces at
common travels and fits all three measured stiffness windows.

Pass the resulting zero-load report to `--compare-full-friction` and
select a new output directory. This runs coefficients 0 and 0.20 at
the same press travels as the archived 0.40 path. The report retains
each stiffness error to the measured median and the force difference
at each matched travel. One 0.20 state is independently checked with
the native solver.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_lattice_coulomb_mesh.py \
  --reference outputs/structural-lattice-roller-contact/round-6-r12p5-coulomb-full-history/benchmark.json \
  --grid-report outputs/structural-lattice-roller-contact/round-5-r12p5/benchmark.json \
  --accelerate-library .agents/skills/structural-solver/native/target/release/libstructural_accelerate.dylib \
  --projection-cache outputs/structural-lattice-roller-contact/round-6-r12p5-projection-cache/columns \
  --output-dir outputs/structural-lattice-roller-contact/round-5-r12p5-coulomb-mesh-check
```

The lighter mesh uses its own contact nodes and starts from zero load
with the same material, fixture and 36 press travels. The report compares
head forces at those travels, stiffness in each measured window, and
path timing. The two meshes use separate response cache keys. One
comparison state is checked independently with the native solver.

### Published PLA+ tension across specimen geometries

Run the three-geometry comparison with the native release build and
scikit-fem 12.0.2 available in the benchmark environment.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_plaplus_tension.py \
  --output-dir outputs/structural-pla-geometry --repetitions 3
```

This benchmark reconstructs the dog-bone, circular-hole and U-notch profiles
from Figure 1 of [Boztepe and Haskul](https://doi.org/10.3390/polym18020243).
All three use the elastic properties chosen from the dog-bone tests. The two
other geometries test transfer of those properties. Displacement across a
centered 42 mm surface gauge is compared with the extension implied by the
published Figure 6 slopes at a common small axial force. The exact video
gauge placement and engineering stress area are assumptions. The report varies
transverse gauge placement and gives both net-area and gross-area conversions.
It also records mesh sensitivity, reaction balance, native wall time and an
independent scikit-fem solution on the finest grid. The measured slope
differences remain visible regardless of the numerical checks.

### Displacement-controlled drilled PLA plate

Download the [Baysal and Uslugil supplement](https://www.mdpi.com/article/10.3390/polym18182301/s1)
and run the benchmark with the native release build.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_pla_open_hole.py \
  --supplement supplement.zip --output-dir outputs/structural-pla-open-hole
```

The coupon represents the 100 mm section between the grips of the
[Schmeier et al. 6 mm drilled-hole test](https://doi.org/10.3390/ma16062293).
T10 assembly and the native CSR factorization solve prescribed axial grip
motion with both free and restrained transverse motion. The thickness
constants decouple out-of-plane contraction for the published plane-stress
comparison. The output checks the two digitized slopes against the supplements,
then compares force increments, pointwise force and slope. It uses the published
gross-section convention and interprets the engineering strain as the average
across the grip gap. The exact positioning of the experiment's strain measurement
remains unspecified. Results for the unperforated material tests in the same
study and for an independent print study use their published constants.

### Raw PLA+ compression curves

Download the six STWC and N-SCMC compression workbooks, the material properties
workbook, and the two matching STL files from [Saber et al., version 4](https://doi.org/10.17632/v7p6y654ft.4).
Run the extraction with a Python environment containing `openpyxl`, then use
the solver environment and native release build for the comparison.

```bash
python3 .agents/skills/structural-solver/scripts/prepare_pla_compression_data.py \
  --source-dir DATA --output outputs/structural-pla-compression/experiment.json
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_pla_compression.py \
  --source-dir DATA --experiment outputs/structural-pla-compression/experiment.json \
  --output-dir outputs/structural-pla-compression
```

The benchmark fits the measured crosshead response from 1 to 2.5 kN with an
intercept. The model uses the reported vertical tensile modulus and a stated
Poisson ratio. The straight tube uses a nominal STEP profile checked against the
published STL and a fixed base. A second run preserves the original tube's STL
facets to show sensitivity to meshing. The corrugated model uses its original
STL with the included base. The report checks mesh sensitivity, compares a
modulus calibrated on the straight tube against the separate corrugated tube
replicates, and computes the series compliance required to match the reference.
The force interval assesses elastic stiffness. The experiment's peak force and
post-buckling response require a separate model.

#### Holdout across forty corrugated geometries

Download the numbered STL and compression workbooks from the same version 4
dataset, together with `Geometric_Parameters.xlsx` and
`Mass_and_Crash_Indicators.xlsx`. The first command assigns ten calibration
cases by covering the four design dimensions. It assigns the remaining thirty
to the holdout before reading their force curves.

```bash
python3 .agents/skills/structural-solver/scripts/prepare_pla_geometry_validation.py \
  --source-dir DATA --tables-dir DATA --output outputs/structural-pla-geometry-validation/experiment.json
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_pla_geometry_validation.py \
  --experiment outputs/structural-pla-geometry-validation/experiment.json --source-dir DATA \
  --baseline outputs/structural-pla-compression/benchmark.json \
  --output-dir outputs/structural-pla-geometry-validation
```

Each case uses its original STL, fixed base, and axial displacement control.
If a volume mesh has a nonpositive Jacobian, the benchmark retries with the
smaller volume mesh target and records the outcome.
The benchmark compares held-out stiffness to the measured curves using the
tensile property, the straight-tube calibration, and a calibration-only
constant reference. The three geometry-dependent calibrations use a shared
modulus scale, a scale with measured mass, and a shared modulus with
nonnegative series compliance. A force–crosshead fit includes an intercept.
The report repeats the comparison with two nearby force windows and reruns four
prespecified geometries with the smaller volume mesh target.
Calibration constants describe this print process and measurement setup.

#### Independent PLA elliptical tube transfer check

Use the [McCann et al. PDF](https://doi.org/10.3390/app14177673) and the
corrugated-tube holdout report from the preceding workflow. The extractor
uses `pdfplumber` to convert the plotted vector traces into physical units.
It checks the specimen labels in Figure 12a against the peak loads in Table 8.
Figure 16 supplies four mid-height strain-gauge traces for each of three tubes.

```bash
python3 .agents/skills/structural-solver/scripts/extract_elliptical_tube_curves.py \
  --pdf PAPER.pdf --output outputs/structural-elliptical-tube-transfer/experiment.json
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_elliptical_tube_transfer.py \
  --experiment outputs/structural-elliptical-tube-transfer/experiment.json \
  --transfer outputs/structural-pla-geometry-validation/benchmark.json \
  --output-dir outputs/structural-elliptical-tube-transfer
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_elliptical_tube_strain.py \
  --experiment outputs/structural-elliptical-tube-transfer/experiment.json \
  --output outputs/structural-elliptical-tube-transfer/midspan-strain.json
```

The axial stiffness benchmark compares the nominal and measured cross-section
using independent compression coupon moduli for the two PLA batches. The tube
has an offset elliptical wall, a nominal length of 280 mm, a fixed bottom and
an axial displacement on the top. The comparison uses a linear fit from 20% to
40% of the published peak, with two additional windows and end-restraint and
mesh sensitivity checks. The transfer cases reuse the fitted modulus and
series compliance from the corrugated tube benchmark as sensitivity cases.
The strain-gauge comparison uses near-surface volume probes for the four sites
and normalizes their strain by the average stress convention of Figure 16.

#### Elliptical tube wall variation

Use the curves, axial stiffness results and gauge comparison from the preceding
elliptical-tube workflow.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_elliptical_wall_variation.py \
  --reference-dir outputs/structural-elliptical-tube-transfer \
  --output-dir outputs/structural-elliptical-wall-variation
```

The six sensitivity profiles match the reported mean wall and sample coefficient
of variation at four assumed cardinal sites on each end. The shapes cover
circumferential harmonics and smooth axial tapers. The outer profile, coupon
modulus and boundary conditions remain the same for each comparison. The
reported end measurements do not supply a spatial wall map.

The inverse diagnostic finds the depth of a stipulated smooth midspan thinning
profile that would reproduce the published stiffness with fixed end thickness.
It verifies the one-dimensional compliance estimate on five T10 models. The
inferred depths are conditional on the prescribed profile and coupon modulus.

#### Platen seating sensitivity

Run the frictionless rigid-platen benchmark with the extracted curves and
elliptical-tube reference from the preceding step.

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_elliptical_platen_contact.py \
  --experiment outputs/structural-elliptical-tube-transfer/experiment.json \
  --reference outputs/structural-elliptical-tube-transfer/benchmark.json \
  --output-dir outputs/structural-elliptical-platen-contact
```

The contact path condenses the elastic volume onto normal surface DOFs with
one sparse factorization. Each travel step enforces nodal nonpenetration and
compressive reactions. It uses the previous contact set to accelerate
successive steps. The benchmark checks two stepped elastic bars against their
closed-form forces and tests 0.05–0.50 mm linear gap ramps on the three
instrumented tubes. The gap ranges are sensitivity inputs. The report tracks
remaining gaps and defines a stable tangent as successive sampled slopes
within 0.1% of the flat reference. It also evaluates the mid-height strain
increments over the published force interval.

#### Elastic buckling of PLA elliptical tubes

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_elliptical_buckling.py \
  --experiment outputs/structural-elliptical-tube-transfer/experiment.json \
  --output-dir outputs/structural-elliptical-buckling
```

The local benchmark solves a displacement-controlled preload, integrates the
T10 geometric stiffness, and reuses the free elastic factorization for the
three lowest positive buckling loads. It checks fixed-end columns against
Euler theory and compares ideal elliptical tubes with the paper's elastic
equivalent-diameter estimate and measured ultimate loads. It records mesh
and platen-restraint sensitivity, modal residuals, and stage timings. The
normal-displacement plots show where ideal modes concentrate. Experimental
rupture and imperfection-sensitive collapse require separate validation.

On macOS with the Accelerate SDK, compile the same Cholesky implementation
used by the native static solver. Pass the resulting local library to the
benchmark with `--accelerate-library`. Use the same experiment and mesh
levels with SuperLU and Accelerate to compare both results and timing.

```bash
mkdir -p outputs/structural-elliptical-buckling
clang -O3 -dynamiclib .agents/skills/structural-solver/native/src/accelerate.c \
  -framework Accelerate -o outputs/structural-elliptical-buckling/libstructural_accelerate.dylib
```

#### Compression resistance of printed elliptical tubes

```bash
uv run --with pdfplumber python .agents/skills/structural-solver/scripts/extract_elliptical_tube_curves.py \
  --pdf PAPER.pdf --output outputs/structural-elliptical-resistance/experiment-pla.json \
  --design-output outputs/structural-elliptical-resistance/reference.json
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_elliptical_resistance.py \
  --reference outputs/structural-elliptical-resistance/reference.json \
  --output-dir outputs/structural-elliptical-resistance \
  --buckling-dir outputs/structural-elliptical-buckling/accelerate
```

The benchmark compares mesh-free capacity estimates and the reported design
resistances with all 24 experiments. It scores the original [effective-area
equations](https://doi.org/10.1016/j.engstruct.2015.12.020) using independent
coupon properties and the assumed wall imperfection of 0.05 times the mean
wall. The area audit retains the printed table entries, perimeter times wall,
and the exact area of an ideal uniform offset ellipse. The latter supplies
the geometry-only calculation and is included in its reported timing. On PLA,
the calibration holds out entire print batches or aspect ratios and fits one
factor from the remaining samples. The optional T10 comparison uses the
finest available modes from the preceding benchmark. The source audit also
compares the reported design loads with the formula evaluated at the reported
critical stress and with the algebraic lower limit of its slender branch.

#### Early softening of ABS elliptical tubes

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/extract_abs_compression.py \
  --pdf PAPER.pdf --reference outputs/structural-elliptical-resistance/reference.json \
  --output outputs/structural-abs-compression/experiment.json
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_abs_compression.py \
  --experiment outputs/structural-abs-compression/experiment.json \
  --reference outputs/structural-elliptical-resistance/reference.json \
  --accelerate-library outputs/structural-elliptical-buckling/libstructural_accelerate.dylib \
  --output-dir outputs/structural-abs-compression
```

Poppler extracts the native Figure 13 raster. Three color masks quantify
digitization sensitivity. The benchmark fits intervals of the measured peak
force and flags intervals interrupted by overlapped strokes. It compares all
seven ABS specimens with uniform T10 models, then checks platen seating and
wall-thickness sensitivity on the EHS21 outlier. The common fixture fit holds
EHS21 out. The inferred modulus and midspan thinning use EHS21's early fit
independently and quantify conditional explanations of the same signal.
The inverse wall is checked again on two grids concentrated at midspan.
The 1–4 mm seating ramps are sensitivity cases for EHS21.

#### Geometrically nonlinear compression

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_nonlinear_compression.py \
  --reference-dir outputs/structural-abs-compression \
  --accelerate-library outputs/structural-elliptical-buckling/libstructural_accelerate.dylib \
  --output-dir outputs/structural-nonlinear-compression
```

`scripts/nonlinear_solid.py` follows displacement-controlled equilibrium with a
total-Lagrangian St. Venant–Kirchhoff solid, a consistent tangent, and
backtracking. The solver treats the input mesh as its stress-free reference and
reuses the tangent factor while the free residual contracts. The benchmark
checks both force and bow amplification on a clamped column and compares the
measured pre-peak curves of two ABS tubes with specified first-mode geometric
imperfections. It records reaction equilibrium, platen work and strain energy,
using fixed coupon elastic constants. A path that stops retains the accepted
equilibrium states and the first unmet increment. Use
`--rebuild-every-iteration` for a timing baseline. The solid model covers
elastic pre-peak behavior. The benchmark also scales the elastic modulus
using the early displacement interval and checks the remaining intervals
with that same factor as a conditional sensitivity result.

#### Large-rotation cantilever benchmark

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_large_bending.py \
  --accelerate-library outputs/structural-tangent-reuse/libstructural_accelerate.dylib \
  --output-dir outputs/structural-large-bending
```

The T10 beam is fully clamped at its root. The driver prescribes Y
displacement along the neutral line of the tip and leaves the other tip
components free. An independent inextensible elastica gives the reference
reaction and shape through 64% length displacement. The report compares
matched load points across grids and checks force and moment equilibrium in
the deformed geometry. Reducing both cross-section dimensions with
`--section-scale 0.5 --grids fine` maintains the ratio of axial element size
to thickness for the slenderness check.
[Elastica reference](https://ntrs.nasa.gov/api/citations/19940028397/downloads/19940028397.pdf)

#### Nonlinear PLA three-point flexure

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_pla_flexure_path.py \
  --figure FIGURE18.png \
  --accelerate-library outputs/structural-tangent-reuse/libstructural_accelerate.dylib \
  --output-dir outputs/structural-pla-flexure-path
```

Use the native publisher Figure 18 raster. The script digitizes the envelope
of its six overlapping curves and uses the paper's nominal stress and strain
definitions to recover load and travel. It checks the two extreme peaks
against Table 7. The T10 path uses the same material-line fixture as the
linear flexure replay, with the independently measured tensile modulus.
The report also evaluates a slender-beam approximation with moving
frictionless contacts on circular supports. Support radii from 0 to 5 mm
are sensitivity cases because the exact radii are absent from the source.
[Figure 18 and test geometry](https://doi.org/10.3390/ma13010015)

#### Transfer from tensile and compressive coupons to PLA bending

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_pla_coupon_transfer.py \
  --tension-figure FIGURE12.png --compression-figure FIGURE16.png \
  --flexure-benchmark outputs/structural-pla-flexure-path/benchmark.json \
  --output-dir outputs/structural-pla-coupon-transfer
```

The program uses the native Figure 12 and Figure 16 rasters. It aligns
the long-prism and long-cylinder compression envelopes over the
8–18 MPa portion of the curves to account for seating. The monotone
coupon laws feed a plane-section moment–curvature calculation with zero
axial resultant. The beam model integrates that section response with
inextensible elastica kinematics and circular frictionless supports.
The 0–5 mm support radii are sensitivity inputs. Bending measurements
are held out from material construction. The comparisons stop at the
published tensile peak-strain markers or the mean compressive yield strain.
[Coupon and flexure data](https://doi.org/10.3390/ma13010015)

#### Reduced nonlinear compression

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_reduced_compression.py \
  --abs-benchmark outputs/structural-abs-compression/benchmark.json \
  --nonlinear-benchmark outputs/structural-nonlinear-compression/benchmark.json \
  --accelerate-library outputs/structural-elliptical-buckling/libstructural_accelerate.dylib \
  --output-dir outputs/structural-reduced-compression \
  --cases EHS21-48x20 --time-full
```

The reduced solver integrates the full total-Lagrangian energy over a fixed
basis and evaluates the resulting quartic polynomial in reduced coordinates.
The benchmark compares a linear lift with the first three buckling modes,
static derivatives, and enrichment from equilibrated displacement anchors.
It reports projected and reconstructed boundary reactions and verifies the
free-DOF residual on the original mesh at held-out displacements. The optional
timing comparison starts the full nonlinear path from reduced guesses and
checks the same full equilibrium tolerance. The report includes the cost of
training, polynomial construction, residual checks, and full correction. It
also times a first path initialized from static derivatives without nonlinear
training points.

#### Tangent factors across displacement increments

```bash
.venv/bin/python .agents/skills/structural-solver/scripts/benchmark_tangent_reuse.py \
  --abs-benchmark outputs/structural-abs-compression/benchmark.json \
  --accelerate-library outputs/structural-elliptical-buckling/libstructural_accelerate.dylib \
  --output-dir outputs/structural-tangent-reuse
```

The path-wide strategy keeps a valid factor through accepted increments. It
refreshes the tangent when residual contraction slows or the line search
rejects a stale factor. Rollback discards the factor before subdivision.
The benchmark compares reaction and the entire nodal displacement field at
matched requested displacements. The full equilibrium tolerance applies to
both strategies.

For reuse of sparse ordering and storage with fresh tangent values, build
the local library with `clang -O3 -dynamiclib native/src/accelerate.c -framework Accelerate -o libstructural_accelerate.dylib`
from this skill folder. Pass that library and `--reuse-structure` to the
tangent benchmark or `--reuse-factorization-structure` to the nonlinear
compression benchmark. The current lower-triangle pattern must match before
refactorization. A mismatch or unsuccessful Cholesky rebuild follows the
standard fresh-factorization and LU fallback.

## Gravity and known bore loads

The local model preparation path accepts single closed STL surfaces and preserves
source facets when generating volume elements. `scripts/loads.py` integrates T4/T10
body forces from explicit density and gravity, and planar T3/T6 cylindrical surface
pressure or half-bore bearing loads. Cylinder regions require explicit center,
axis, radius and tolerance; this is not interactive or general automatic hole
recognition. The page exposes self weight; the preparation API exposes cylinder
loads. See `web/README.md` for the precise input limitations.

Use `scripts/validate_loads.py --output-dir OUTPUT` to reproduce synthetic STL
bearing/pressure and cantilever self-weight checks. It runs native CPU/GPU solves,
checks resultants, reactions, source topology/volume and analytical beam deflection,
and writes HTML/JSON evidence. No bolt pretension, friction or contact is included.
