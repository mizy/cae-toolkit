# Model + conditions, shared native/browser solver

The user supplies a model and physical conditions. Python automatically creates an
initial T10 solid mesh and assembled equations. `core/` owns the CSR contract,
CPU f64 PCG (residual target at most 1e-8), symmetric diagonal scaling, GPU PCG kernels and f64 true-residual
verification. Native Rust and Rust/WASM call the same code and WGSL; JavaScript
owns the page only. The existing `native/` FEM program also calls `core/` in GPU
mode. Its CPU route uses faer sparse Cholesky with a sparse LU fallback.

## Build and run

From the repository root:

```sh
cargo build --release --manifest-path .agents/skills/structural-solver/core/Cargo.toml
cargo build --release --manifest-path .agents/skills/structural-solver/native/Cargo.toml
wasm-pack build .agents/skills/structural-solver/core --target web --out-dir ../web/pkg --release
.venv/bin/python .agents/skills/structural-solver/scripts/serve_web.py --port 18768
```

Open `http://127.0.0.1:18768/`. Enter model dimensions/units and material,
constraint and force. The local Python service prepares the model; all GPU
solving happens in the browser. This workflow requires Python locally; an already
exported equation JSON can also be solved from a static server without Python.
Automatic mode tries GPU then selects CPU f64 on failure or non-convergence, with
the actual backend and reason shown. The advanced panel forces GPU or Rust CPU f64, and imports existing equation JSON.
The local preparation service enables `reuseReference` for its equation cases.
The CPU path recomputes the true residual on the loaded equations and accepts
the reference with zero PCG iterations if it meets the CPU tolerance. CPU PCG
handles cases with reuse disabled or references that fail the check. This also
applies to automatic CPU fallback. Exported benchmark cases run CPU PCG for an
independent equation-solver comparison.
Built WASM and native binaries are ignored by Git and must be built after checkout.

Choose **自定义有效材料** to enter measured Young's modulus in MPa and Poisson's
ratio. Use values for the print process being analyzed. The result displays the
properties used, and the downloaded JSON records them in `metadata.material_properties`.

Choose **正交各向异性** and select the material JSON accepted by
`solve --orthotropic`. The page displays the three Young's moduli and the
material axes. The downloaded result includes the complete properties and axes.

For native model/condition analysis, create `input.json`:

```json
{"model":{"geometry":"box:100,10,10","units":"mm"},"conditions":{"material":"steel","fixes":["x_min"],"loads":["x_max: fx=1000"]}}
```

For measured isotropic properties, replace `"steel"` with an object such as
`{"young_modulus_mpa":2600,"poisson_ratio":0.37}`. The modulus is in MPa for
both `m` and `mm` geometry. The same material object works in a `--conditions`
file for standalone STL analysis.

For orthotropic materials, put the contents of the `solve --orthotropic` JSON
in `conditions.material`. The `axes` vectors are ordered by material directions
1, 2 and 3 in global coordinates. Moduli use MPa for every geometry unit.
See the [material file format](../SKILL.md#material-directions-for-solid-elements).

For several load cases on the same model, define `load_cases` in the standalone
CLI conditions and use `--backend cpu` or `auto`. Each case adds its loads to
the shared conditions. The solver assembles and factors the common stiffness
once, then reports displacement, residual and reactions for every case.

```json
{
  "material": "steel",
  "fixes": ["x_min"],
  "load_cases": [
    {"name": "down", "loads": ["x_max: fz=-5"]},
    {"name": "side", "loads": ["x_max: fy=4"]}
  ]
}
```

Use this object as the `--conditions` file for STL input or as the `conditions`
member of a model-and-conditions JSON. Shared `loads`, gravity or cylinder
loads apply to every case. The output JSON contains shared `coordinates` and
`metadata`, plus the named results in `cases`.

The standalone CLI also opens a local single-solid STEP with
`--model part.step --units mm --mesh-size 2`. Use `solve.py inspect-step` to
find the `cad-<id>` face selectors. Both the shared conditions and each load
case can include `loads` for uniform CAD traction and `bearing` for radial
bore pressure. For example, `{"name":"pin load","bearing":["cad-10: fx=6,fy=8"]}`
defines a 10 N radial bearing case. The result includes the STEP face and bore
metadata from the shared volume mesh.

For displacement control, put a `displacements` object in every load case.
The keys are face selectors. The listed global axes are constrained and the
values use the selected geometry length unit. Omitted axes on the face remain
free. For rigid control, an explicit zero holds that component at its original position.
Every case in a batch uses the same face/component layout so the free
stiffness can be factored once. Assign each mesh node and axis to at most one
constraint, including where selected faces meet. A zero-motion baseline is allowed.

```json
{
  "material": {"young_modulus_mpa": 2400, "poisson_ratio": 0.36},
  "fixes": ["cad-1"],
  "load_cases": [
    {"name": "start", "displacements": {"cad-6": {"x": 0, "y": 0}}},
    {"name": "pull", "displacements": {"cad-6": {"x": 0.1, "y": 0}}}
  ]
}
```

Use `inspect-step` to confirm the face IDs on the actual model. Displacements
can be combined with force loads. Each result's `displacement_reactions`
lists prescribed components in meters and the associated forces in newtons.
The sign is the force the displacement actuator applies to the model. The
result's integrated reaction includes all fixed and driven components.

For a compliant actuator, add `"series_compliance": {"cad-6": {"x": 0.00003}}`
to the shared conditions. Each listed component must appear in every case's
`displacements`. Compliance uses the selected input length unit per newton.
For input in `mm`, the example specifies 0.00003 mm/N. For each compliant
component, `displacements` gives the actuator command. The model solves
`command = part displacement + compliance × actuator force` with the selected
face moving uniformly along that component. A zero compliance keeps rigid
control. The output gives the actual `displacement_m`, the input
`commanded_displacement_m`, `reaction_n`, and `series_compliance_m_per_n`.
Multiple compliant components account for their elastic coupling. The batch
shares one stiffness factorization.

Add `"stress_probes": ["xmin,ymin,zmin:xmax,ymax,zmax"]` to the shared
conditions to measure the same physical boxes across the load cases. Coordinates
use the selected length unit. Each case reports mean von Mises stress and the
mean stress tensor. Sample positions and strain operators are prepared once on
the common mesh.

```sh
.venv/bin/python .agents/skills/structural-solver/scripts/analyze.py input.json --output /tmp/result.json
```

`--backend cpu` selects CPU f64. When local preparation has a native Cholesky
solution that passes the equation checks, `analyze.py` writes it directly and
skips serializing the CSR to an intermediate file. Other CPU cases are passed
to the Rust equation solver. For an already prepared CSR JSON:

```sh
.agents/skills/structural-solver/core/target/release/structural-equations /tmp/case.json gpu
```

The `scripts/solve.py solve` CLI defaults to CPU. It uses native faer for T10
and falls back to SciPy when native CPU execution fails. `--backend auto`
attempts Rust GPU for T10 and warns before retrying native CPU f64.
`--backend gpu` requires an available GPU and a converged solve. Reports
identify the actual algorithm.

## Algorithm and limits

GPU vectors and PCG state remain in device buffers across batches of up to 512
iterations. Sparse matrix multiplication and vector updates also compute partial
dot products across workgroups. Rust checks the candidate displacement against
the original f64 equations at each readback. It restarts from that residual when
the f32 loop finishes or its residual norm falls out of agreement. Native uses
Metal on supported Macs, and browsers use WebGPU. Explicit GPU failure is shown.
Browser automatic mode retries CPU and reports why.

In the browser, model generation supports boxes, the existing simplified one-body
hinge and single closed STL inputs, with linear elastic materials, axis-aligned fully fixed faces and equal
nodal forces. Initial box mesh size is half the smallest dimension. Generated
examples and solve outputs are ignored. Automatic mesh-convergence studies,
arbitrary CAD import, contact, shell/beam elements and midsurface extraction
remain future work; thin geometry must not silently be claimed as a shell model.
The local preparation service uses the native double-precision direct solver
for the reference when it is available. It checks the result against the
assembled equations and uses SciPy if the native reference fails. Exported
benchmark cases from `export_web_case.py` use SciPy. The result metadata names
the reference solver. This reference checks equation-solver agreement on the
same FEM assembly.
Small residuals alone do not establish mesh, physical model or peak-stress accuracy.

## STL, gravity and cylindrical loads

The page now accepts one closed, consistently oriented STL component (up to 10 MB).
Units must be stated explicitly; no hole filling or automatic repair is performed.
The volume mesher preserves the existing planar surface facets and creates linear-
geometry T10 elements. This can retain poor source surface quality; arbitrary STL
quality, intersecting surfaces and general assemblies are not validated by the
synthetic test. Fixed faces are still coordinate-extreme node selections; visual
picking and general surface-region assignment are not implemented.

For self weight, set the external force components to zero, enable **包含自重**,
and specify density in kg/m³ and acceleration in m/s². Density is an explicit
assumption, not inferred from the STL. The 7850 kg/m³ initial value is a steel
example; changing material does not determine the actual part density.

The preparation API also accepts `conditions.gravity`, `conditions.density`, and
`conditions.cylinder`. A cylinder region is explicitly specified in SI units:

```json
{"type":"bearing","center":[0.05,0.02,0.004],"axis":[0,0,1],"radius":0.006,"tolerance":0.0002,"force":[1000,0,0]}
```

`type: "pressure"` uses `pressure_pa` instead of the force. Pressure acts into the
solid on the selected bore; bearing uses a compressive half-bore cosine pattern,
normalized to the requested projected force. Incomplete cylindrical selections or
large resultant-direction errors are rejected. T6 load integration currently
requires planar facets with straight midside nodes. This is a known-region linear
load approximation, not bolt contact, friction, torque or pretension simulation.
The page currently configures gravity and fixed/nodal loads; cylinder loads are
supplied through the preparation API or a prepared equation JSON.

Reproduce the synthetic through-hole, uniform pressure and self-weight checks:

```sh
.venv/bin/python .agents/skills/structural-solver/scripts/validate_loads.py --output-dir .agents/skills/structural-solver/outputs/loads-validation
```

The output includes source STL, equation JSON files, `validation.json`, a plot and
`validation.html`. It checks both native CPU and GPU plus load resultants/reactions,
STL topology/volume preservation and the gravity cantilever analytical deflection.
`browser-check.html` runs the same cases through WebGPU when the skill directory
is served over localhost; it reports results on screen. It requires a built WASM
package. Browser file upload acceptance is separate from equation-solver validation.

## Self-contained CLI package

On macOS Apple Silicon, `scripts/package_cli.py` bundles the Python/Gmsh/SciPy
preprocessor, the native direct reference solver and the Rust/wgpu equation
solver. Both package formats run with
their bundled runtime. Build with the solver environment's Python after
installing `requirements-package.txt` into that environment.

```sh
.venv/bin/python .agents/skills/structural-solver/scripts/package_cli.py
.venv/bin/python .agents/skills/structural-solver/scripts/package_cli.py --layout onedir
```

The default single-file build writes `outputs/cli-release/structural-solver`
under this skill. The directory build writes
`outputs/cli-release/directory/structural-solver/structural-solver` and keeps
dependencies in the adjacent `_internal` directory. Move that entire bundle
together. The directory layout reads the included dependencies directly on
each run. Use `--output-dir` to select another build location.

Both the packaged executable and `scripts/analyze.py` accept:

```sh
structural-solver --model part.stl --conditions conditions.json --units mm --output result.json
structural-solver input.json --backend auto --output result.json
```

`conditions.json` is the physical-conditions object (material, fixes, loads,
optional density/gravity/cylinder). Units are mandatory for direct STL input.
The release configuration has been tested only on macOS arm64; build/validate a
separate package for other platforms. The smaller `structural-equations` binary
is pure Rust and still accepts prepared CSR equations only.
