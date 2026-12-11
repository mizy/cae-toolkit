---
name: lightweight-cfd
description: Configure, simulate, compare and replay low-speed single-phase channels, extruded sections and finite-span STL bodies in Rust/wgpu on native and WebGPU. Validate pressure, force, conjugate heat transfer, fixed-domain melting/freezing, buoyancy, in-plane loading acoustics, dilute particle transport and accelerator performance.
---

# Configurable low-speed flow

Serve the browser workbench with `python3 -m http.server 8741 --bind 127.0.0.1 --directory web` from this directory. Open the [case library](http://127.0.0.1:8741/) to select a case or a comparison tool. Each selection has a shareable `?case=` URL. Local snapshots can be added through the same-origin manifest keys `local` and `cut` in `workbench-inspections.json`. Solver pages use a secure context (localhost or HTTPS) and WebGPU. Rebuild with `wasm-pack build --target web --out-dir web/pkg`.

Set `"dual_momentum": true` in a local MAC case to test staggered control volumes on a single-level or locally refined grid. Use the parent cell count as `max_cells` for the single-level control. The native `--local-mac` and browser `solve_local_mac_json` entry points share the Rust implementation. The two-level path assembles the momentum volumes from the clipped leaf cells, uses shared edge fluxes, and checks the sum of the clipped apertures against each pressure face. It uses the local MAC pressure projection and per-step acceptance checks. Treat the two-level path as experimental until matched physical flow-field comparisons pass.

For a budgeted geometry-based layout, set `"narrow_wake_refinement": true`. The solver keeps the STL cut region and wall clearance on the fine level, then uses the remaining `max_cells` for a narrower downstream region. Both regions are reported in the mesh snapshot. The mesh is fixed during a run.

For a fixed-condition 3D local solve, use `--local-mac MESH.stl CASE.json --steady POLICY.json` or the browser WASM entry `solve_local_mac_steady_json`. The policy accepts `{}` for defaults. The inlet ramp and an inlet-to-outlet transit time are included in warmup. The monitor samples velocity, pressure, and both port flows across adjacent windows. The default 60 s wall budget and `max_steps` cap return the last accepted field and a budget status when confirmation is incomplete. `--steps` still advances an exact number of transient steps.

For 3D transient local MAC, `"adaptive_time_step": {"target_cfl": 0.8, "min_step_s": 0.00001, "max_step_s": 0.000028}` selects a physical step independently of the mesh policy. Set `time_step_s` within the bounds. Omit the object or set it to `null` to use fixed steps. Run `--local-mac MESH.stl CASE.json --until-time SECONDS` or `solve_local_mac_until_json` on WebGPU to compare frames at the same physical time. The solver reports accepted time, last step, and rejected CFL trials. Transient CFL controls do not enable steady pseudo-time.

Fast and fine configurations can set a mesh budget, a transient step policy and an accuracy target independently. When using the planar AI initial-flow bridge, include prediction, projection and final correction in the speed comparison. The planar bridge and the 3D local MAC `--steady` monitor do not supply a 3D cut-cell initial field or a pseudo-time integrator.

Open the built-in Ahmed cut-cell workbench at `/?case=ahmed-cut-mac`. Build its browser package with `wasm-pack build --release --locked --no-opt --target web --out-dir web/pkg-local-mac`. Use Fine for the original-case validation baseline and Quick for short checks with coarser farfield spacing and adaptive physical steps. Both presets retain the same inlet, walls, second-order momentum scheme and requested physical output time.

With `dual_momentum` enabled, the case JSON defaults to `"momentum_scheme": "linear_upwind"`. This bounded second-order scheme reconstructs the upstream value at the actual open-panel centroid and limits it to the donor stencil's range. Underdetermined donor gradients fall back to first order. Set `"momentum_scheme": "upwind"` to reproduce the old first-order default, or `"momentum_scheme": "linear"` to interpolate the two neighbouring values at the shared panel. The solver writes the resolved scheme to the exported case. Legacy inputs that explicitly select `dual_reconstruction`, `dual_centroid_reconstruction`, or `cut_transport_correction` continue to use their requested reconstruction. Both entry points validate that an explicit scheme is used separately from those flags.

On this path `"wale_coefficient": 0.325` selects experimental WALE and `"smagorinsky_coefficient": 0.12` selects experimental static Smagorinsky. Set at most one coefficient. Both estimate viscosity from the accepted velocity gradient using the nominal leaf filter width. They add normal and cross shear to the shared momentum fluxes and include the added diffusion in the transport check. Viscous traction on the physical walls still comes from the cut-wall treatment. Omit both coefficients for molecular transport.

`"dual_centroid_reconstruction": true` enables a bounded near-wall advection experiment on the two-level cut-momentum path. It fits same-component MAC face velocities at their clipped opening centroids and evaluates the donor at the shared momentum-face centroid. Rank-deficient stencils fall back to upwind. The pressure graph and existing wall-stress law are unchanged. Use it separately from `dual_reconstruction`. The Ahmed slant shear and wake acceptance are still open.

On the two-level dual mesh, `sealed_wall_transfer` carries tangential molecular wall friction from a sealed fluid sliver to adjacent active velocity faces through their open panels. `cut_transport_correction` blends up to one quarter of the receiving velocity into the upwind value on supported transverse momentum panels near a cut surface. Test the latter separately from both reconstruction flags. Both options default to false. See the [Ahmed 35° wind-tunnel comparison](benchmarks/external-accuracy/validation-sequence.md#ahmed-35-折角与封格壁面) for measured effects.

To add the optional Ahmed pressure A/B, run `python3 scripts/prepare_ahmed_pressure.py OUTPUT_DIRECTORY` with a new output directory. Serve that directory and open `/?case=ahmed-gaussian`. The preparation command generates the native snapshot, builds the matching WebAssembly package, and registers `localPressure` for that preview. Use [the cut-cell benchmark notes](benchmarks/external-accuracy/cut-geometry.md) for case details and commands.

## Case and run entry points

Browser and native use the same SI JSON case and Rust validator. In the browser, edit geometry, density, viscosity, inlet speed/profile, wall condition, outlet reference, cell size and time step, or import a local case file. Export the current input or the complete replay controls with metrics. The [A/B page](web/compare.html) runs two cases to the same physical time and exports final sectional diagnostics and the mean/variation of drag over a specified physical window.

Native examples from this directory:

```sh
cargo run --release -- --case examples/skew-prism.json --steps 240 --json
cargo run --release -- --case examples/duct.json --steps 240
cargo run --release -- --case saved-flow-run.json --json
```

The original positional form `cargo run --release -- 480 1 learned plane` still runs the reference square. Both clients call `Solver::from_case` and `advance_batch`. For a recorded run they use the same Rust replay cursor. Exported revision, GPU, one-based control events, batch sizes, actual solver paths and tolerances identify the computation. Replays recompute the field through the solver. See [worked examples](examples/README.md).

## Dimensional accuracy benchmarks

Open an accuracy benchmark from the [case library](http://127.0.0.1:8741/) and switch among its available analytical, independent CFD or experimental references. The [1D Poiseuille case](http://127.0.0.1:8741/?case=poiseuille-1d) has steady and startup tabs that compare the solver and analytical solution at the same vertical coordinates. Run the [native report generator](benchmarks/dimensional-accuracy.md) to produce new JSON and Markdown reports.

## Two-dimensional cut-face MAC

From the same workbench case library open [the pressure-driven plane channel](http://127.0.0.1:8741/?case=planar-channel), [35-degree expansion](http://127.0.0.1:8741/?case=planar-ramp), or [square wake](http://127.0.0.1:8741/?case=planar-square). Each offers startup playback from accepted fields, a fresh WebGPU run and a steady tab. The plane channel uses the analytical Poiseuille solution. The expansion and square use independent body-fitted FEM on common complete fluid cells. Their scene panels link to the editable JSON and cut-grid inspector. [Methods and measured errors](benchmarks/dimensional-accuracy.md#xy-obstacle-comparisons)

Use `physics: "planar_mac"` in a [case JSON](web/samples/planar-ramp.json). `geometry.bounds_m` contains the lower and upper XY corners. `geometry.solids` accepts simple closed polygon outlines with an implicit final segment, including wall-attached solids. Leave it empty for a clear channel. Select `grid.cells: [nx, ny]` for uniform spacing or `grid.cell_edges_m: [x_edges, y_edges]` for explicitly graded spacing. Specify a uniform left velocity inlet, a right pressure outlet, and independent `slip` or `no_slip` bottom and top conditions in `boundary_conditions`. Solid contours are stationary no-slip. Fluid properties, step size, ramp and acceptance limit use SI. The planar path handles single-phase incompressible flow and defaults to bounded `linear_upwind` on the actual open-face centroids.

```sh
cargo run --release -- --case web/samples/planar-ramp.json --mesh-only
cargo run --release -- --case web/samples/planar-ramp.json --steps 1600 --face-fields
```

The XY graph shares the Rust/wgpu cut momentum and pressure solver with native and WebGPU. Unit depth is used to integrate exact areas and openings. It allocates one pressure value per active XY cell and only X or Y normal velocity faces. Outputs are per unit span. `cell_field` rows are `[u_m_s, v_m_s, pressure_pa]`, referenced by `grid.cells[].value_index`. Optional `face_field` rows follow `grid.faces` and contain `[accepted_normal_m_s, signed_flux_m2_s, predicted_normal_m_s]`, oriented along the positive coordinate axis. The shared-face incidence, open length and centroid are available without a GPU through `planar_mac_grid_json`. Open a browser session with `PlanarMacSession.open`, advance it with `advance`, and obtain a snapshot with `snapshot_json`.

## Steady stopping under fixed controls

Choose the [steady runner](http://127.0.0.1:8741/steady.html) or [compare two designs at their own settled states](http://127.0.0.1:8741/steady.html?example=pair). The native entry point is `cargo run --release -- --steady CASE.json [POLICY.json]`. Physical cases start from rest by default. A validated planar pressure-driven case can carry a conservative velocity guess for a steady solve. Steady records can be imported again, and ordinary `--case` replay consumes their exact accepted step count and batch schedule. A saved run with time-varying controls requires an explicitly chosen fixed physical case for a new steady solve.

The policy uses `window_s`, `max_steps`, `consecutive_windows`, `relative_change`, `rate_fraction`, and absolute limits `velocity_absolute_m_s`, `pressure_absolute_pa`, `thermal_state_absolute_k`, `drag_absolute_n`, `flow_absolute_m3_s`. The GPU measures every physical step against the window anchor. Local face velocities, fluid pressure and the available sensible/latent thermal state are checked alongside total drag, section pressure drop and both signed port flows. Five-window cumulative field changes and conditional monotone-tail estimates screen for slow drift. The pressure projection tolerance is part of the physical case and continues to apply separately on every accepted step.

The replayable JSON includes a `steady` assessment with policy, last complete or partial observation, passing streak, projection peak and up to 64 recent windows. Terminal states include `settled`, `budget_exhausted`, `failed`, and `cancelled`. A/B flow differences are announced only when both runs pass. See [algorithm, long-run field comparisons and measured costs](benchmarks/steady.md).

## Three-dimensional water–air VOF

Open the [WebGPU water tank](http://127.0.0.1:8741/vof.html) and start the dam release or choose the hydrostatic tank or periodic transport check. The browser accepts the same `physics: "vof"` case as the native CLI. Adjust the box position/height, inspect the computed liquid surface and scalar slices, and export accepted probe histories or packed fields. The VOF crate owns the variable-density pressure projection, geometric transport, SI configuration, GPU buffers and batch rollback. VOF cases default to `momentum_scheme: "muscl_minmod"`. Choose `"upwind"` to reproduce the earlier first-order momentum transport. The browser selector starts the current case from its initial state, and both runtimes record the resolved scheme. The tank uses free-slip impermeable solids and a vented top, with gravity and molecular viscosity. [Physics, supported cases, numerical limits and MARIN data comparison](benchmarks/vof/README.md)

The [vehicle water-impact preset](http://127.0.0.1:8741/vof.html?example=car) includes a stationary generic hatchback, four fixed wheels and a released water column. Inspect the free surface, passive water markers, speed or pressure sections, instantaneous liquid contact on voxel faces, and the depth ahead of the front wheels. Both runtimes accept [the same case](web/samples/vof-car.json). [Interpretation and verification](benchmarks/vof/README.md#汽车涉水)

The [coolant reservoir preview](http://127.0.0.1:8741/vof.html?example=degas) follows resolved air pockets in water at rest, with a vented headspace. Read the gas fraction on a slice and the gas inventory below the marked height. Enclosed air uses the same MAC operator with a preconditioned conjugate-gradient pressure solve. [Case, mesh sensitivity and limits](benchmarks/vof/README.md#冷却液储罐中的夹气)

```sh
cargo run --release -- --case web/samples/vof-dam.json --steps 400 --json
wasm-pack build vof --release --target web --out-dir ../web/pkg-vof
```

## Pressure-driven internal flow

Use `inlet: "pressure"`, `inlet_pressure_pa` and `outlet_pressure_pa` to drive a channel at fixed head. Omit `inlet_speed_m_s` or set it to zero. The normal speed at the inlet is solved and the displayed inlet speed is its signed area mean. The imposed end-face pressure difference and the measured first-to-last cell-column pressure drop are separate quantities. Both end pressures apply from the start. The pressure-driven operator uses local fluid momentum and explicit viscous terms at both open faces, plus a half-cell pressure gradient. A pressure lift and optional coarse correction support arbitrary accepted obstacle masks. A case with excessive computed face speeds fails the advective plus diffusive transport check and restores accepted state. Pressure values are fixed over a replay. Pressure inlets support reverse flow and the thermal and particle paths sample the solved faces.

Open the [pressure-driven wind tunnel](http://127.0.0.1:8741/?example=pressure-splitter) or [compare delivered flow at fixed pressure](http://127.0.0.1:8741/compare.html?example=pressure-splitter). Run `cargo run --release -- --case web/samples/pressure-splitter.json --steps 800 --json` for the same input. [Startup analysis, independent FP64 fields, refinement and timing](benchmarks/pressure-ports.md)

A graded isothermal duct can prescribe a velocity profile on its open −X faces with `axial_inlet_profile`. The y-fast array stores positive multipliers with an open-face area mean of one and zeros on solid faces. The +X opening uses the outlet pressure reference. The voxel mask encloses one connected fluid region and seals the periodic z seam. Section-integrated pressure correction controls flow imbalance, and the fine pressure solve still checks every fluid cell. [Industrial experimental inputs and validation](benchmarks/industrial-accuracy.md)

An axial duct can also use `cut_geometry` for a conservative shared-aperture pressure projection and a fractional-volume momentum update. Very small cells are sealed and the removed volume is reported. A graded duct can opt into `turbulent_wall.roughness_m` to replace the near-wall viscous stress with an equilibrium wall stress. The pressure solver uses the FP32 fast path first and applies a connectivity-aware PCG correction when needed. [Geometry, output arrays and audit commands](benchmarks/external-accuracy/cut-geometry.md)

A separate [3D MAC versus D3Q19 WebGPU benchmark](benchmarks/duct-mac-lbm-webgpu.md) uses a velocity-driven splitter with a spanwise ledge, common pressure and flow-share tolerances, GPU buffer counts, a fine-grid reference and a measured warm-start control. The [held-out guide-plate warm-start study](benchmarks/duct-geometry-warm.md) compares a trained initial field, a mapped prior, fresh coarse-grid prolongation and cold MAC on the same WebGPU acceptance gates.

For a new uniform Cartesian voxel case, the [independent AI predictor bridge](scripts/field-feedback/README.md) predicts three-dimensional MAC initial fields from geometry and boundary conditions, runs numerical correction in Chrome WebGPU or native Rust, and exports accepted browser fields for retraining. The [multi-geometry evaluation](benchmarks/ai-cfd-general-field.md) compares the actual checkpoint before and after feedback training, including a held-out tandem layout.

## Streamwise flow distribution

Open the [splitter comparison](http://127.0.0.1:8741/compare.html?example=splitter), or select **测量截面分流** on the main page to inspect an accepted snapshot. The A/B page can also measure this quantity for two uploaded cases. Move the cursor from inlet to outlet to inspect connected openings, physical area, signed volume flow, backflow and each opening's share of forward flow. The longitudinal view uses the middle z layer. The sectional map uses the entire periodic span. One-to-one A/B matches require overlapping openings on the same physical grid. Different lattice spacings have independent cursors. The A/B report flags geometrical changes that leave every occupied voxel unchanged.

Native CLI output `--sections` works with `--case` and `--stl`. It returns the normal replay inputs plus `streamwise_sections`. The `stations` array is ordered by x-face index including both ends. Each `opening_ids` map uses y-fast, then z order, with zero for a closed face. The four-connected openings use periodic z adjacency. Reverse flow is a nonnegative magnitude, net flow points in +x and net mass flow is in kg/s. The forward share is null if the total forward flow vanishes. Measurements are instantaneous and cover the modelled span in metres on both layouts. Export and re-import the measurement to recompute its physical state. [Grid sensitivity, flux checks and costs](benchmarks/splitter-flow.md)

## Field snapshots

Select **导出全场 VTI** on the main solver page to save one accepted instantaneous field. Import that file using the existing case/run button to replay its recorded inputs. The native CLI supports the same VTI input, plus direct STL-to-field export. Open the file with a VTK ImageData reader or use the Python reader in `scripts/check_field_export.py` for NumPy arrays. The VTK and NumPy packages are required for this script, and the independent flow comparison uses SciPy.

```sh
cargo run --release -- --stl web/samples/tapered-block-mm.stl --scale-to-m .001 --steps 64 --vti > /tmp/body.vti
cargo run --release -- --case /tmp/body.vti --json > /tmp/replay.json
python3 scripts/check_field_export.py /tmp/body.vti --cpu-flow
CFD_VALIDATION_PYTHON=python3 node scripts/check_dual_runtime.mjs --volume --thermal --fields
```

The file includes cell pressure, gauge-free kinematic pressure, cell velocity, solid mask, divergence and the complete staggered MAC faces. Temperature and material liquid fraction are included for the corresponding models. `read_field(path)` returns metadata and NumPy arrays with z/y/x dimensions and trailing vector components. For example, `arrays["velocity_m_s"][4, :, :, 0]` is streamwise velocity on the fifth XY plane. The embedded replay, solver revision, units, grid origin, component offsets, pressure datum, physical time and projection tolerance identify the sample. The history and Rust exporter check the accepted batches before labelling the file. [Field contract, independent checks and measured costs](benchmarks/field-export.md)

## AI training and predicted initial velocity

Use `scripts/ai_pressure_bridge.py export` to convert a fixed-pressure planar VTI trajectory to the sibling AI solver’s training format. Use `solve` with an unseeded case and a trained checkpoint to produce a CFD-checked steady report. The optional external predictor runs locally in Python. Its materialized initial field replays on native and browser WebGPU. See the [training recipe, accuracy limits and end-to-end measurements](benchmarks/ai-pressure-bridge.md).

## Three-dimensional STL geometry

Open the [closed Ahmed wind tunnel](http://127.0.0.1:8741/volume-preview.html?case=wind-tunnel) to switch stationary test-section walls and run steady or transient flow on WebGPU. Build its package with `wasm-pack build --release --target web --out-dir web/pkg-tunnel -- --features wide-span`. The native case accepts `wind_tunnel` with independent `floor`, `ceiling`, and `sides` values of `slip` or `no_slip`. Both lateral faces are impermeable. Use the same case with `--case … --vtr`; an empty test section is accepted for baseline runs. [Wind-tunnel and industrial A/B results](benchmarks/industrial-mac-upgrade.md)

Set `turbulent_wall.floor_only` to `true` to apply the equilibrium stress to the no-slip tunnel floor while retaining the selected viscous stress on the body, ceiling, and sides. Use an empty test section with the same grid and inlet to compare the predicted floor boundary layer with the experiment before evaluating the body loads or wake.

Open the [3D wind tunnel](http://127.0.0.1:8741/volume-preview.html). The default 25° Ahmed case uses the downloaded, closed benchmark STL including four ground supports on a 96 × 40 × 64 graded Cartesian grid. The shared MAC solver applies a stationary immersed wall at 4,161 area-weighted points on the registered STL. The viewer can display either the triangles or the cell-centre solid mask. [Surface slip, leakage and wind-tunnel comparison](benchmarks/external-accuracy/immersed-wall.md). [Geometry provenance and reproduction](benchmarks/external-accuracy/ahmed-source.md). Slice mesh edges follow the physical cell coordinates used by the flow solver. Select the [experimental Smagorinsky comparison](http://127.0.0.1:8741/volume-preview.html?case=ahmed-les) to run the same Ahmed mesh with subgrid stress. Both cases show total lift and drag. [Three experimental wake planes, load spectra and wall treatment](benchmarks/wake-loading-les.md). The [cylinder at Re 100](http://127.0.0.1:8741/volume-preview.html?case=cylinder&grid=5) opens on a developed signed-vorticity slice at 3.20 s. The [finite-span tapered STL](http://127.0.0.1:8741/volume-preview.html?case=tapered&grid=5) opens at 0.48 s. The cylinder and tapered STL both support 5 and 10 mm uniform resolution. [Cases, probe measurements and Ahmed wind-tunnel comparison](benchmarks/wake-and-ahmed.md) · [3D MAC field, force and gap-flow accuracy against FEM and wind-tunnel measurements](benchmarks/external-accuracy/README.md)

The mz-3d-viewer workbench reads an accepted native volume. The canvas spans the full workspace width. The configuration dock opens beneath it and starts collapsed. Use the native navigation cube, viewport menu or right-click to orient the view, look normal to the active slice, fit the domain or switch projection. The same bottom dock is available in fullscreen.

Transient mode automatically replays and continues on WebGPU on page load. Both velocity and pressure slices refresh at each accepted batch. Sweep a plane through the volume or use the position slider to hold it at one station. For the immersed-wall Ahmed case in original-surface mode, cut polygons and grid lines follow the actual STL section. The fluid-side polygons are coloured by the selected field. When a cut cell has its centre inside the solid, its exterior colour is reconstructed from nearby exterior field values on the same section. The wall-points overlay shows the STL contour intersections with the slice grid in yellow and the actual solver markers in the current lattice layer in pink. Choose the voxel mask representation to examine the cell-centre classification. Instantaneous streamlines and animated passive tracers sample the current velocity and can be toggled independently. The particle animation respects reduced motion. Steady mode starts a separate monitored run from rest. Each mode retains its physical state when paused. The graded case supports isothermal flow with a prescribed uniform inlet and physical edge coordinates in VTK RectilinearGrid (.vtr). A case with registered surface quadrature uses immersed direct forcing. Omitting the quadrature selects the voxel-wall solver.

To rebuild the static page, run the following in this skill directory. The viewer SDK checkout needs its dependencies, source NavCube module and built package (`pnpm build:pkg`). The static server only needs the resulting web directory. The scene adapter uses mz-3d-viewer 0.1.0, built from SDK revision `529afd2609d387f53bf70c750ac739c374eaa8cf`. The [Canvas compatibility preview](http://127.0.0.1:8741/volume-preview.html?classic) and portable HTML can also display native results offline.

```sh
node scripts/build_volume_viewer.mjs /path/to/mz-3d-viewer
python3 scripts/ahmed_case.py web/samples/ahmed-25.json
cargo build --release --features wide-span
python3 scripts/refresh_volume_sample.py target/release/lightweight-cfd --case web/samples/ahmed-25.json --steps 1536 --stem ahmed-25
python3 scripts/ahmed_case.py /tmp/ahmed-les.json --smagorinsky .12
python3 scripts/refresh_volume_sample.py target/release/lightweight-cfd --case /tmp/ahmed-les.json --steps 1536 --stem ahmed-les
wasm-pack build --target web --out-dir web/pkg-ahmed -- --features wide-span
cargo build --release --features refined-volume
python3 scripts/cylinder_case.py --fine /tmp/cylinder-fine.json
python3 scripts/refresh_volume_sample.py target/release/lightweight-cfd --case /tmp/cylinder-fine.json --steps 2560 --stem cylinder-refined
python3 scripts/refresh_volume_sample.py target/release/lightweight-cfd --refined
wasm-pack build --target web --out-dir web/pkg-refined -- --features refined-volume
cargo build --release
python3 scripts/cylinder_case.py /tmp/cylinder-coarse.json
python3 scripts/refresh_volume_sample.py target/release/lightweight-cfd --case /tmp/cylinder-coarse.json --steps 1280 --stem cylinder-preview
python3 scripts/refresh_volume_sample.py target/release/lightweight-cfd
wasm-pack build --target web --out-dir web/pkg
python3 scripts/package_volume_preview.py /tmp/CFD-3D.html
```

The native CLI and browser run the same Rust parser and cell-centre classifier for binary or ASCII STL. Try the [finite-span tapered block](http://127.0.0.1:8741/?example=tapered-block). Select the STL unit explicitly in the browser. Native examples:

```sh
cargo run --release -- --stl web/samples/tapered-block-mm.stl --scale-to-m 0.001 --steps 96 --json
cargo run --release -- --stl web/samples/tapered-block-mm.stl --scale-to-m 0.001 --center --case-only > /tmp/volumetric-case.json
cargo run --release -- --case /tmp/volumetric-case.json --steps 96 --json
```

Add `--settings path/to/case.json` for grid spacing, physical properties and flow boundaries. The STL supplies the new geometry and uses all eight span planes. For original placement, coordinates times the user scale are in the tunnel reference frame. Centred placement additionally translates the solid towards 35% of the domain length and the midplanes, preserving orientation and size with cell clearance. A centered import that cannot fit reports a minimum mesh spacing. Increasing spacing also coarsens the sampled geometry.

The classifier audits facet/edge winding, edge closure and nonzero shell volume, then intersects x rays through yz cell centres. It supports nested shells at the classification stage. A flow case requires a connected solved fluid region and clearance at the tunnel boundaries. Full triangle self-intersection certification and general CAD repair need a geometry tool. Imported source and occupancy fingerprints, unit conversion, original/final bounds, translation, original/raster volume and volume error are inspectable. Source metadata binds the raster to its physical spacing. Results and replays contain the voxel runs and work independently of the original STL file.

The volume case solves for all three velocity components in 96 × 40 × 8 cells with periodic z. Each plotted XY layer can be inspected while paused. Force includes streamwise pressure and y/z wall shear over the complete raster surface. Global pressure/speed extrema and the mean section diagnostics are independent of the displayed layer. The oriented STL importer is a closed-solid path; obstacles can also enter directly through validated volume runs. Compare volume-based designs using the whole-body force (N) and total inlet/outlet flow (m³/s).

## Physics and discretization

The grid has 96 × 40 cells in the cross-section. A case can use an empty channel, an obstacle described by rectangular bounds, or an extruded simple polygon in metres. Cell size controls domain extent. Plane mode exploits span invariance; full mode evolves eight periodic layers of the same prismatic geometry. Raster diagnostics report occupied cells and the difference between polygon area and cell-centre occupancy area. Velocity inlets support uniform and parabolic profiles. A pressure inlet sets static pressure on both physical ends and solves both normal boundary fluxes. The outer y walls can be slip or no-slip; obstacle surfaces are no-slip. Output pressure includes the specified outlet reference. The reported static pressure drop uses the mean kinematic pressure difference between the first and last fluid columns multiplied by density. Inlet/outlet flow is per metre of span.

The legacy square defaults to 0.01 m cells, a 60-step inlet ramp, 0.0025 s steps, density 1 kg/m³ and kinematic viscosity 0.0008 m²/s. Cases use an explicit inlet advection/diffusion stability check based on their own spacing, viscosity, time step and inlet profile.

Velocity lives on MAC faces. Momentum uses minmod-limited convection and explicit viscosity. The browser renders the spanwise slice directly from the GPU. Drag is the integrated pressure and tangential viscous force, per unit span. Finite blockage, limited near-wall resolution and temporal error affect quantitative drag.

## Uniform-grid laminar wall flux

Start the [resolved-gap case](http://127.0.0.1:8741/?example=laminar-gap) or pass [its SI configuration](web/samples/laminar-gap.json) to the native CLI. Set `wall_flux` to `quadratic` on a uniform or graded MAC grid to reconstruct wall-normal gradients from two adjacent tangential face-strip averages. The same wall stress contributes to momentum diffusion and obstacle drag. The solver checks the explicit transport limit against local face velocities and restores the last accepted batch on failure. Cases that omit this option use `linear`. See [matched FEM, browser and native comparisons](benchmarks/external-accuracy/wall-flux.md) for tested geometries, timing and remaining pressure-force error.

## Pressure operators

For the symmetric case, cosine transforms diagonalize the unobstructed rectangular-duct Poisson problem. The 32 blocked links provide 32 normal pressure jumps. A fitted response operator maps those jumps to a fluid-domain correction. Two decoders use the same online projection:

- The default operator stores a symmetric 32 × 32 boundary response in 2,112 bytes. At initialization the harmonic extension reconstructs the spatial weights. At each step WGSL applies those weights to the current jumps. The discrete Poisson equation is linear. The small model could also be obtained by solving for its basis responses directly.
- The coordinate radial-basis network uses 82 nonlinear and polynomial features with trained output weights for 32 fields and an explicit near-wall patch. Selecting it evaluates its spatial decoder once; each step contracts the cached outputs against new boundary jumps. Both models are specific to this geometry and boundary stencil. Retrain offline with `python3 scripts/train_boundary_lift.py` (NumPy, SciPy).
- Numerical mode applies damped coarse correction and fine red–black SOR. Full 3D may also use the previous learned 12 × 5 coarse operator. Its reproducible training is in `scripts/train_operator.py`.

For a custom single-plane mask, the automatic method assembles fluid-domain pressure impulse responses for up to 128 blocked grid links. A banded Cholesky factorization constructs those fields once per raster. A bounded, process-local one-entry cache reuses them when only medium or operating conditions change. Baseline-only runs defer construction. This general polygon path is a geometry-dependent numerical operator. Larger plane interfaces and full-span extruded custom sections use the iterative solver. For finite-span voxel/STL cases, automatic mode applies a fixed 60 × 60 rectangular reference inverse to the restricted residual. The prolongation tapers to the outlet ghost, then red–black relaxation uses the actual masked 3-D operator. Baseline mode keeps the iterative coarse solve. The fitted multi-geometry table was tested in an isolated build. [Cross-geometry timings, FP64 checks and acoustic limits](benchmarks/volume-pressure.md). The learned square response has only been validated for its calibrated section. The square's RBF model requires its calibrated raster.

Every accepted physical step must satisfy max|div u| × Δt ≤ `max_fractional_volume_imbalance_per_step`. The default is 0.0002 (0.08 s⁻¹ at the default time step). Set this field on the physical case or edit the fractional limit on the main page. Tighter targets use residual projection on the corrected faces and accumulate pressure for the physical output. A target below attainable precision can exhaust the 600-sweep budget. [Tolerance, runtime and independent field checks](benchmarks/projection-tolerance.md). Batching amortizes host/GPU synchronization. Failed speculative batches restore the checkpoint before adaptive replay. A failed numerical batch also restores the last accepted visible slice, physical fields, metrics and step counter. A missed spectral prediction is corrected by the iterative solver, with a bounded fine sweep count. GUI step budgets adapt to the device; diagnostic data is copied back once per accepted batch in the fast path.

## Heat transport and buoyancy

An optional `thermal` object enables constant-property fluid advection, conduction in fluid and solid, and a volumetric solid heat source. An internal face uses the harmonic conductivity under ideal thermal contact. The inlet specifies temperature, the outlet uses zero diffusive flux, and top and bottom walls may be isothermal or insulated. The optional Boussinesq term applies buoyancy to fluid momentum on free MAC faces. Hot solids can have an initial temperature different from the fluid. Results include Kelvin extrema, mixed outlet temperature, boundary heat transport, storage, balance error and solid-to-fluid heat transfer. Without positive outlet flow the reported outlet temperature is an area average.

New browser cases and thermal examples select `thermal.advection_scheme: "muscl_minmod"`. This reconstructs a bounded donor temperature on each interior fluid face and uses the MAC velocity for a conservative flux. The same field is used for both adjacent cells. Pure conduction skips the reconstruction dispatch. Choose `muscl_mc` for monotonized-central slopes with the same multidimensional bound. The 1 cm warm-front test measured a 4.73 cm transition width. Imported cases without the key retain first-order `upwind`. The inlet and outlet keep their original boundary flux rules. [Run the moving inlet front](http://127.0.0.1:8741/?example=warm-front) or compare both orders against a refined 1-D solution with `python3 scripts/check_thermal_front.py` after a release build.

From rest with zero imposed inlet speed and buoyancy disabled, the solver advances the thermal equation with a zero velocity field. Enabling buoyancy or imposing positive inflow activates momentum projection. After a positive inflow has been accepted, stopping the inlet preserves the flow history and continues solving for momentum. The zero-inlet buoyancy case retains the tunnel inlet/outlet and slip outer walls.

Open [stationary conduction](http://127.0.0.1:8741/?example=stationary), [buoyancy-driven flow](http://127.0.0.1:8741/?example=natural) or the [heat generation case](http://127.0.0.1:8741/?example=heated-block). Run the same stationary fixture natively with `cargo run --release -- --case web/samples/stationary-conjugate.json --steps 240 --json`. To regenerate the native/browser/independent checks, run `node scripts/check_dual_runtime.mjs --stationary`, then `--natural` and `--restart`; the CPU reference is `python3 scripts/check_mixed_convection.py --stationary`. [Results and measured costs](benchmarks/stationary-thermal.md).

## Fixed-region phase change

Add `thermal.melting` to a case with an occupied material region. Specify `solidus_k`, `liquidus_k` and positive `latent_heat_j_kg`. In a finite transition interval the liquid fraction increases linearly with temperature; equal endpoints represent an isothermal transition. Initialization on the isothermal melting point selects fully solid material. Subsequent heating and cooling follow enthalpy continuously, including intermediate fractions at that temperature. The reference temperature and initial phase are subtracted in storage for FP32 accuracy. Specific heat, density and conductivity stay constant across the transition. Flow through the encapsulated material and front-induced volume change are outside this model's applicability.

The same-material temperature range, energy budget, volume-mean liquid fraction and latent storage rate are available on native and browser runs. The browser can switch its thermal slice between temperature and local liquid fraction while paused. Spatial averages and watts are independent of the displayed plane. Positive latent storage denotes melting; a negative value denotes release during freezing. For a full volume the JSON also reports latent power in W.

Try the [encapsulated material](http://127.0.0.1:8741/?example=phase-store) or [compare sensible and latent storage](http://127.0.0.1:8741/compare.html?example=phase-store). To run natively, use `cargo run --release -- --case web/samples/phase-store.json --steps 240 --json`. Cross-runtime tests include `--melting`, `--freezing` and `--volume --melting`. [Phase-change validation](benchmarks/encapsulated-storage.md)

## Dilute particle transport

Use the [particle viewer](http://127.0.0.1:8741/particles.html) to release equal-weight spheres into the unsteady velocity field of a recorded run. Use the slider or play button to view sampled trajectories. Import a previous trajectory report to recompute its carrier and seed cloud. A separate cloud file overrides the saved release conditions.

The shared Rust entry point `dispersed_run_json` reuses `ReplayCursor` and `Solver::advance_batch`. Each accepted physical step transports particles on the GPU. Carrier rollback includes their positions, velocities, status and peak relative Reynolds number. Replays preserve recorded operating changes and batch boundaries. The initial frame and final frame are always saved. Intermediate frames use the first accepted batch endpoint at least `sample_interval_steps` after the previous sample.

The cloud specifies SI diameter, density, gravity, positions and initial velocities. Each sample records x/y/z, velocity, status and peak relative Reynolds number by release index. The model uses Stokes drag with submerged weight, sticks at wall contact and wraps in the periodic span. It applies to dilute, isolated small spheres at very low slip Reynolds number. The runtime rejects values above one. Close to that limit the drag approximation itself needs checking. Mass loading, particle collisions, lift, added mass, turbulent dispersion and heat or mass exchange are outside the validated scope.

```sh
cargo run --release -- --particles web/samples/square-particle-run.json web/samples/particle-cloud.json > /tmp/cloud-report.json
node scripts/check_dual_runtime.mjs --particles
node scripts/check_dual_runtime.mjs --volume --particles
node scripts/check_dual_runtime.mjs --particle-speed
python3 scripts/check_particle_timestep.py
```

The sample compares suspended, deposited and escaped counts for a finite set of release points. [Particle validation, timings and time-step sensitivity](benchmarks/dispersed.md)

## Long runs

Completed history chunks are stored in origin-private browser storage (OPFS). If OPFS is unavailable or fills up, export metadata lists the exact retained step ranges and completeness; control changes and batch RLE remain complete. Resetting a case releases its temporary history. Save a run file to keep it between sessions.

## Lift, drag and loading acoustics

The [load spectra](http://127.0.0.1:8741/acoustics.html#loading) use CFD-computed Fx and Fy. Export time histories and Hann PSD to JSON, or time histories to CSV. A plane case gives N/m and a voxel volume gives N. A 3D preview can replay its selected native snapshot via the link beneath the two force traces. Native accepts `--loading RUN.json WINDOW.json` with a one-based `first_step` and a power-of-two `samples`. The finite-body dipole accepts signed `axial_offset_m` and optional `transverse_offset_m`. A stored axial-only window can serve an axial observer. Oblique receivers need both components. See [sampling windows, physical scope and validation](benchmarks/wake-loading-les.md).

The [FLOW-01 microphone comparison](http://127.0.0.1:8741/acoustics.html#microphones) uses simultaneous measurements at 50° and 130° to predict the other eight microphones under a compact, free-field, two-component angular model. The browser computes measured and predicted spectra with the Rust receiver FFT. The absolute CFD loading source has no axial experimental receiver in this array. [Fixture attribution, regeneration and quantitative results](benchmarks/heat-front-microphones.md).

The [receiver page](http://127.0.0.1:8741/acoustics.html) replays one finite 3-D body's integrated drag and lift and estimates the radiated far-field pressure in the x–y plane of an equivalent isolated compact dipole. Specify signed receiver offset from the raster bounding-box centre, sound speed, reference pressure, first source step, FFT length and optional frequency band. The receiver waveform starts at the source time plus the propagation delay. Positive solver drag is the force on the body, so radiation uses its negative. The pressure derivative uses two force samples on either side. The AC SPL is computed from the unweighted, mean-subtracted time record; a band SPL uses a one-sided, mean-removed Hann periodogram integrated over selected bin centres.

```sh
cargo run --release -- --stl web/samples/tapered-block-mm.stl --scale-to-m .001 --case-only | jq '.pressure="learned" | .max_fractional_volume_imbalance_per_step=0.000002' > /tmp/taper-sound-case.json
cargo run --release -- --case /tmp/taper-sound-case.json --steps 770 --json > /tmp/taper-run.json
cargo run --release -- --sound /tmp/taper-run.json examples/axial-observer.json > /tmp/dipole.json
python3 scripts/check_acoustic_spectrum.py /tmp/dipole.json
node scripts/check_dual_runtime.mjs --acoustic
```

The receiver demo defaults to the 3-D direct coarse correction with a fractional limit of 0.000002. The alternate demo preset uses baseline iteration at 0.0002. Imported runs retain their saved controls and tolerances. A fresh acoustic report records the peak divergence, acceptance rate limit and last checked CFD step in `source_projection`. Cached windows retain the original audit, and legacy reports may have no measured audit. [Matched FP64 waveform, phase-sensitive spectrum and timing results](benchmarks/projection-tolerance.md). Recompute a particular load history with `python3 scripts/check_acoustic_spectrum.py /tmp/dipole.json --cpu-load`.

For repeated receiver queries, pass the saved dipole report as the first argument to `--sound` and select a window with its four derivative halo samples inside the saved source range. Browser changes of distance, side or band reuse the cached load window. New time ranges can use the original CFD replay. Source and processing revisions are recorded separately. [Analytical, dual-runtime and time-step checks](benchmarks/axial-loading.md).

## Validation

The [standard accuracy suite](benchmarks/standard-accuracy.md) covers the analytic plane Poiseuille profile, the DFG Re 20 cylinder, three Ahmed wind-tunnel wake planes and the SPHERIC Test 02 dam break. It records the production inputs, reference quantities, measured deviations and reproduction commands.

The [industrial experimental suite](benchmarks/industrial-accuracy.md) records FDA nozzle, ASHRAE duct losses, DrivAer, a printed cold plate and a thermal mixing tee. It includes measured field errors, operating-point mismatches, and rejected configurations.

For an imported volume case, run `node scripts/check_dual_runtime.mjs --volume` and `python3 scripts/check_volume_reference.py /tmp/volumetric-case.json --steps 16 60 96`. These exercise the actual native/browser STL parser, an off-centre layer, recorded control changes and an independent fully 3-D double-precision pressure solve. Use `--refinement 1` in the comparison verifier for an exported voxel mask. Higher-resolution geometry studies require re-rasterizing the original surface. See the [finite-span evidence](benchmarks/finite-span-stl.md).

Run `cargo test --release` for the square field checks, the manufactured boundary operator equations, uniform channel, and fully developed no-slip Poiseuille flow. The latter is also exported to JavaScript as `verify_plane_channel()` and run by the browser benchmark. The independent same-grid reference and refined square rollouts use `python3 scripts/check_refinement.py --refinement 1` (also accepts 2 and 4, NumPy/SciPy; optional `--save-slices DIR`). The refined reference halves dx and dt together.

After building the release CLI and browser bundle, run `node scripts/check_dual_runtime.mjs` with a WebGPU-enabled Chrome installation (set `CHROME_BIN` if needed). The check runs a changed-inlet and changed-method native case through the browser and back to the native CLI. For an exported A/B result, `python3 scripts/verify_comparison.py flow-comparison.json --refinement 2` independently recomputes the comparison using a sparse-direct CPU pressure solve. See [custom case benchmarks and limits](benchmarks/case-workflow.md).

See [measured results](benchmarks/2026-12-02.md) for hardware, timings, scope and coarse-grid errors, and [the roadmap](ROADMAP.md) for future geometry and physics coverage.
