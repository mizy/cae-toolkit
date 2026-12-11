# CFD accuracy suite

Open a benchmark from the [case library](http://127.0.0.1:8741/). Cases with multiple references have a reference picker. The workbench opens local reports and exports JSON. The [1D Poiseuille scene](http://127.0.0.1:8741/?case=poiseuille-1d) has steady and startup tabs with the same physical setup. The startup tab samples 41 WebGPU frames between 0 and 10 s. The field and reference are compared vertically at the same height with a fixed color scale throughout playback. The export includes the sampled velocities. Relative error is undefined at zero reference speed.

| Case | Solver used | Reference and acceptance scope |
| --- | --- | --- |
| 1D plane Poiseuille | Production MAC, invariant along the walls | Transient analytical solution averaged over the same grid strips. At 10 s the velocity profile relative L₂ error was 0.00474% on Metal. |
| 1D steady plane Poiseuille | The same pressure-driven case, using the production steady monitor | Three consecutive 1 s windows passed at 42 s. The steady analytical profile relative L₂ error was 0.00561% on Metal. [Steady tab](http://127.0.0.1:8741/?case=poiseuille-1d&mode=steady) |
| 2D DFG 2D-1, Re = 20 | Production MAC with periodic span and a voxel cylinder | FeatFlow high-accuracy CFD and the original Schäfer–Turek numerical ranges. The native result reached its steady stop condition. The four metrics were outside the original ranges. The outlet differs from the benchmark natural outflow. Available references support scalar comparisons. |
| 2D planar duct | Dedicated planar MAC kernel with 160 × 16 cells and 2D boundary conditions | Developed plane-Poiseuille analytical profile and pressure gradient. At 3.6 s the centre-section profile relative L₂ error was 0.314%. The report also shows axial variation. |
| 2D pressure-driven Poiseuille | Dedicated planar MAC on 96 × 40 XY cells with the same pressure drop and initial conditions as 1D | Full-field startup and steady analytical comparison. [2D workbench](http://127.0.0.1:8741/?case=planar-channel) |
| 3D SPHERIC 02 | Production 3D VOF with 96 × 32 × 32 cells and MUSCL–minmod | MARIN experiment on the first second. Compare H2, H4 and P1 on the experimental time support. H2 reached 20 mm about 10.5 ms late. P1 peaked about 21.0 ms late. |

Each case records its numerical checks independently of reference errors. Both 1D cases share the same pressure-driven solver, no-slip plates, spanwise periodic boundary and initial rest condition. Their workbench pages show the setup and initial conditions. [Low-speed vehicle validation](external-accuracy/validation-sequence.md) covers full-volume automotive accuracy.

Run the dedicated XY benchmark with `python3 scripts/external-accuracy/planar_pressure.py NEW_OUTPUT_DIRECTORY --binary target/release/lightweight-cfd`. It saves both native fields and the cell and face comparisons in JSON and Markdown. The XY inlet selects exactly one of `inlet_pressure_pa` and `inlet_speed_m_s`. The steady mode reads the accepted velocity and pressure fields and both port fluxes at the configured stride. It requires three consecutive 1 s windows and checks their combined departures against one tolerance. Both modes retain the per-step projection and transport checks.

The workbench opens with 41 measured startup frames from 0 to 10 s and can play them without starting WebGPU. A new run updates the field every 0.25 s of physical time and can be replayed. The native benchmark records JSONL startup samples with `--sample-stride 100` and stores the accepted velocities and pressures losslessly for playback. The fixed end pressures give a time-independent linear analytical pressure field. The pressure view displays the measured per-frame departure from the initial pressure. The [planar square wake](http://127.0.0.1:8741/?case=planar-square) shows spatial variation along both XY axes.

## XY obstacle comparisons

Open the [35° expansion](http://127.0.0.1:8741/?case=planar-ramp) or [square wake](http://127.0.0.1:8741/?case=planar-square). Each ships with 41 accepted native MAC frames and an independent finite-element reference at the same physical times. Both velocity components and gauge pressure update live during a browser rerun. The plots share a color scale for MAC and FEM. The difference plot has a signed scale, and selecting a cell reports both values.

The reference uses the exact polygonal boundary and P2/P1 Taylor–Hood elements in NGSolve. Inlet history, viscosity, density and stationary wall types follow the JSON case. The FEM outlet uses zero natural traction and the MAC outlet uses fixed gauge pressure with velocity extrapolation. A nine-point quadrature maps the reference into each complete fluid cell. The two methods are compared only on those cells. The FEM sensitivity column changes the mesh and timestep together. It describes numerical sensitivity of the reference. [NGSolve method](https://docu.ngsolve.org/latest/i-tutorials/unit-3.2-navierstokes/navierstokes.html)

| Native case and final startup time | U / V / p normalized RMSE | Backflow area MAC / FEM | Backflow IoU | MAC startup wall time |
| --- | ---: | ---: | ---: | ---: |
| 35° expansion at 0.80 s | 1.98% / 1.01% / 2.13% | 0.00656 / 0.00750 m² | 87.5% | 4.31 s |
| Square wake at 1.20 s, current preset | 2.09% / 1.22% / 4.80% | 0.02750 / 0.02500 m² | 4.43 s |

The velocity RMSEs use the target inlet speed and pressure uses the inlet dynamic pressure. Backflow includes only complete cells downstream of the start of the ramp or of the square whose U is below −2% of the inlet speed. The Metal source fingerprints for the ramp and current square records are `fnv1a64-5ee87cec482a6e26` and `fnv1a64-9c6f38f26141a0eb`, respectively. Both steady attempts exhausted their budgets at 8.0 s and 9.6 s of physical time, respectively. The steady tab shows the final accepted MAC field and the independently computed stationary FEM solution. The error panel and steady accuracy metrics require a settled MAC field. The steady monitor starts after the configured inlet ramp, which uses the normal per-step checks and counts toward the budget.

Historical in-app WebGPU reruns with the original divergence thresholds gave 1.98% / 1.01% / 1.78% normalized U / V / p RMSE for the expansion and 2.09% / 1.22% / 4.75% for the square. The workbench labels Metal archives and WebGPU reruns by source.

### Square-cylinder pressure acceptance

The built-in Re = 100 square case keeps the 60 × 30 grid and tightens its per-step divergence limit from 0.02 to 0.002 s⁻¹. At the existing 0.75 ms step, `max_fractional_volume_imbalance_per_step` is `1.5e-6`. On the same Metal build against the same FEM fields, the pressure RMSE at 0.84 s fell from 40.63% to 3.92% of inlet dynamic pressure and at 1.20 s from 12.13% to 4.80%. The original case exceeded 10% on 8 of the 38 samples from 0.09 to 1.20 s. The tighter case had zero exceedances and its maximum was 6.50%. The archived case keeps its incompressibility, transport and finite-value acceptance checks. An in-app WebGPU rerun also accepted 1,600 steps, with a maximum measured divergence of 0.001997 s⁻¹ and no post-ramp pressure-error exceedances on the same 38 samples. Its largest sampled pressure error was 9.09% at 1.20 s.

This pressure acceptance covers the sampled startup after the inlet ramp. The FEM inlet boundary updates in discrete increments and its fine timestep samples pressure on the jump at 0.03 and 0.06 s. These two frames are excluded from the post-ramp acceptance. The default and tighter runs used the same grid and momentum scheme. With the tighter limit, local refinement further lowered the 1.20 s pressure RMSE after removal of each error field's mean, from 4.70% to 1.46% of inlet dynamic pressure. The outlet formulations still differ. The packaged default and historical settings are distinguished by the workbench case revision.

### Square-cylinder steady diagnostic

The square case has Re = 100 and 26.7% blockage, with eight cells across the body and 4.25 body lengths from its rear face to the outlet. The archived MAC field at 9.60 s is an instantaneous snapshot from a run that exhausted its steady budget. In the last monitor window, the largest velocity change was 1.7456 m/s against a 0.000197 m/s limit. The FEM field is the solution of the time-independent equations from a Newton iteration. The workbench identifies these results above the plots and links to the last available same-time transient comparison.

A fixed-step native MAC diagnostic (`fnv1a64-9c6f38f26141a0eb`, Metal) reproduced sustained lateral oscillation on the same case and grid. It accepted 12,800 steps in 16.87 s wall time. From 4.80 to 9.60 s, the centerline velocity V two body lengths behind the rear face ranged from −0.860 to +0.860 m/s. The nine periods estimated from rising zero crossings had a median of 0.466 s. The two adjacent 2.40 s windows gave time-mean backflow areas of 0.00906 and 0.00594 m². This is a diagnostic of the MAC wake. A quantitative comparison of the developed wake requires same-phase fields or matched averages over multiple shedding cycles in both solvers. The stored FEM transient support ends at 1.20 s. The stationary FEM backflow extends to the last cell column, so the domain length and differing outlet conditions also deserve a controlled comparison before attribution.

Generate a fresh archive and JSON report from this skill directory with NumPy and NGSolve. Choose `ramp` or `square` and a new output directory.

```sh
case_name=ramp
out=/tmp/xy-obstacle-ramp
python3 scripts/external-accuracy/planar_obstacles.py "$case_name" "$out" --binary target/release/lightweight-cfd
python3 scripts/external-accuracy/planar_fem.py "$case_name" "$out/startup.jsonl" "$out/fem-coarse.npz" --coarse
python3 scripts/external-accuracy/planar_fem.py "$case_name" "$out/startup.jsonl" "$out/fem-fine.npz"
python3 scripts/external-accuracy/planar_obstacles.py "$case_name" "$out" --archive "$out/workbench.json"
```

## Public experiments in the XY workbench

| Case | Measurement | Current workbench comparison |
| --- | --- | --- |
| [Armaly laminar backstep](http://127.0.0.1:8741/?case=armaly-step) | Re = 389 on upstream hydraulic diameter, LDV streamwise profiles at x/S = 0, 5.41 and 11.84 | Accepted MAC startup playback and live WebGPU rerun. The steady monitor shows the last accepted field at budget exhaustion. |
| [Driver–Seegmiller turbulent backstep](http://127.0.0.1:8741/?case=driver-seegmiller) | Re_H ≈ 36,000, bottom-wall pressure and friction, U and V profiles at x/H = −4, 1, 4, 6, 10 | Experiment with the published NASA CFL3D SSTm curves wherever matched. The shifted pressure reference from TMR is applied to both Cp series. |
| [MIT square-cylinder wake](http://127.0.0.1:8741/?case=mit-square-piv) | Face-on square, Re = 10,000, published mean velocity and 24 phase-averaged PIV fields | Time-mean PIV and nekRS DNS on registered points, with differences plotted on their common support. Pressure comes from DNS. Play the 24 PIV phase bins to view coherent wake motion. |

Armaly opens with three aligned maps of the last accepted steady attempt. The MAC field is shown alongside the experimental measurement positions and the calculated-minus-measured differences at 55 shared positions. The three profile plots are immediately below. The diagnostic velocity RMSEs at x/S = 0, 5.41 and 11.84 are 7.98%, 7.87% and 3.01% of the mean inlet velocity over 14, 20 and 21 matched points. The MAC reading at the strongest measured reverse-flow point, x/S = 5.41 and y = 0.64 mm, is −0.0687 m/s against the measured −0.1055 m/s. Points outside the supported cell-center range are excluded from the differences. The comparison uses the original saved fields.

The Armaly profiles are decimal measurements digitized in Feel++ from Figure 16, converted from cm/s to m/s and plotted at the reported heights in mm. The experimental reattachment near 7.94 S is a reported figure reading. The MAC representation uses the measured 4.9 mm step and 5.2 mm entrance height with the standard parabolic inlet approximation. Its domain extends 10 S upstream and 20 S downstream, compared with the 200 mm laboratory inlet section. The opt-in `boundary_conditions.inlet_profile: "parabolic"` enforces the exact strip-average profile on the contiguous inlet opening aligned to XY cells. Native revision `fnv1a64-9c6f38f26141a0eb` on Metal accepted 3,200 startup steps to 1.60 s in 5.34 s of wall time. At the steady budget of 9,600 steps (4.80 s physical, 13.84 s wall), the last accepted field gives 7.80 S by extrapolating the zero-U locations in the three lowest fluid rows to the wall. The pressure changed 0.00152 Pa against a 0.0000230 Pa tolerance in the final window. This run retains its failed steady assessment. The compact domain and one grid make the reattachment value diagnostic. [Armaly paper](https://doi.org/10.1017/S0022112083002839) · [Digitized profiles](https://docs.feelpp.org/cases/0.109/cfd/laminar_isothermal_backward_facing_step/README.html#_velocity_profiles_at_re389) · [Reference figure reading](https://dimensionlab.org/validation/ryuchi/armaly-bfs-re389)

An inlet-length diagnostic extended the Armaly inlet from 49 to 200 mm with 24 graded cells and the same parabolic profile at the relocated inlet. All grid edges and fluid fractions from the original inlet onward were checked cell by cell. The runs used the same native Metal build, timestep, physical settings and acceptance checks, and completed 9,600 steps. At the strongest measured reverse-flow point, MAC changed from −0.06869 to −0.06862 m/s against −0.10550 m/s, with the same result at 3.20, 4.00 and 4.80 s to within 0.0001 m/s. At 4.80 s, the extension gave profile errors of 7.99%, 7.89% and 3.01% of inlet mean speed and estimated reattachment at 7.80 S. The uniform extension trial stopped at step 2 on the existing divergence check. The completed graded extension took 29.62 s and does not account for the roughly 35% local reverse-flow amplitude difference.

Driver–Seegmiller has a measured reattachment position of 6.26 ± 0.10 H. The selected NASA CFD curve reattaches at about 6.50 H. The workbench plots the five available CFD and experimental streamwise velocity sections in physical order, with 129 paired differences, and leaves the space between sections blank. Transverse velocity shows the experiment positions. Wall coefficients retain the wall plots. The original files include uncertainties for Cf. The workbench computes RMSE by interpolating CFD only to measured coordinates within its support. The MAC comparison awaits matched turbulent inflow and wall treatment. [TMR experiment files](https://tmbwg.github.io/turbmodels/backstep_val.html) · [TMR CFL3D curves](https://tmbwg.github.io/turbmodels/backstep_val_sst.html)

MIT metrics use all 31,266 common finite measurement points with 0 ≤ x/D ≤ 5 and |y/D| ≤ 2, without extrapolation across masked samples. U and V RMS differences are 3.30% and 2.88% of U∞. At a threshold of U/U∞ < −0.02, PIV and DNS identify 137 and 675 reverse-flow sites, and intersect on 20.3% of their union. Every third sample is displayed in each direction for browser interaction. The published mean is symmetrized. Phase playback uses PIV bins, and its published phase is registered to DNS. Matched three-dimensional MAC turbulence calculations for this experiment are pending. [Dataset and CC BY 4.0 attribution](https://doi.org/10.7910/DVN/4POHU5) · [Measurement processing](https://arxiv.org/html/2611.09632v1)

The pages' **下载对照数据** action saves the packaged JSON, including provenance checksums. To regenerate the archives with NumPy, SciPy and h5py, give `scripts/external-accuracy/planar_experiments.py INPUT_DIRECTORY --output NEW_DIRECTORY` the original source files. Driver uses the three TMR measurement files plus the SSTm Cp, Cf and velocity downloads as `cfl3d-cp.dat`, `cfl3d-cf.dat` and `cfl3d-vel.dat`. MIT uses `piv/square/piv_mean.h5`, `piv/square/piv_phase.h5` and `dns/square/dns_mean.h5`. Armaly uses the Feel++ HTML as `armaly-feelpp.html` plus these native captures with the packaged case and policy:

```sh
target/release/lightweight-cfd --case web/samples/planar-armaly.json \
  --steps 3200 --sample-stride 80 > "$input/armaly-compact.jsonl"
target/release/lightweight-cfd --case web/samples/planar-armaly.json \
  --steady web/samples/planar-armaly-steady.json > "$input/armaly-steady.jsonl"
```

Each native capture has its own timing JSON, `armaly-compact-timing.json` or `armaly-steady-timing.json`, with the process exit code as `exit_code` and elapsed seconds as `wall_s`.

## Run and report

From `.agents/skills/lightweight-cfd`, build the native binary and supply the original XLS workbook from the [SPHERIC Test 02 data page](https://www.spheric-sph.org/tests/test-02). The script verifies its SHA-256. Python needs NumPy ≥ 2, Matplotlib and xlrd.

```sh
cargo build --locked --release --bin lightweight-cfd
python3 scripts/dimensional_benchmarks.py NEW_OUTPUT_DIRECTORY \
  --binary target/release/lightweight-cfd \
  --marin-data /path/to/test_case_2_exp_data.xls
```

The output contains `report.md`, `report.json`, case inputs, accepted VTI/VTR exports or probe histories, and `marin/marin-probes.png`. The JSON records revision, device, completed time and steps, run state and process wall time. The 3D chart is downsampled for viewing, with extrema retained. The statistics use all paired experimental times. Cases run sequentially with a 240 s hard process budget per case. Failure records a log path and returns a nonzero exit code.

To recompute comparisons from saved outputs, give the existing output directory and replace `--binary target/release/lightweight-cfd` with `--from-artifacts`. Open the generated `report.json` in the workbench. The workbench ships with a measured [sample report](../web/samples/cfd-benchmarks/report.json).
