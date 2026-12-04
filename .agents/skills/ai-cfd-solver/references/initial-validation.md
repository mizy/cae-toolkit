# Initial numerical checks

2026-12-03. These two independent checkpoints exercise CPU training, five autonomous future steps from one supplied initial field, learned coordinate readouts, and a learned temporal window. Examples use seed 42, rank 4, four heads, two spatial attention blocks, width 24, AdamW at 0.002 and one CPU thread. Future RMSE averages over frames 1 through 5 and the sampled locations for each component. The baseline holds the exact first reference snapshot fixed.

## Transient parallel plates

The analytic benchmark uses flow along x, periodic velocity in x and y, a fixed pressure drop along x and no-slip plates at z=0 and z=H. The dimensionless velocity is 4s(1−s) + a sin(πs) exp(−π²t/(Re H²)), where s=z/H. Pressure uses the same driving gradient as the exact solution. Wall labels use its analytic derivative. The load surface is the lower plate, so its pressure load is signed along the negative lift axis. Direct quadrature of source wall labels reproduces the labelled coefficients.

Training cases (H, a, Re) were (0.8, −0.55, 18), (1, 0.55, 24), (1.2, 0.35, 32), (1, −0.35, 28), and (0.85, 0.7, 20). The held-out case was (0.93, 0.42, 22). Frame times were 0, 0.16, 0.4, 0.72, 1.1, and 1.55. The grid has 4³ latent sites, with 112 query samples per group per training update and 100 epochs. Evaluation uses 288 volume and 72 wall samples per frame.

| Future quantity | Learned RMSE | Initial-frame RMSE |
|---|---:|---:|
| Streamwise velocity / U | 0.08329 | 0.10566 |
| Wall streamwise shear / q | 0.03287 | 0.04589 |
| Direct Cd | 0.02987 | 0.04589 |
| Direct Cl | 0.02622 | 0 |

The reference Cl, Cp and transverse velocity components are constant in time. The network introduces error on them. Comparing the direct load heads to independent integration of the predicted wall field gives RMS discrepancies of 0.01501 Cd and 0.02814 Cl over the five future frames. The learned average for window [1,5] has pooled channel RMSE 0.03957 for the volume, 0.02651 for the wall, and 0.03029 for the two mean coefficients. These averages cover a decaying transient.

## Finite-span voxel obstacle

Reference fields were generated once by the separate Rust/wgpu solver with its tapered-block-mm STL, millimetre-to-metre scale 0.001, full span, uniform inlet, no-slip channel walls and baseline pressure projection. VTI snapshots contain the computed cell velocity, kinematic pressure and solid mask on a 96 × 40 × 8 grid. Sampling used accepted steps 0, 8, 16, 24, 32 and 40, with step size 0.0025 s. The offline importer used L=0.14 m, U=1 m/s, Aref=0.0052 m² and 2,048 fluid centers per snapshot. Voxel labels supervise only the volume readout. The prediction export masks wall and load channels as missing.

Training used speeds 0.8 and 1.2 m/s, 80 epochs, 6³ latent sites and 192 query points per update. Evaluation held out 1.0 m/s on the same obstacle and cell sampling. Each of the five forecast intervals spans eight reference solver steps.

| Future quantity | Learned RMSE | Initial-frame RMSE |
|---|---:|---:|
| Streamwise velocity / U | 0.20774 | 0.45228 |
| Channel-height velocity / U | 0.04044 | 0.03266 |
| Spanwise velocity / U | 0.06625 | 0.01364 |
| Cp | 2.03056 | 7.96319 |

The velocity improvement is direction dependent. The experiment checks short-horizon speed interpolation on one numerical geometry. It leaves unseen vehicle families, wall loads on the obstacle, long-time stability, conservation, and turbulent wake spectra unverified.

## Local artifacts

The repository's ignored output directory `outputs/ai-cfd-solver/` contains `initial/channel.pt`, `numerical/voxel.pt`, both held-out predictions and the complete per-component JSON reports. `verification.json` records checkpoint hashes, supervised channels and load consistency. Code checks cover coordinate query order and batch independence, shared pressure decoding, isolation from future data, fixed load reference versus physical dynamics, missing labels, checkpoint export and mesh preparation. The two training experiments use separate weights.
