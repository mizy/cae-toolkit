# AI CFD training stages

The steady, transient and multiphase targets use separate acceptance gates. A
later stage starts only after the preceding stage has a stable baseline.

## Stage 1: steady field

Scope:

- Public OpenFOAM, AhmedML, WindsorML, Flow360 and established CFD benchmarks.
- Velocity and pressure fields on geometry-held-out cases.
- Surface pressure, slices and sparse volume queries share one coordinate
  readout.

Diagnostic sequence:

1. Run the reduced S profile on the steady-only corpus.
2. Require finite gradients, decreasing training and validation losses, and no
   state-limit saturation on steady queries.
3. Run the same data and training recipe with the production C profile on lan36.
4. Keep model architecture changes out of this stage unless a documented error
   remains after both S and C runs.

Acceptance:

- Training and validation field losses decrease together.
- Geometry-held-out velocity and Cp errors improve over the mean-field and
  zero-pressure baselines.
- Near-wall, narrow-gap, wake and surface-pressure metrics are reported
  separately.
- Geometry-held-out velocity direction passes these gates:
  - mean vector cosine ≥ 0.95;
  - streamwise component sign agreement ≥ 0.98;
  - transverse component sign agreement ≥ 0.85 where |truth| exceeds 1% of
    reference speed;
  - vectors within 45° ≥ 90%;
  - reversed vectors < 2%.
- The same direction gates are evaluated separately in near-wall and wake
  regions.
- Residual-gate diagnostics show nonzero gradients, a spatial confidence range
  wider than 0.05 after warm-up, and no solid-cell correction.
- On every paired gate run, the gated field does not exceed the candidate-field
  velocity RMSE. The aggregate gate score must improve by at least 10% before
  the gate is promoted into the shared release.
- The best checkpoint beats the previous steady baseline on the same held-out
  geometries and point budget.

Current status on 2026-12-09:

- Steady-only data generation, S-profile training and lan36 training are
  complete.
- The S diagnostic gates for feedback, gradients and isolated readout pass.
- The held-out MS-COFD errors decrease across local, first lan36 and continued
  lan36 checkpoints.
- The production steady accuracy gate remains open because AeroZoo and Flow360
  pressure prediction is materially worse than the teacher/readout codec.
- Complete training and held-out direction audits show reliable streamwise
  direction and weaker transverse/near-wall direction. WindsorML wake and
  Flow360 near-wall regions still contain substantial reversed-vector and
  cross-stream sign errors.
- [S steady-field evidence](../../../../outputs/ai-cfd-solver/latent-s-steady-20261209/README.md)

Direction-aware S result on 2026-12-10:

- The fixed 6,000-step run raises `v/w` channel weights to `2.5/1.5` and adds
  cosine/angle losses with near-wall and wake emphasis.
- All 3,855 training fields show improved direction on AhmedML, WindsorML,
  Flow360 and the MS-COFD near-wall/wake regions. Held-out MS-COFD, AeroZoo and
  Flow360 mean cosine also improves.
- The same run worsens held-out vector magnitude. MS-COFD velocity RMSE rises
  `14.2%`, AeroZoo Cp RMSE rises `43.6%`, and Flow360 near-wall opposite-vector
  fraction rises from `12.0%` to `33.3%`.
- The steady gate remains open. Do not promote direction loss to the C profile
  until magnitude regression and Flow360 near-wall direction are fixed.
- [Direction-aware S evidence](../../../../outputs/ai-cfd-solver/latent-s-steady-direction-balanced-20261209/README.md)

## Stage 2: unsteady field

Scope:

- Time-ordered public trajectories with known time steps.
- Candidate-state feedback for the next physical frame.
- Vortex amplitude, phase, frequency and 20/100-step error.

Entry condition:

- Stage 1 passes its geometry-held-out gate.

Acceptance:

- No long-run non-finite state.
- State RMS remains inside the training manifold.
- Gate confidence remains finite and does not collapse to one global value.
- Candidate and gated rollouts use identical initial states, controls and
  noise. Gated velocity RMSE is compared separately at frames 1, 2, 20 and 100.
- Wake probes retain amplitude, phase and shedding frequency.
- Multi-step error improves over persistence and the previous rolling baseline.

## Stage 3: multiphase field

Scope:

- OpenFOAM VOF trajectories with geometry, boundary and operating-condition
  labels.
- Water volume fraction, interface geometry, velocity and pressure.

Entry condition:

- Stage 2 passes its long-rollout gate.

Acceptance:

- Phase volume is conserved within the declared tolerance.
- Interface position and topology are evaluated in addition to bulk velocity and
  pressure.
- Single-phase regression scenes remain within their previous error bounds.
