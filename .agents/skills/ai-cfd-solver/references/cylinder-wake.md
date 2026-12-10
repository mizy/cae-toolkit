# Archived cylinder-wake checkpoint recipe

This note records the earlier finite-span cylinder specialist. It is not an alternate live workbench backend. The active workbench uses the shared density-warped candidate field, conditional diffusion refinement and coordinate query described in [architecture.md](architecture.md).

The archived model used a 48 × 20 × 8 query grid, an initial field at rest, a 0.02 s frame interval, a 0.15 s inlet ramp and 0.8–1.2 m/s training cases. Its modal fit used weighted proper orthogonal decomposition of three velocity components and Cp. Inference consumed the preceding modal state and inlet controls, then applied the old physical-field diffusion decoder to the resulting frame.

## Reproduce the archived checkpoint

Run these commands only when auditing the historical cylinders. Pass the 0.8 m/s case first and the 1.2 m/s case second.

```sh
scripts=.agents/skills/ai-cfd-solver/scripts/cylinder_wake
cases=outputs/ai-cfd-solver/cylinder-speeds/data
run=outputs/ai-cfd-solver/cylinder-wake-repair/final
python "$scripts/fit_modes.py" "$cases/cylinder-0.8.npz" "$cases/cylinder-1.2.npz" --output "$run"
python "$scripts/fit_diffusion.py" "$run/modal-pressure.pt" "$cases/cylinder-0.8.npz" "$cases/cylinder-1.2.npz" --output "$run"
```

The archived validation covered the 0.8 and 1.2 m/s training speeds and a 1.0 m/s held-out speed over 120 autonomous steps on 7,548 wet cells. The former dedicated server flags and browser decoder are no longer loaded by the production workbench. Published cylinder fields belong in the result library as immutable archives.

## Native 5 mm field

The archived refined-volume experiment rasterized the same STL at 192 × 80 × 16 and exported every 16 solver steps for a 0.02 s physical frame interval. Its checkpoint and native readout remain useful as measurement provenance for the fine-grid study.

The live comparison now opens through the shared model at:

- [COMSOL 001](http://127.0.0.1:50620/?mode=transient&case=comsol-001)
- [COMSOL 003](http://127.0.0.1:50620/?mode=transient&case=comsol-003)

Use **涡量** and the XY plane to inspect the wake, then compare the same slice and time with the published CFD reference. Use **回放历史** for previously decoded frames and **继续推进** to resume from the newest candidate state.
