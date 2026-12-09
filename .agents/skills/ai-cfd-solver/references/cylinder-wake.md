# Cylinder wake training and WebGPU export

The specialist covers the archived finite-span circular cylinder on a 48 × 20 × 8 query grid. The initial field is at rest. The model advances every 0.02 s with the specified 0.15 s linear inlet ramp and the trained 0.8–1.2 m/s operating range. The export requires the training geometry, fluid grid and reference values.

The mode fit uses weighted proper orthogonal decomposition of three velocity components and Cp. It extracts the inlet-acceleration pressure pattern from the two training runs and evolves the remaining flow in normalized modes. Fit candidates use perturbed inputs and one-step labels. Selection scores full free rollouts against the two training trajectories, including signed wake correlation and amplitude. Inference supplies only the preceding modal state and the inlet controls. The four denoising levels of the existing physical-field decoder refine each resulting frame. The same seeded noise draw and its negation apply at each frame. The visualized field does not feed into the next step.

## Train on CUDA

Run these commands from the project root. Pass the 0.8 m/s case first and the 1.2 m/s case second.

```sh
scripts=.agents/skills/ai-cfd-solver/scripts/cylinder_wake
cases=outputs/ai-cfd-solver/cylinder-speeds/data
run=outputs/ai-cfd-solver/cylinder-wake-repair/final
python "$scripts/fit_modes.py" "$cases/cylinder-0.8.npz" "$cases/cylinder-1.2.npz" --output "$run"
python "$scripts/fit_diffusion.py" "$run/modal-pressure.pt" "$cases/cylinder-0.8.npz" "$cases/cylinder-1.2.npz" --output "$run"
```

## Export and run on the local browser

Supply a directory with the inference case `field-case.npz`, its `view.json` and the unsigned 32-bit wet-cell indices. Copy the two matched weights from the training machine.

```sh
solver=.agents/skills/ai-cfd-solver/scripts
run=outputs/ai-cfd-solver/cylinder-wake-repair/final
inputs=outputs/ai-cfd-solver/cylinder-speeds/webgpu/input
for speed in 0.8 1.2 1.0; do
  name="cylinder-$speed"
  python "$solver/cylinder_wake/export.py" "$run/modal-pressure.pt" "$run/modal-diffusion.pt" \
    "$inputs/$name" "$run/bundles/$name" "$run/readouts" || exit
done
node "$solver/trajectory_webgpu/serve_workbench.mjs" --port 50622 \
  --physical-decoder "$run/readouts" \
  --transient "$run/bundles/cylinder-0.8" --transient "$run/bundles/cylinder-1.2" \
  --transient "$run/bundles/cylinder-1.0"
```

The [cylinder validation](../../../../outputs/ai-cfd-solver/cylinder-wake-repair/final/README.md) covers two seen speeds and one held-out speed on the same cylinder. The field error is measured through 120 autonomous steps on the 7,548 wet cells.

## Native 5 mm field

Use the `refined-volume` lightweight CFD build to rasterize the same STL and generate 192 × 80 × 16 snapshots. Keep the physical frame interval at 0.02 s by exporting every 16 solver steps. Fit the modal checkpoint with the two new 0.8 and 1.2 m/s archives. Encode the 0.8, 0.9, 1.1 and 1.2 m/s fields with the frozen modal basis and fit their autonomous update with `cylinder_wake.fit_operator`. The denser field uses a WebGPU compute kernel to read the same global state at all 242,508 trained wet sites. To export this readout, omit the diffusion weights argument. [5 mm results](../../../../outputs/ai-cfd-solver/cylinder-fine/README.md)

```sh
run=outputs/ai-cfd-solver/cylinder-fine
name=cylinder-1.0
python "$solver/cylinder_wake/export.py" "$run/model/modal-5mm.pt" \
  "$run/inference/$name" "$run/final/bundles/$name" "$run/final/readouts"
node "$solver/trajectory_webgpu/serve_workbench.mjs" --port 50622 \
  --physical-decoder "$run/final/readouts" --transient "$run/final/bundles/$name"
```

Select **涡量 ωz** and **正视切面** for the XY wake. The postprocessing panel lets you select XY, XZ or YZ and set the location in millimetres. Use **单步** to advance one prediction from the latest state. Use the timeline to inspect a retained frame and **回到最新** to display the latest prediction. The slice renderer interpolates color between neighboring wet-cell centers. Coordinate probes and flow postprocessing read the decoded grid values. [Eight-second rollout and one-step comparison](../../../../outputs/ai-cfd-solver/cylinder-fine/long-rollout/README.md)
