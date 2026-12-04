# Two-frame diffusion correction

The base checkpoint predicts two latent states using its existing time stepper. The correction module uses those states, the two most recent states, geometry, case conditions and the two upcoming control intervals. A shared two-level denoiser predicts a pair of latent residuals. The existing coordinate decoder reads velocity and Cp from each corrected state. Feed the second corrected state into the next forecast block.

For training, fit residual latents using the frozen decoder and the measured velocity and Cp of each training frame. Use a truncated singular value decomposition to obtain six correction directions from those residuals. The model applies a two-level velocity-parameterized diffusion schedule to the coefficients, with Gaussian noise at power 0 followed by a refinement at signal power 0.85. The denoising design draws on [PDE-Refiner](https://papers.neurips.cc/paper_files/paper/2023/hash/d529b943af3dba734f8a7d49efcb6d09-Abstract-Conference.html). The use of a coordinate decoder and latent diffusion draws on [CoNFiLD](https://www.nature.com/articles/s41467-024-54712-1).

Use the two local finite-span obstacle training trajectories with nominal inlet 0.8 and 1.2 m/s. The run commands use each snapshot interval's mean inlet amplitude because the source solver ramps the inlet over 60 numerical substeps. All cases use the original 1 m/s normalization, including the 1.0 m/s held-out reference. The two six-frame training trajectories provide eight overlapping two-frame windows. The 21-frame reference includes its start and 20 predictions. The first six reference frames also form the short held-out case.

```sh
python scripts/diffusion_refiner.py train train08.npz train12.npz \
    --controls controls08.json controls12.json --base base.pt --output refiner.pt
python scripts/diffusion_refiner.py evaluate test10-long.npz \
    --controls controls10-long.json --base base.pt --refiner refiner.pt --output result.json
```

The optional controls files are JSON arrays with one row of five values per forecast interval in the case's existing normalization. When present, the report also scores the historical nominal control baseline. Both closed-loop and readout-only runs use the same diffusion seed and initial observations. The timing covers the forecast steps and volume queries after the case and initial state have been prepared. It uses one CPU compute thread.

For programmatic inference, `initial_frame(model, case)` reuses the standard trajectory checkpoint interface. Call `rollout_frames(frame, times.diff(), controls, conditions, refiner)` and query the yielded frames with their existing coordinate API.
