# Thermal front and microphone verification

## Temperature field

The warm-front fixture uses an empty 0.96 m slip channel with 1 cm cells, an initially uniform 300 K fluid, a 320 K inlet and a 60-step ramp to 1 m/s. At step 200 (0.50 s), conductivity divided by volumetric heat capacity is 2.5 × 10⁻⁵ m²/s. The independent 1-D reference solves advection and diffusion with centred spatial differences and Crank–Nicolson on a jointly refined time/space grid. The comparison averages the fine temperatures into each solver cell before interpolating the 10%, 50% and 90% crossings.

| Method | 10–90% width | 50% position | Profile RMSE vs refined |
|---|---:|---:|---:|
| First-order upwind | 14.713 cm | 42.561 cm | 2.077 K |
| MUSCL–Hancock with minmod slopes | 7.211 cm | 42.734 cm | 1.169 K |
| 40× reference on the CFD grid | 1.736 cm | 42.702 cm | |
| 80× reference on the CFD grid | 1.735 cm | 42.711 cm | |

After a release build, use the repository Python environment with NumPy, SciPy and VTK to run `python scripts/check_thermal_front.py --plot /tmp/thermal-front.png`. A native regression also checks monotonicity, overshoot and heat balance. The limiter reduces reconstruction near sharp gradients. Time integration for conduction and boundary fluxes retain their original order.

On an Apple M2 Pro in Chrome WebGPU, median time to construct a solver and advance 200 steps in ten batches of 20 was 50.8 ms for upwind and 55.9 ms for MUSCL. Solve-only medians were 46.4 and 50.6 ms. One pair warmed the pipelines, then seven pairs alternated order. Timing starts after loading the WASM module and case. Rendering and field export are outside the timed interval. The MUSCL scratch buffer uses 16 bytes per thermal cell, 60 KiB for the single-plane case. These timings apply to the warm-front fixture.

## Cylinder microphone measurements

Thomas F. Geyer, Paul Abromeit and Stefan Schoder published calibrated cylinder acoustic pressure measurements in pascals. The fixture uses the first 51,200 synchronous records of `soundpressure_6mm_diameter_M0074.csv` in version 2 of FLOW-01. Ten receivers span 40° to 130° in 10° increments, at 0.61 m from the cylinder. The nominal velocity is 25.8 m/s, cylinder diameter 6 mm and temperature 25.4 °C. The bundled 1 s excerpt is anti-alias filtered, decimated 8:1, and stored as sample-major little-endian float32. Attribution and license apply to this derivative. [Data record](https://zenodo.org/records/19398265) · [Experiment](https://doi.org/10.1051/aacus/2026068) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Rebuild the asset and independently compute full-rate and display-rate spectra with `python scripts/check_flow01_receivers.py --asset web/samples/flow01-6mm-074.f32`. Use `--csv /path/to/soundpressure_6mm_diameter_M0074.csv` for offline regeneration. The script checks a pinned SHA-256 over the original data rows including line endings.

At equal radius the assumed pressure varies as pₓ cos θ + pᵧ sin θ. Each instant's two components are inferred from the 50° and 130° pressure signals. All eight other channels are held out. The physical signals include flow convection, extended sources, tunnel effects and background noise. The model uses a stationary point source with equal travel time to each receiver. It makes no gain, background or delay adjustment to the held-out channels.

The band is fixed at 650–1050 Hz (approximately St 0.15–0.24). Both the Rust browser and SciPy checks use 160 ms periodic Hann windows, 50% overlap, per-window mean removal and 6.25 Hz bin spacing. Summed one-sided PSD times bin width gives mean-square pressure. The waveform metric is the square root of the ratio between the band-integrated PSD of simultaneous prediction error and that of the measured pressure.

| Held-out angle | Measured band level (dB re 20 µPa) | Predicted minus measured (dB) | Band waveform relative error |
|---:|---:|---:|---:|
| 40° | 76.55 | −0.39 | 23.4% |
| 60° | 77.44 | −0.21 | 17.0% |
| 70° | 79.31 | −1.91 | 27.6% |
| 80° | 81.49 | −4.14 | 40.7% |
| 90° | 81.39 | −4.32 | 41.6% |
| 100° | 78.47 | −1.92 | 32.5% |
| 110° | 78.19 | −2.43 | 44.2% |
| 120° | 73.70 | +0.99 | 55.1% |

These numbers use the original rate. Viewer resampling changed measured band levels by at most 0.008 dB. All eight predicted and measured peaks fall on 812.5 Hz. Since the time dependence comes from measured channels, this is a test of angular transfer and post-processing. Absolute CFD noise validation still needs a matched source and receiver. The current CFD replay supplies the axial drag contribution, while this array has no axial microphone.
