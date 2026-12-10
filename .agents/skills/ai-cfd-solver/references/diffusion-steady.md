# Historical experiment · Steady-field diffusion correction

This record describes the standalone steady MAC correction experiment. The shared steady and transient model is specified in the [architecture baseline](architecture.md).

The steady MAC path uses `mac/steady.py`. `Encoder` converts boundary samples, the domain upper corner and five operating conditions into a 6³ × 24 latent state. `Decoder` reads u/U, v/U, w/U and Cp at requested fluid-cell coordinates. The base checkpoint remains frozen.

`mac/diffusion_steady.py` fits a separate low-rank residual between that latent state and the field seen through the frozen decoder. The correction is conditioned on the projected base latent state, geometry readout and low-rank factors, summary statistics of the supplied geometry and boundary samples, the five operating conditions and the domain upper corner. It uses velocity-parameterized diffusion with two signal power levels, 0 and 0.8.

Training solves one decoder-aware latent residual for every training geometry, obtains a low-rank basis from those residuals, pretrains the denoiser and fine-tunes it on decoded field error. The correction is capped relative to the base latent RMS. Each output checkpoint is tied by hash to its frozen base model. Training rejects a validation geometry that belongs to the base model's training groups.

The available accepted steady corpus contains 17 training geometries and two validation geometries, one splitter and one finite block. The declared three test cases do not have their complete target arrays in the corpus, so validation is the available geometry-held-out evidence.

```sh
python scripts/mac/diffusion_steady.py train \
    assets/mac-steady-v1/trained.pt \
    /path/to/mac-feedback \
    /path/to/corrector.pt \
    --device cuda

python scripts/mac/diffusion_steady.py evaluate \
    assets/mac-steady-v1/trained.pt \
    /path/to/mac-feedback \
    /path/to/validation.json \
    /path/to/corrector.pt \
    --device cuda --split validation
```

The evaluation report contains full-field RMSE for every physical channel and case-level timings. Timings begin with a prepared case and include steady encoding, correction when present, full-field decoding and device synchronization. Model loading and storage reads are excluded.

The steady workbench evaluates one equilibrium state per case.

## Fine-tune the velocity initial field for MAC

`scripts/mac/fit_seed.py` fine-tunes the coordinate decoder at the deployed,
diffusion-corrected latent state. It freezes the encoder and diffusion
weights and uses the browser's reference noise. Training reads the original
geometry training split. The full point loss supervises velocity and pressure.
The additional losses match the axial flow through one-to-three-cell gaps in
the periodic span, match cell-center velocity next to solid and no-slip
boundaries, and penalize section flux error and local divergence on the
same face interpolation used to initialize MAC.

```sh
python scripts/mac/fit_seed.py fit BASE.pt CORRECTOR.pt CORRECTOR.json DATA SEED.pt \
    --device cuda --epochs 96 --weights 3 1.5 2 2
python scripts/mac/fit_seed.py export BASE.pt SEED.pt SEED_WEB
```

Use four zero weights for the matched pointwise control. An optional
`--farfield-anchor` penalizes velocity changes beyond 2.5 cells from the
nearest encoded boundary. The restrictions use the supplied geometry and
declared inlet, and the gap and near-wall terms also use the training CFD
labels. The gap rule covers opposed solids in periodic z. Other channel
orientations and non-Cartesian grids require their own geometry rules.

For a matched label-resolution experiment, pass `--paired-labels DIR` and
`--label-resolution coarse|fine`. Each training case in that directory has
a case-named JSON receipt and two four-channel fields restricted to the
original wet-cell order. The receipt records the exact source case hash and
the digest and acceptance result for each field. The other training targets,
query coordinates, and pressure-loss scale stay fixed between the two runs.
Score direct fields before numerical refinement when validating an AI-only
prediction.

Serve the exported seed assets with the original base and correction graphs.
Pass `seedDecoderBase` to `loadPredictor` and call `field(cfg, {correct: true})`.
This option checks both artifact hashes and uses the fixed reference noise.
Compare the shorter MAC runs against the current 64-step path on both
velocity and pressure before changing the live workbench's model or step
budget. Time AI inference plus the MAC solve and synchronized readback on
the same device.

## Browser inference and WebGPU

`scripts/mac/export_steady_diffusion_onnx.py` folds the two denoise levels, the
rank-12 projection, the frozen decoder and the relative-RMS cap into one
`corrector.onnx`. `scripts/mac/browser.mjs` loads the base encoder/decoder and
the optional corrector, and `field(cfg, {correct: true, noise})` returns the
decoded field. The manifest's `initial_noise.reference_values` are the CPU
seed-42 first draw; pass them explicitly for repeatable numbers. The exporter
splits the large `Concat` nodes so Apple WebGPU stays within the 8-storage-
buffer limit and uses 2-D `MatMul` shapes.

`scripts/mac/browser_benchmark.mjs DATA MODEL CORRECTOR --backends wasm,webgpu`
runs the held-out validation cases in hardware Chrome, writes JSON plus raw
`predictions/<backend>/*.f32`, and reports startup, first-call and warm
medians. On the local Apple Metal 3 machine with ORT Web 1.22.0, the encoder
and corrector place every node on the JSEP provider; the decoder keeps 13
integer stencil/shape nodes on CPU. The corrector is numerically equivalent to
PyTorch (max abs error 1.5e-7 on the export check), and WASM versus WebGPU
outputs differ by at most 1.22e-4.

This model is small: WebGPU was 1.3-1.5x slower than WASM for a warm field
(50.4/54.3 ms versus 33.3/33.5 ms on the splitter, 54.8/58.1 ms versus
42.0/42.2 ms on the block). WebGPU session creation was 347.9 ms versus
174.2 ms. Treat the browser path as a portability and numerical check. It does
not demonstrate a WebGPU speedup. The archived CUDA corrected metrics used a
different RNG stream; compare browser values against PyTorch CPU with the
manifest noise.
