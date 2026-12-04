# Native coefficient training on Metal or CUDA

The C++ entry point trains an adaptive Cd/Cl model on Metal or CUDA. It reads a converted dataset and a differentiable LibTorch graph, follows the row and surface draw schedules, and selects a checkpoint using validation Cd/Cl error. Training, per-epoch validation and final coefficient predictions execute inside the C++ process.

## Build and convert

Build with Clang and Metal-enabled LibTorch on Apple Silicon, or GCC and CUDA-enabled LibTorch on Linux. A local PyTorch distribution also provides the C++ headers and libraries. This build uses C++20. On Linux, supply a CUDA release that supports the GPU's compute capability. If the distribution omits indirect CUDA runtime libraries, include the matching NVIDIA libraries through `LD_LIBRARY_PATH`.

```sh
native=.agents/skills/ai-cfd-solver/scripts/native_coefficients
"$native/build.sh" "$LIBTORCH_ROOT" "$run/bin/native-coeff"
```

For a fresh experiment, prepare a seeded initial model and record order once. This step performs zero optimizer updates. Choose an epoch count within the prepared training draw bank and a microbatch that divides the optimizer batch.

```sh
python "$native/../coefficient_pretrain.py" initialize-native "$manifest" \
    --meshes "$meshes" --output "$run/start" --epochs 80 --batch 32 --seed 42 --threads 1
resume="$run/start/resume.pt"
order_state="$run/start/order-state.pt"
```

For migration, use the existing restart checkpoint and its original order state as `resume` and `order_state`. The converter preserves its trained weights and AdamW moments. Convert the files once for either starting point.

```sh
python "$native/export.py" "$manifest" "$meshes" "$resume" "$order_state" "$run/native-input"
```

The one-time converter reads the existing checkpoint and original inputs. Supply the adaptive mesh and draw cache used by the source job and its original CPU row-order generator state. The current export accepts a shared refinement ratio of 2 or 4, a single standard AdamW group and an optimizer batch divisible by the chosen microbatch (default 4). It supplies the original load draws by relative symbolic links. Keep those files with the exported data. Multiple training runs can read the same bundle.

## Verify and train

```sh
"$run/bin/native-coeff" verify "$run/native-input" "$run/parity" --cpu-percent 30
"$run/bin/native-coeff" train "$run/native-input" "$run/native-fit" --cpu-percent 30
"$run/bin/native-coeff" predict "$run/native-input" "$run/native-fit" --cpu-percent 30
```

Use `--device cuda` on a Linux worker and `--device mps` on Apple Silicon. The CPU percentage is an average target relative to one core. The trainer measures process CPU time across host threads and yields between microbatches and optimizer updates. Individual operations and startup can exceed the target briefly. GPU work continues independently while queued. The executable sets low scheduling priority and uses one LibTorch intra-op and inter-op thread.

Each completed epoch is an atomic directory containing model weights, optimizer state, validation metrics and the joint validation score. Repeating the training command resumes the latest complete epoch. The selection includes the checkpoint already selected by the original run. Use `--until EPOCH` for a bounded continuation. Use a separate output directory for `benchmark --batches N` to time complete updates on the next epoch's real training draws.

To move an unfinished fit, copy the immutable input bundle, including the data behind its draw-bank symlinks, and the complete output checkpoint directory. Run `verify` against the copied output directory before continuing and compare the validation metrics to the last completed epoch. Only one worker should advance the run after the handoff.

## Read the results

The standalone prediction command writes train and validation nominal predictions, one file per validation draw and the selected module path. The numeric row key indexes the case IDs in `native-input/rows.json`. To produce the usual PyTorch solver checkpoint and report for existing callers, run the optional file conversion after native prediction.

```sh
python "$native/import_result.py" "$manifest" "$resume" "$run/native-input" "$run/native-fit" "$run/compatible-result"
```
