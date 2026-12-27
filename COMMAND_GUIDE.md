# Command guide

Commands assume the repository root and Python 3.11. The CPU locks cover Linux/Python 3.11 and 3.12; GPU and MLflow dependencies are separate and unverified by those locks. Python 3.10 is unsupported because its compatible filelock versions have known advisories.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements/cpu-py311.lock
python -m pip install --no-deps --no-build-isolation .
OMP_NUM_THREADS=1 python -m pytest -q
```

The repository does not download nuPlan. To use real data, first obtain it
under its terms and generate upstream NPZ files. The JSON manifest must be a
nonempty ordered list of relative NPZ paths below `--data-dir`. Train and
validation manifests should identify disjoint scenarios. The runner rejects identical
file contents across splits; different files representing the same scenario still
require dataset-level split checks. The loader expects
upstream observation keys and raw `(x, y, yaw)` future labels. Map positions
and trajectories use ego-frame meters, yaw is radians, and samples are at 10 Hz.
Padding is all zero. Full upstream extraction and simulator integration are not
implemented here.

For the existing shared compact nuPlan archive, see the experimental [preparation and readiness guide](docs/shared-data-readiness.md). It documents the external upstream feature-extraction dependency, bounded pilot results, and remaining full-training gates.

## Recipes

- **Paper-model:** `configs/paper-model.json` contains the released model
  dimensions. Paper Appendix C reports a global batch of 2048, 500 epochs,
  five warmup epochs, and eight A100 GPUs. This repository's single-process
  runner does not implement that distributed recipe or prove its results.
- **Practical:** choose `configs/paper-model.json` and an authorized local
  dataset, batch size, epoch count and device. `--augment` enables the
  source-informed 10 Hz perturbation/interpolation path. Start with small,
  explicitly authorized experiments; batch size is not automatically tuned.
- **Smoke:** `configs/smoke-model.json` is reduced and not a paper result.
  The tests generate temporary synthetic NPZs and run the full training,
  resume, evaluation and tuning interfaces without external data.

To generate an offline smoke fixture without downloading nuPlan:

```bash
python scripts/create_synthetic_fixture.py --output /tmp/diffusion-smoke
python -m diffusion_planner.train --data-dir /tmp/diffusion-smoke \
  --manifest /tmp/diffusion-smoke/train.json --val-manifest /tmp/diffusion-smoke/validation.json \
  --config configs/smoke-model.json --output /tmp/diffusion-smoke-run --epochs 1 --augment
```

These randomly generated inputs are for testing only and are not evidence of driving performance.

```bash
python -m diffusion_planner.train --data-dir /path/to/npz \
  --manifest /path/to/train.json --val-manifest /path/to/validation.json \
  --config configs/paper-model.json --output checkpoints/example --epochs 1 --batch-size 1 --augment
# Resume from the last completed epoch using the same recipe and data.
python -m diffusion_planner.train --data-dir /path/to/npz \
  --manifest /path/to/train.json --val-manifest /path/to/validation.json \
  --config configs/paper-model.json --output checkpoints/example --epochs 2 --batch-size 1 --augment --resume
```

For an additional fixed open-loop development monitor, pass a separate
source-disjoint manifest. The trainer reports per-seed overall, city, source and
near-start ADE/FDE at each epoch. These are prepared-data diagnostics, not
nuPlan closed-loop scores. The monitor manifest, sampling seeds and settings are
part of the recipe identity, so resume requires the same monitor.

```bash
python -m diffusion_planner.train --data-dir data \
  --manifest data/practical-split-v3/train.json \
  --val-manifest data/practical-split-v3/validation.json \
  --open-loop-manifest data/fresh-dev-20261222/development.json \
  --open-loop-seeds 17 42 123 --open-loop-steps 10 \
  --config configs/paper-model.json --output checkpoints/example \
  --epochs 20 --batch-size 16 --workers 1 --pin-memory --augment --device cuda
```

Open-loop monitoring is opt-in. The trainer rejects exact sample overlap and
recognized prepared-source overlap with the training split. Use a development
manifest that is not part of the sealed final assessment reserve.

For a cosine schedule whose floor should occur at a chosen epoch, use
`--cosine-end-epoch N` with `--warmup-steps`. The trainer derives the required
optimizer updates from the current training manifest, batch size and gradient
accumulation, then records the resulting update count in the recipe identity.
This avoids copying a decay length from a smaller pilot or a different split.
It cannot establish that the selected duration will converge; compare bounded
held-out pilots before the final run.

```bash
python -m diffusion_planner.train --data-dir data \
  --manifest data/practical-split-v3/train.json \
  --val-manifest data/practical-split-v3/validation.json \
  --config configs/paper-model.json --output checkpoints/six-epoch-pilot \
  --epochs 6 --batch-size 16 --workers 1 --pin-memory --augment --device cuda \
  --warmup-steps 2500 --cosine-end-epoch 6
```

The trainer's `--batch-size` is its microbatch size. `--accumulation-steps N`
performs one optimizer and EMA update for up to N microbatches, giving an
effective batch of batch size × N for this single-process trainer. A final
partial group uses its actual number of samples and valid neighbor points.
With accumulation enabled, augmentation and normalization run on CPU and
microbatches move to the device individually. Changing the partition can change
random augmentation and dropout draws. `--fused-adamw` selects the fused
optimizer on supported devices. `--precision bf16` enables bfloat16 autocast
for training, while validation remains FP32. `--compile-model` opts into
PyTorch compilation. CUDA BF16 and the production compilation backend need
verification on the target hardware.

The runner checks a SHA-256 identity over ordered split files and recipe before
resuming, writes per-session configuration records and saves an atomic
checkpoint at each epoch boundary. Exact continuation has been tested with
synthetic CPU fixtures with zero workers, one nonpersistent worker, or one
persistent worker. Set `--workers 1 --persistent-workers` to use persistent
loading. Exactness covers deterministic NPZ reads and augmentation in the main
process. Worker-side stochastic transforms need their own recovery protocol. Checkpoints use pickle: load only trusted files. The `--epochs` value is the desired total, not extra epochs.

To retain earlier full recovery states, add `--retain-first-epochs 3` and
`--retain-every-epochs 5` to the single-process training command. This keeps
epochs 1, 2, 3, 5, 10, and so on as `output/epochs/epoch-000001.pt`, etc.;
either option can be used alone. Each file contains the optimizer, EMA,
scheduler and random states and is byte-identical to that epoch's `latest.pt`.
Retention is disabled by default, does not change the training recipe identity,
and can be enabled on a compatible resume. On resume from a completed epoch,
a missing copy of that latest epoch is recovered before training continues if it
is due under the current retention settings; an existing copy with different
bytes is rejected. If the latest checkpoint already completed the requested
total, use the same `--epochs` and
`--resume` to repair or verify that scheduled copy without another epoch. A
partial-epoch checkpoint cannot reconstruct a missing earlier epoch. Existing
retained files are never overwritten. Atomic publication requires hard-link
support in the output
filesystem. A copy or publication error stops the run after `latest.pt` has been
saved. A hard kill can leave a `.retained-*` temporary file. Copies consume disk
and I/O; allow approximately one checkpoint's size per retained epoch and
monitor available space. The normal `--resume` reads
`latest.pt`; restoring an earlier file requires a separate output directory and
the same source, data and recipe. Retaining checkpoints does not establish which
epoch is best or guarantee convergence.

```bash
python -m diffusion_planner.evaluate --data-dir /path/to/npz \
  --manifest /path/to/validation.json --config configs/paper-model.json \
  --checkpoint checkpoints/example/latest.pt --ema --collision-guidance
python -m diffusion_planner.benchmark --data-dir /path/to/npz \
  --manifest /path/to/train.json --config configs/paper-model.json
python -m diffusion_planner.tuning --data-dir /path/to/npz \
  --manifest /path/to/train.json --config configs/paper-model.json \
  --max-seconds 60 --output tuning.json
```

Evaluation reports diagnostic single-sample open-loop displacement, not
nuPlan's closed-loop score. Collision guidance and checkpoint compatibility
have only limited CPU fixtures, and exact box ties can differ from upstream.
Benchmarks and the tuner support CPU and an unverified CUDA path. On CPU, the tuner compares one
and two CPU threads and can include worker persistence and prefetch settings with
`--include-workers` or fused AdamW with `--include-fused`. Set `--max-trials`
to bound candidate trials. `--include-microbatch`, `--include-bf16` and
`--include-compile` add their respective comparisons. `--include-pin-memory`
adds a pinned-memory candidate on CUDA. Set a sufficiently high
trial limit for each selected candidate to run twice. It uses
repeated isolated trials and retains the baseline unless correctness and a
measured speed gain are established. Its time limit applies to trial
execution, including child-process startup. Results are not universal.

To opt into local MLflow tracking, install `.[tracking-client]` and pass
`--mlflow-uri sqlite:///mlflow.db` to the training command. The GPU training lock
already includes this lightweight client. It logs metrics and artifacts but does
not include UI assets. The separate `.[tracking]` extra installs full MLflow and
Pillow; check current advisories before using it. Each resumed session starts a
new run linked by its recipe/data identity. Logging failures are visible. Add
`--log-trajectory` for a sampled open-loop diagnostic SVG or `--log-checkpoint`
to upload checkpoints. Both require `--mlflow-uri`.

## Experimental distributed trainer

Use the separate distributed entry point for FP32 rank-local loss averaging.
For a synthetic CPU fixture, run:

```bash
torchrun --standalone --nproc-per-node=2 -m diffusion_planner.distributed_train \
  --data-dir /tmp/diffusion-smoke --manifest /tmp/diffusion-smoke/train.json \
  --config configs/smoke-model.json --output /tmp/diffusion-distributed --epochs 1
```

`--batch-size` is per rank. The distributed sampler pads the split to equal
lengths and the loader drops incomplete per-rank batches. The checkpoint stores
per-rank random state and requires the same world size, data and recipe on
resume. CPU Gloo recovery and gradient synchronization are tested. CUDA/NCCL
is unverified. `--augment`, `--val-manifest` and `--mlflow-uri` enable
augmentation, rank-zero diagnostic validation and tracking. This entry point
also supports `--accumulation-steps` and `--precision bf16`. The default
collective timeout is 1800 seconds and can be changed with
`--distributed-timeout-seconds`. Each rank reduces its local sample and
valid-neighbor losses before DDP averages gradients across ranks. This can
differ from a global valid-point average and from unaccumulated updates.

## Optional nuPlan planner boundary

`diffusion_planner.nuplan_adapter.NuPlanPlanner` accepts a model with loaded
weights and an injected feature provider. `AgentFeatureProvider` converts SDK history and tracked objects into raw ego,
agent and static tensors. Compose it with `MapProvider` for lane, route and traffic-light tensors.
The practical map provider does not perform released route correction or connectivity pruning. The released inference path zeros ego motion
fields, while this provider uses current SDK dynamics. Both preprocessing parity
and actual SDK compatibility remain unverified. The boundary normalizes observations, samples joint trajectories
and converts ego predictions into SDK trajectory states. It is tested with SDK
mocks and synthetic tensors. A synthetic smoke test ran with SDK commit `7814310e0bd65c6e21f06b81eedfec2ac9a06aa9` and mock map geometry in an isolated Python 3.11 environment. Real-map integration, preprocessing parity and real-scenario validation remain open.

## Illustrated notebook

Open the [GitHub edition](notebooks/diffusion_planner_walkthrough.ipynb) in the repository, or download the [standalone edition](notebooks/diffusion_planner_walkthrough_offline.ipynb) for offline use. Both carry the same executable cells, default to seeded CPU examples and have empty stored outputs.

To change a figure, edit its SVG or its entry in `notebooks/assets/architecture/lessons.json`. From the repository root, build both editions in a dedicated Linux/Python 3.11 environment.

```bash
python -m pip install --no-deps --require-hashes -r requirements/figures.lock
python scripts/build_notebook_figures.py
python scripts/build_notebook_figures.py --check
```

The renderer and fonts are required only for editing or rebuilding the assets. [Figure inventory](notebooks/assets/architecture/README.md)
