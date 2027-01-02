# Diffusion Planner from Scratch

An independent PyTorch study of **Diffusion-Based Planning for Autonomous Driving with Flexible Guidance** (Zheng et al., ICLR 2025). The model uses dimensions documented for the public checkpoint, while tests use reduced tensor sizes. Numerical parity with the official model and paper results has not been established.

## Full-training readiness

The model-specific loader, trainer, resume support, and checkpoint retention are merged to `main`. A one-million-scene shared cache and the 998,065-scene practical training split are prepared. **The tested practical six-epoch full-data recipe is ready.** Its seed-7 run completed with declining training and fixed-validation loss, and the predeclared 274-scene held-out reserve improved from epoch 1 to epoch 6. RTX 4090 access works through approved elevated commands; the ordinary sandbox cannot see NVIDIA device nodes. The local epoch-6 checkpoint is excluded from Git. This result is not the paper's 500-epoch, eight-A100 recipe or an official nuPlan closed-loop result. See the [readiness report](docs/shared-data-readiness.md), [machine-readable evidence](reports/readiness-fullscale-seed7-reserve-20261230.json), and [command guide](COMMAND_GUIDE.md).

## Quick start

```bash
python3 -m pip install -e ".[dev]"
python3 -m pytest
jupyter notebook notebooks/diffusion_planner_walkthrough.ipynb
```

Start with the [illustrated walkthrough](notebooks/diffusion_planner_walkthrough.ipynb). This Jupyter notebook pairs sophisticated architecture illustrations with text explanations and corresponding executable PyTorch code, step by step. Its twelve figures trace a scene through joint planning, from heading and padding conventions to the collision-guided solver and displacement metrics. For a single file with embedded images, download the [offline notebook](notebooks/diffusion_planner_walkthrough_offline.ipynb).

## What is implemented

- Agent-history, static-object, and lane encoders, including official type, speed-limit, traffic-light, and positional embeddings.
- Official MLP-Mixer and masked context-fusion transformer structure.
- Official route MLP-Mixer encoder and route-plus-timestep conditioning.
- Official DiT block order, adaLN-Zero modulation, agent identity embeddings, and final adaLN projection.
- Continuous VP-SDE, released `x_start` loss construction, state normalization, and current-state preservation.
- Second-order DPM-Solver++ sampling with an optional physical collision score, diagnostic displacement metrics, and upstream checkpoint-key mapping.
- A single-process NPZ trainer with augmentation, gradient accumulation, optional fused AdamW, epoch or opt-in mid-epoch recovery, optional early/periodic full-state checkpoint retention, EMA, validation, optional MLflow, and throughput measurements.

The source audit records matched-weight comparisons on reduced CPU fixtures. Bounded real-data GPU pilots and a shared-data preparation pipeline are documented in the [training readiness report](docs/shared-data-readiness.md); full training readiness is not yet established. Released checkpoint verification and official nuPlan closed-loop evaluation remain open. An experimental distributed trainer is CPU-tested and has an unverified CUDA/NCCL path. The optional `diffusion_planner.nuplan_adapter` exposes a planner boundary. `AgentFeatureProvider` constructs ego, neighbor and static-object tensors and composes with `MapProvider` for practical lane and route tensors. A synthetic test exercises actual SDK objects with mock map geometry. Real-map integration and preprocessing parity remain unverified. The [completion audit](docs/completion-audit.md) records each gap against the pinned playbook. [Source audit](docs/paper-to-code.md) · [Paper brief](docs/paper-brief.md) · [Measured synthetic results](reports/results.json)

This is an executable research and teaching implementation, not a validated reproduction of the paper's results. Full training, official evaluation, released-checkpoint validation and paper-scale GPU verification remain separate gates. The practical map adapter also does not yet implement the upstream route correction and connectivity pruning.

## Learn the architecture

The notebook defines the model locally and runs with seeded CPU tensors. Follow the worked examples in order or open the [figure inventory and editable SVGs](notebooks/assets/architecture/README.md).

1. Encode a future heading and distinguish a missing neighbor from a real point at the origin.
2. Follow both axes of the Mixer, scene-key masking, route and time conditioning, and the two gated residuals inside a DiT block.
3. Pack a participant’s 81 states, apply noise to its future, and differentiate the masked objective.
4. Step through DPM-Solver++, inspect a collision-guidance gradient, compute ADE and last-valid FDE, and resume an epoch checkpoint.

## Install and test

Supported CPU environments are Python 3.11 and 3.12. Install `requirements/cpu-py311.lock` or `requirements/cpu-py312.lock`, then install the project with `python -m pip install --no-deps --no-build-isolation .`. Those CPU locks do not cover GPU or MLflow dependencies. A separately tested Linux/Python 3.11 GPU training lock and its limits, including its lightweight MLflow client and separate preprocessing requirements, are described in the [readiness report](docs/shared-data-readiness.md). Python 3.10 support was dropped because its newest compatible filelock version has known advisories and the fixed version requires Python 3.11 or later.

```bash
python3 -m pip install -e ".[dev]"
python3 -m pytest
```

## Upstream dataset and preprocessing

The official Diffusion-Planner model is trained with [nuPlan v1.1](https://www.nuscenes.org/nuplan#download).
Create an account, accept the [nuPlan terms of use](https://www.nuscenes.org/terms-of-use), and manually
download all required archives from the official portal. The nuPlan devkit's
[dataset setup guide](https://nuplan-devkit.readthedocs.io/en/latest/dataset_setup.html) specifies the
archives and extraction layout. After extraction, the upstream preprocessing script needs paths such as:

```text
~/nuplan/dataset/nuplan-v1.1/splits/trainval
~/nuplan/dataset/maps
```

> **This repository does not download the dataset.** It does not include nuPlan SDK preprocessing. A practical single-process loader and training runner accept upstream-generated NPZ files.

To generate the data used by the official training pipeline, install the [nuPlan devkit](https://github.com/motional/nuplan-devkit)
and the [official Diffusion-Planner repository](https://github.com/ZhengYinan-AIR/Diffusion-Planner):

```bash
git clone https://github.com/motional/nuplan-devkit.git
cd nuplan-devkit
python3 -m pip install -e .
python3 -m pip install -r requirements.txt

cd ..
git clone https://github.com/ZhengYinan-AIR/Diffusion-Planner.git
cd Diffusion-Planner
python3 -m pip install -e .
python3 -m pip install -r requirements_torch.txt
```

In the upstream [`data_process.sh`](https://github.com/ZhengYinan-AIR/Diffusion-Planner/blob/main/data_process.sh),
set the three variables to your extracted nuPlan directories and the desired generated-data output directory:

```bash
NUPLAN_DATA_PATH="$HOME/nuplan/dataset/nuplan-v1.1/splits/trainval"
NUPLAN_MAP_PATH="$HOME/nuplan/dataset/maps"
TRAIN_SET_PATH="/path/to/diffusion-planner-train-set"
```

Then run the upstream preprocessing script:

```bash
chmod +x data_process.sh
./data_process.sh
```

The script invokes `data_process.py` with those paths and `--total_scenarios 1000000`. Point the practical runner at the resulting NPZ files and a JSON list of relative paths:

```bash
python -m diffusion_planner.train --data-dir /path/to/generated-data \
  --manifest /path/to/train-list.json --output checkpoints/example --epochs 1
# To resume at an epoch boundary, keep all options the same and increase --epochs:
python -m diffusion_planner.train --data-dir /path/to/generated-data \
  --manifest /path/to/train-list.json --output checkpoints/example --epochs 2 --resume
```

This runner hashes sample contents and the recipe to reject changed data or settings on resume. It runs the actual loss and optimizer on CPU by default. It is a practical baseline, not the official distributed training recipe: it implements EMA, epoch- or update-based warmup, experimental update-based cosine decay, optional `--cosine-end-epoch` schedule scaling from the prepared manifest, `--checkpoint-steps` mid-epoch recovery and `--retain-first-epochs` and `--retain-every-epochs` snapshots, `--augment` ego-state perturbation and `--val-manifest` diagnostic loss. The optional `--open-loop-manifest` reports fixed-seed overall, city, source and near-start ADE/FDE each epoch on a source-disjoint development split; these are prepared-data diagnostics, not nuPlan closed-loop scores. Official closed-loop validation remains unavailable. Augmentation expects 10 Hz raw futures with at least 21 steps. Bounded augmented real-data GPU pilots and forced-interruption recovery checks are described in the [readiness report](docs/shared-data-readiness.md), including their limits. Optional MLflow session logging has been checked against a local SQLite store with MLflow 3.14. Only load checkpoints you trust. The sampler in `sampling.py` includes an unguided DPM-Solver++ path checked against three fixed upstream CPU operator fixtures, plus a simpler deterministic alternative. The solver supports released-style collision guidance and experimental caller-provided energy guidance. The collision path matches a non-degenerate upstream CPU fixture; exact ties, checkpoint parity and real-data behavior remain unverified.

When training is configured with both `--val-manifest` and `--open-loop-manifest`, the live MLflow dashboard keeps four primary metric series: training loss, validation loss, overall open-loop ADE, and overall open-loop FDE. By default, ADE averages all 80 target points across the 8-second, 10 Hz prediction horizon; FDE uses the final point. The metrics watcher reads the first configured open-loop seed and custom horizon from the training recipe, then refreshes the run description and metric series without running inference:

```bash
python -m pip install '.[tracking-client]'
PYTHONPATH=src python scripts/watch_training_dashboard.py \
  --mlflow-uri sqlite:///mlflow.db --run-id <MLFLOW_RUN_ID> \
  --checkpoint-dir checkpoints/example
```

For trajectory artifacts, start the metrics watcher first, then install OpenCV and FFmpeg and run the separate CPU sidecar. It renders three MP4s per retained epoch (lane following, turn, and lateral shift) and uploads them under `trajectory_scenarios/epoch-NNNNNN` in the metrics companion run. Each video re-runs the planner every 100 ms at the current model-generated ego state, showing a fresh 8-second forecast each time from t=0 through t=8 seconds. The first point of each forecast advances the next input, so this is an explicitly closed-loop model diagnostic with no ground-truth corrections after t=0; it is not a real observed-scene replay. Scenario examples are selected geometrically from the validation manifest, not from nuPlan scenario labels. The CPU sidecar does not update the run description.

### Trained-model inference preview

This preview comes from the epoch 109 checkpoint of the active 150-epoch training run. It shows the planner re-predicting a complete 8-second trajectory every 100 ms while the model-driven ego state advances. The path is a diagnostic closed-loop rollout; after its initial state, it is not corrected with recorded future observations and is not an official nuPlan closed-loop evaluation.

![Rolling Diffusion Planner inference from the trained epoch 109 checkpoint: the ego advances and a fresh 8-second forecast is generated at each 100 ms update.](docs/assets/trained-rolling-inference-epoch-109.gif)

The GIF is a compact 5 fps README preview. Full 10 fps MP4s, including lane-following and lateral-shift examples, are logged in MLflow under `trajectory_scenarios/epoch-000109/` in the metrics companion run. The legend distinguishes the model-generated rollout, the current forecast regenerated at each timestamp, and recent forecasts.

```bash
python -m pip install '.[tracking-client,visualization]'
PYTHONPATH=src python scripts/watch_trajectory_scenarios.py \
  --data-dir data --validation-manifest data/practical-split-v3/validation.json \
  --checkpoint-dir checkpoints/example --config configs/paper-model.json \
  --output-dir artifacts/example/trajectory_videos \
  --mlflow-uri sqlite:///mlflow.db --run-id <SOURCE_RUN_ID>
```

To compute diagnostic open-loop ego displacement on a separate NPZ split:

```bash
python -m diffusion_planner.evaluate --data-dir /path/to/generated-data \
  --manifest /path/to/validation-list.json --checkpoint checkpoints/example/latest.pt --ema
```

This reports ADE/FDE in meters for a single sampled trajectory; add `--collision-guidance` to enable the released-style collision score. It is not a nuPlan closed-loop score. Use the same `--config` file as training when overriding model dimensions. `--official-checkpoint` maps keys from the pinned upstream model; its mapping was tested on synthetic upstream weights, not an actual released checkpoint.

Optional tracking uses `--mlflow-uri sqlite:///mlflow.db`. For the lightweight client, install `.[tracking-client]`; the GPU training lock already includes it. Local metric and artifact logging work, but its server does not include the UI assets. The separate `.[tracking]` extra installs full MLflow and its UI dependencies, including Pillow; check current advisories before using that environment. Each resumed session gets a separate run linked by the same data/recipe identity. MLflow is disabled by default. With tracking enabled, add `--log-trajectory` to upload a seeded open-loop SVG of a prediction and target, or `--log-checkpoint` to upload epoch checkpoints. When both optional validation manifests are configured, the metrics companion run contains training loss, validation loss, overall ADE, and overall FDE, plus separate per-epoch trajectory videos when the video sidecar is enabled. Elapsed time, epoch timing, completion, and provisional remaining time appear in its description, refreshed by the metrics watcher. ADE averages every configured target point and FDE uses the final target point; the default config has 80 points at 10 Hz (8 seconds). The first configured open-loop seed supplies these dashboard metrics; subgroup diagnostics are printed to the trainer log but are not graphed in the companion run.

To measure loader, cached optimizer step, and end-to-end throughput, run `python -m diffusion_planner.benchmark --data-dir /path/to/generated-data --manifest /path/to/train-list.json --output benchmark.json`. The optional `--device cuda` records synchronized timings and CUDA peak memory when a CUDA environment is available. `--workers` chooses loader workers. Cache conditions are recorded rather than controlled.

The bounded tuner accepts `--max-seconds 60 --max-trials 6 --include-workers --output tuning.json`. Optional candidates can be enabled with `--include-fused`, `--include-microbatch`, `--include-bf16` and `--include-compile`. Increase the trial limit to allow two runs per candidate. On CPU it compares repeated end-to-end FP32 trials for one and two threads and, when requested, one worker, fused AdamW, half-sized microbatches with accumulation, BF16, or compilation. Each candidate must match the reference outputs, loss, gradients and short-learning parameters before selection, and must be at least 5% faster. The report records the hardware inventory, dataset identity and every attempted trial. An optional `--device cuda` path records GPU memory and applies the same correctness gates, including an opt-in `--include-pin-memory` candidate. CUDA tuning is unverified because no GPU was available. The practical trainer accepts `--workers` and `--persistent-workers`, `--fused-adamw`, `--accumulation-steps`, `--precision bf16` and `--compile-model`. CPU BF16 and a lightweight compile plumbing test are covered. CUDA BF16 and production compilation remain unverified.

The tuner's untimed correctness probe uses shared per-sample diffusion draws and disables dropout so batch partitions can be compared. It uses AdamW with `eps=1e-4` in this probe to limit amplification of near-zero rounding differences; timed training uses the normal optimizer settings and stochastic behavior. This is a bounded numerical check, not a guarantee that all stochastic training runs or batch partitions are equivalent. The tuner retains the baseline when equivalence is not established.


### Released-checkpoint tensor contract

```text
neighbor_agents_past: (batch, 32 agents, 21 history steps, 11 features)
static_objects:      (batch, 5 objects, 10 features)
lanes:               (batch, 70 lanes, 20 points, 12 features)
route_lanes:         (batch, 25 lanes, 20 points, 12 features)
ego_current_state:   (batch, 10 features)
future trajectory:   (batch, 11 participants, 80 steps, 4 features)
```

The 11 participants are ego followed by ten nearest neighbors. Each future state contains `(x, y, cos(yaw), sin(yaw))`, matching the paper's compact trajectory representation.

## Repository layout

```text
src/diffusion_planner/
  config.py                 # dimensions and diffusion hyperparameters
  diffusion.py              # VP schedule and forward noising
  guidance.py               # differentiable energy functions
  data.py                   # upstream NPZ dataset and target encoding
  train.py, training.py     # practical runner and recoverable checkpoints
  sampling.py               # unguided DPM-Solver++ and deterministic sampler
  model/mixer.py            # token/channel MLP mixing
  model/encoder.py          # structured context encoders
  model/dit.py              # timestep-conditioned DiT denoiser
  model/planner.py          # loss, sampling, state constraint
notebooks/                  # step-by-step standalone explanation
tests/                      # shape, gradient, and notebook checks
```

## References

- [Paper](https://arxiv.org/abs/2501.15564)
- [Official implementation](https://github.com/ZhengYinan-AIR/Diffusion-Planner)
- [Project page](https://zhengyinan-air.github.io/Diffusion-Planner/)

```bibtex
@inproceedings{zheng2025diffusionbased,
  title={Diffusion-Based Planning for Autonomous Driving with Flexible Guidance},
  author={Yinan Zheng and Ruiming Liang and Kexin Zheng and Jinliang Zheng and Liyuan Mao and Jianxiong Li and Weihao Gu and Rui Ai and Shengbo Eben Li and Xianyuan Zhan and Jingjing Liu},
  booktitle={The Thirteenth International Conference on Learning Representations},
  year={2025}
}
```
