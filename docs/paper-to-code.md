# Source and implementation audit

This is an initial code audit, not a claim of paper or checkpoint parity. The
paper is https://arxiv.org/abs/2501.15564; the official code was inspected at
`a3a621f0b724c5fa6447f7a2fbaf9e0387bd35df` from the local checkout. The paper HTML and its appendix were retrieved on 2026-11-23.

| Area | Local implementation | Official source examined | Evidence / gap |
| --- | --- | --- | --- |
| Context encoding | `src/diffusion_planner/model/encoder.py` | `diffusion_planner/model/module/encoder.py` | Reduced CPU training/evaluation context encoder fixtures match upstream with mapped weights and padded inputs; official checkpoint and full-dimension parity remain unverified. |
| Route conditioning and denoising | `src/diffusion_planner/model/dit.py` | `diffusion_planner/model/module/dit.py`, `decoder.py` | Reduced CPU DiT-block and full-decoder fixtures match upstream with matched weights and inputs in training and evaluation; official checkpoint and full-dimension parity remain unverified. |
| VP noising and objective | `src/diffusion_planner/diffusion.py`, `model/planner.py` | `model/diffusion_utils/sde.py`, `loss.py` | Fixed CPU fixtures match upstream VP marginals, both loss types and a scalar model gradient with partial and empty neighbor labels; full-model and real-data parity remain unverified. |
| Training data | `src/diffusion_planner/data.py` | `utils/dataset.py`, `train_epoch.py` | NPZ loading, participant slicing and target encoding are implemented; real samples and source parity remain unverified. The neighbor mask is computed before heading conversion. |
| Observation normalization | `normalizer.py` | `normalization.json`, `utils/normalizer.py`, `train_epoch.py` | The trainer and evaluator apply the cached upstream statistics and preserve zero-padded observation rows. |
| Training | `train.py`, `training.py` | `train_epoch.py`, `train_predictor.py` | Practical single-process AdamW training and epoch resume are tested synthetically; EMA, epoch warmup and opt-in ego perturbation are included; a separate experimental distributed path has synthetic two-rank CPU recovery checks; distributed augmentation, rank-zero validation and tracking have synthetic CPU tests; real-data verification remains missing. |
| Sampling | `sampling.py` | `model/diffusion_utils/sampling.py` | Unguided second-order DPM-Solver++ matches three fixed CPU operator fixtures. A guided CPU fixture and the exact-tie limitation are documented below. Released-checkpoint parity is open. |
| Evaluation | `metrics.py`, `evaluate.py` | `planner/planner.py` and simulator configuration | Diagnostic single-sample ego ADE/FDE only; no official closed-loop evaluation or measured planning metrics. |
| Notebook | `notebooks/diffusion_planner_walkthrough.ipynb` | Model modules above | Twelve SVG figures are linked to teaching cells and arithmetic fixtures. The notebook defines the architecture locally and tests package loss/gradient parity. Real-data and released-checkpoint parity remain open. |

The official pipeline normalizes observations after any augmentation, while
future `(x, y, cos(yaw), sin(yaw))` states use the separate state normalizer.
Zero padding and the order of these operations matter. Frame, units, full
objective weights, splits and metrics require further source/paper verification.
Synthetic tests cannot establish planning performance.

## Paper anchors and deliberate differences

- Sections 3.2 and 4.1–4.2 describe VP diffusion, joint trajectory generation, context encoders, route conditioning and DiT. The local model implements an x-start objective; matched-weight CPU comparisons for the encoder and decoder are recorded below.
- Section 4.3 and Appendix C.3 describe differentiable guidance energies. `guidance.py` contains an oriented-box separating-axis operator that agreed with upstream to `7.2e-7` maximum absolute error over 100 seeded CPU box pairs. The sampler supports released-style collision scoring with a stop-gradient proxy; a non-degenerate end-to-end CPU fixture matches upstream within `2.4e-7`. Exact coincident-box ties can choose a different gradient direction, and full checkpoint and real-data guided parity remain unverified. Experimental differentiable energies are also available.
- Appendix C.1 uses nuPlan training data, 1 million scenarios, 100 m map context and two seconds of history. It perturbs the current ego state, applies quintic interpolation, transforms into ego coordinates, and normalizes with x mean 10 and scale 20. The practical loader expects already preprocessed data; opt-in perturbation and interpolation are checked against synthetic CPU fixtures, not real-data runs.
- Appendix C.1 reports 500 epochs, batch 2048 on eight A100 GPUs, five warmup epochs and AdamW at 5e-4. The practical runner uses a different single-process configuration, with EMA, epoch warmup and optional perturbation. The separate experimental distributed runner supports accumulation and BF16 with synthetic CPU checks, but CUDA/NCCL parity is unverified. These differences can materially affect learned behavior.
- Appendix C.2 uses DPM-Solver++ and low-temperature sampling. The unguided solver uses second-order multistep updates and log-SNR spacing; three fixed CPU operator fixtures match the released solver. Temperature-scaled initial noise matches upstream on fixed 10-step CPU fixtures at temperatures 0, 0.5 and 1; released-checkpoint parity remains unverified.
- Section 5 evaluates closed-loop driving; diagnostic ADE/FDE in this repository cannot establish those results.

- The draft initially used stochastic depth in Mixer residuals instead of the released MLP dropout and used a different stochastic-depth mask generator. Both were corrected. With identical reduced weights, inputs, masks, mode and random seed, context encoder output differed from upstream by at most `4.8e-7` in the tested CPU run (PyTorch 2.9.1 and timm 1.0.10). This is a local operator check, not full-model or checkpoint parity.

- The DiT block now uses the upstream tanh-approximated GELU; a reduced matched-weight CPU fixture checks its output against the released block.

- The reduced full decoder was compared with the released DiT at identical mapped weights and matched seeded inputs in both train and evaluation modes; the observed maximum CPU output difference was zero. This does not test official weights, guidance, or full dimensions.

- `--augment` uses the released default perturbation ranges and Pacifica wheelbase. A seeded synthetic CPU comparison against upstream differed by at most `6.3e-5` in the tested future positions/headings, consistent with solving the quintic system instead of multiplying by a precomputed inverse. GPU parity, additional edge cases and real samples remain unverified.

- `checkpoint_import.py` maps the pinned upstream model names with strict key/shape validation. A reduced randomly initialized upstream model compared against this implementation in training mode with mapped weights and matched inputs produced maximum context error `4.8e-7` and trajectory output error `1.8e-7` on the tested CPU. Released checkpoint files and their provenance have not been verified.

- The released frame transform treats neighbor future `(x, y) == (0, 0)` as missing even when yaw is nonzero. This implementation uses all three raw fields, matching the loss mask and preserving valid origin states. This intentional edge-case deviation avoids discarding labels.

## Reproducible diffusion operator fixtures

`tests/test_diffusion.py` records CPU float32 outputs from pinned upstream commit
`a3a621f0b724c5fa6447f7a2fbaf9e0387bd35df` (`VPSDE_linear` and
`diffusion_loss_func`), generated with PyTorch 2.9.1. The marginal fixture uses
`beta_min=0.1`, `beta_max=20`, times 0.001, 0.5 and 1, and twelve sequential
inputs. The loss fixtures reset `torch.manual_seed(197)` before each call, use
one batch, two neighbors, three future steps and a scalar-weight denoiser
`0.37*x + 0.1*t`; they check x-start and score objectives, partial and all-empty
neighbor masks, and the gradient of the sum of losses. Tolerances are 1e-6
relative / 1e-7 absolute for marginals and 2e-6 for loss/gradient. Inputs and
expected outputs are embedded in the tests, which run offline; no upstream
checkout is needed to run them. These are operator fixtures, not checkpoint or
real-model parity.

`tests/test_sampling.py` records the upstream `NoiseScheduleVP` and
`DPM_Solver` with x-start model `0.25*x + t`, ten second-order multistep
log-SNR steps and final denoising. The same fixed noise is scaled by temperatures
0, 0.5 and 1; comparisons use relative tolerance 1e-4 and absolute tolerance
1e-6. These verify temperature scaling through the solver on this fixture; they
do not verify released checkpoint or real-scene behavior.
