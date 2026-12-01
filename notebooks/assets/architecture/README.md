# Diffusion Planner figure inventory

The walkthrough contains **12 illustrations**. Open an SVG to inspect or edit individual labels and paths. Each figure sits at the end of its named Markdown cell, immediately before the associated demonstration or definition. The opening illustration precedes the architecture index.

| Figure | Notebook cell | Worked question | Source |
| --- | --- | --- | --- |
| [pipeline](pipeline.svg) | `7fb27b941602401d91542211134fc71a` | How does one denoiser serve both training and planning? | [model/planner.py](../../../src/diffusion_planner/model/planner.py), [model/dit.py](../../../src/diffusion_planner/model/dit.py), [sampling.py](../../../src/diffusion_planner/sampling.py) |
| [inputs](inputs.svg) | `72eea5119410473aa328ad9291626812` | Which zero rows describe a missing neighbor? | [data.py](../../../src/diffusion_planner/data.py), [normalizer.py](../../../src/diffusion_planner/normalizer.py), [model/planner.py](../../../src/diffusion_planner/model/planner.py) |
| [mixer](mixer.svg) | `504fb2a444614c0babb325280ed9130a` | Which axis does each MLP mix? | [model/mixer.py](../../../src/diffusion_planner/model/mixer.py), [model/encoder.py](../../../src/diffusion_planner/model/encoder.py), [model/dit.py](../../../src/diffusion_planner/model/dit.py) |
| [context](context.svg) | `28d3efd5258a48a79c179ea5c6759f01` | Which scene keys can a query read? | [model/encoder.py](../../../src/diffusion_planner/model/encoder.py) |
| [dit](dit.svg) | `1944c39560714e6e80c856f20744a8e5` | Where do the residual connections stop? | [model/dit.py](../../../src/diffusion_planner/model/dit.py), [model/planner.py](../../../src/diffusion_planner/model/planner.py) |
| [route-time](route-time.svg) | `35ffc1ce1c7b4df9ace1bc936b8b1dc2` | How do one route and one time become a condition? | [model/dit.py](../../../src/diffusion_planner/model/dit.py), [config.py](../../../src/diffusion_planner/config.py) |
| [assembly](assembly.svg) | `81ff116bae5b45f6b6dae177083008cf` | What does a trajectory token contain? | [model/planner.py](../../../src/diffusion_planner/model/planner.py), [model/dit.py](../../../src/diffusion_planner/model/dit.py), [config.py](../../../src/diffusion_planner/config.py) |
| [loss](loss.svg) | `72c31777baf4441b988909d29205560c` | Which errors contribute to a parameter update? | [diffusion.py](../../../src/diffusion_planner/diffusion.py), [model/planner.py](../../../src/diffusion_planner/model/planner.py), [training.py](../../../src/diffusion_planner/training.py) |
| [sample](sample.svg) | `27531e93873647d9a5bf1112f2051a59` | What changes at each reverse-time step? | [sampling.py](../../../src/diffusion_planner/sampling.py), [diffusion.py](../../../src/diffusion_planner/diffusion.py) |
| [guidance](guidance.svg) | `collision-guidance` | How does physical overlap steer the normalized prediction? | [guidance.py](../../../src/diffusion_planner/guidance.py), [sampling.py](../../../src/diffusion_planner/sampling.py), [evaluate.py](../../../src/diffusion_planner/evaluate.py) |
| [metrics](metrics.svg) | `94ae71b6e24e4355a139fb9fe2e09b64` | Which time is final when future labels have gaps? | [metrics.py](../../../src/diffusion_planner/metrics.py), [evaluate.py](../../../src/diffusion_planner/evaluate.py), [normalizer.py](../../../src/diffusion_planner/normalizer.py) |
| [recovery](recovery.svg) | `epoch-recovery` | Which state determines the next epoch after a restart? | [train.py](../../../src/diffusion_planner/train.py), [training.py](../../../src/diffusion_planner/training.py), [tracking.py](../../../src/diffusion_planner/tracking.py) |

The scene figure combines the three context token types. The route figure combines spatial and time conditioning at their addition. The loss figure follows both reductions through the parameter update. Assembly, collision guidance, and displacement diagnostics each have their own figure because each uses a different tensor, coordinate system, or validity rule.

The figures use the released configuration of 11 participants, 81 states per participant and 192 hidden channels. Smaller tensors, synthetic geometry and chosen weights are labeled on the plates.

## Verification

The twelve final 1200-pixel previews were individually inspected on 2026-11-29
by Codex against the corresponding source modules. The independent local
review examined the layouts at 860 and 1024 pixels and prompted corrections to
the attention masks, solver terminology, valid-label example and Mixer
interaction. The guidance and Mixer revisions received a second inspection.
The worked numerical examples are checked by
`tests/test_illustrated_examples.py`. The standalone edition was rendered with
nbconvert 7.17.1 and its twelve embedded PNGs were detected in the output HTML.
On 2026-11-29 the GitHub notebook viewer returned all twelve PNGs with bytes matching the reviewed assets at commit `25c63b3d4eec0884eb1e2e082d9d159e2cdaa193`.
