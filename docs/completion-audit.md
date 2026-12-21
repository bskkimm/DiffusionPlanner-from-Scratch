# Completion audit

This audit compares the repository with the pinned playbook at
`707c64b138d5e6c534af3d197fd4f278aab03d45` and the
`pytorch-paper-from-scratch` skill. The original audit excluded actual-data runs
and full training. Subsequent authorized bounded real-data GPU preflights are
recorded in [shared-data-readiness.md](shared-data-readiness.md); unrestricted
full training remains outside that preflight scope.

| Area | Evidence | Remaining work |
| --- | --- | --- |
| Research and model | Paper and pinned upstream source are mapped in [paper-to-code](paper-to-code.md). CPU fixtures cover encoder, decoder, VP marginals, losses, sampling and collision guidance. | Released weights, full-dimension checkpoint parity and real-data parity remain unverified. |
| Notebook | Both notebook editions execute offline. Twelve editable illustrations have reproducible previews, attachments and numerical tests. | The current revision's GitHub viewer should be checked after publication. |
| Training and tracking | The practical trainer supports FP32 and CPU-tested BF16, gradient accumulation, optional fused AdamW and compilation, EMA, augmentation, validation, provenance, resume and optional MLflow. CPU resume was compared with zero workers, one nonpersistent worker, and one persistent worker on deterministic NPZ reads with augmentation in the main process. | An experimental distributed trainer supports FP32 CPU Gloo with per-rank RNG recovery and rank-local loss averaging. Its CUDA/NCCL path is unverified. Distributed accumulation, BF16, rank-zero validation, optional augmentation and tracking have synthetic CPU coverage. Losses are reduced per rank before gradient averaging. Worker-side random transforms require additional recovery state. CUDA BF16 and the production compilation backend need target-hardware validation. These capabilities are needed for the full paper-scale recipe. |
| Evaluation | The implementation provides a diagnostic open-loop evaluator, collision guidance and an optional nuPlan planner boundary with a supplied feature provider. | Synthetic-tested ego/agent and map providers are present. The map provider omits route correction and connectivity pruning. A Python 3.11 synthetic smoke test used actual nuPlan SDK objects and mock map geometry. Real-map compatibility, closed-loop metrics and feature parity remain unverified. Real assets, the SDK and an authorized compute environment are prerequisites for verification. |
| Performance | Loader, cached-step and end-to-end measurements and bounded correctness-gated tuning have been run on the local RTX 4090; see the [readiness report](shared-data-readiness.md) for configurations, evidence and limitations. | BF16 and compiled candidates failed their measured correctness comparisons, and fused AdamW gave conflicting results across trials. Full-run throughput and paper-scale multi-GPU behavior remain unverified. |
| Environments and delivery | CPU Python 3.11/3.12 dependencies, a hash-locked Linux/Python 3.11 GPU candidate, reproducible figures, CI, signed commits, protected main and a review process are in place. | The GPU lock excludes system components and external source checkouts; its longer learning comparison and a trusted GPU CI runner remain outstanding. Workflow lint and retained unit-test failure reports are configured in CI. |

The implementation and synthetic checks are useful for learning and debugging.
They do not establish the paper's planning performance. See
[results.json](../reports/results.json) for the measured synthetic run and its
revision. The new changes do not retroactively update those measurements.
