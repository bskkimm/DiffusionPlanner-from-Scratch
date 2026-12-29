# Paper implementation brief

- Paper: Zheng et al., *Diffusion-Based Planning for Autonomous Driving with Flexible Guidance*, ICLR 2025, https://arxiv.org/abs/2501.15564.
- Official source: https://github.com/ZhengYinan-AIR/Diffusion-Planner, commit `a3a621f0b724c5fa6447f7a2fbaf9e0387bd35df`, confirmed as remote main on 2026-11-24.
- Repository: `bskkimm/DiffusionPlanner-from-Scratch`, base `main`; public.
- Playbook: `bskkimm/paper-reimplementation-playbook`, commit `707c64b138d5e6c534af3d197fd4f278aab03d45`, confirmed as remote main on 2026-11-23.
- Audience: readers learning the paper and PyTorch implementation.
- Target: source-grounded implementation and teaching notebook. Operator and metric parity need separate evidence.
- Data: local, prepared nuPlan-derived data is available but excluded from Git. `data/dp-shared-1m-v2` contains 1,000,000 training scenes and 1,600 validation scenes. The practical `data/practical-split-v3` split contains 998,065 training scenes, 1,600 validation scenes, and development holdouts of 1,558 Boston scenes from five training logs and 377 Pittsburgh scenes from one training log. These holdouts have been inspected during development and are not independent final tests; the practical selections are not the official paper distribution. A separate 274-scene six-log Boston/Singapore reserve remains sealed. No new data download is authorized.
- Weights: random initialization; no pretrained weights loaded or verified.
- Hardware: the corrected six-epoch real-data GPU preflight completed on an RTX 4090 with the hash-locked PyTorch 2.15.0/CUDA 13.2 environment (see [training readiness](shared-data-readiness.md)). The tested environment remains at `/tmp/dp-ready-py311`; at the 2026-12-29 follow-up, `/dev/nvidia*` was absent and `torch.cuda.is_available()` returned false. System Python 3.10.12 has PyTorch 1.8.0a0 and reports CUDA unavailable. Further GPU evaluation requires restoring driver access.
- Budget: no fixed time budget. Prioritize throughput while preserving CPU, memory and I/O capacity for the user's other work. Bounded preflights are authorized; no unrestricted full-training run, paid compute or new dataset download is authorized by this brief.
- Training recipe: paper Appendix C.1 reports 1 million nuPlan scenarios, 8 A100 GPUs, global batch 2048, 500 epochs, 5-epoch warmup and AdamW at 5e-4; local practical runner differs. Official simulator evaluation remains unverified.
- Evaluation: real-data open-loop diagnostics were measured, but official closed-loop metrics remain unmeasured.
- Notebook: local architecture definitions, fresh-process CPU execution, package loss/gradient parity, optimization and an inference walkthrough are tested. The user requested the final illustrations. Twelve editable figures cover the pipeline, conditioning, inference, evaluation and recovery. The repository and standalone editions use the same scientific content.
- Reviewer: existing pra cloud configuration uses Claude for own repositories, skips drafts and posts COMMENT reviews. GitHub enforces pull requests, the current GitHub Actions aggregate and conversation resolution on main. The project also checks the trusted review against the PR head.
- Delivery authorization: user-invoked skill authorizes merge of this paper project's PRs after all required gates pass, overriding the playbook's generic no-merge instruction.
