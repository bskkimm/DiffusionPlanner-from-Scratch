# Shared nuPlan preparation and training preflight

**Status: not ready for full training.** The executable bridge and pilots below do not yet establish complete-data preparation, representative learning, or a paper reproduction. Do not interpret a short downward loss trend as a guarantee of full-run convergence.

## Data path and boundaries

The shared compact archive stores nuPlan tables and 5 Hz anchor indices. `scripts/prepare_compact_pilot.py` restores one verified log temporarily and invokes the separately installed, clean official Diffusion Planner preprocessing checkout at commit `a3a621f0b724c5fa6447f7a2fbaf9e0387bd35df`. This is an external dependency; this repository does not contain upstream preprocessing. The adapter writes model-specific NPZ files with the released configuration's shapes. The current selection spreads a bounded number of anchors across the interior of each log; this is a practical sampling recipe, not the official scenario distribution.

`scripts/prepare_compact_pool.py` checks source receipts against the nuPlan SDK's train/validation log splitter, verifies archive identity, isolates per-log staging, hashes each published sample and extraction report, holds an exclusive job lock, and refuses a changed preparation recipe on resume. It hashes the map files, relevant shared reader and SDK sources, records package versions, and checks a free-space reserve before each log. Failed scenes and logs are recorded and must stay within configured fraction limits. Both ordered JSON manifests and `DATASET_READY.json` are written only after both requested sample counts are reached. A resumed published job verifies its existing manifests and shard hashes instead of silently changing its selection. The marker means **the requested dataset job** reached its counts; it does not certify training readiness or representativeness. A free-space check cannot reserve space against other processes or guarantee that an individual temporary database fits. Inspect failures and sampling coverage before using a cache.

The local environment used for this evidence was Python 3.11.15, PyTorch 2.9.1+cu130 and an RTX 4090. It additionally requires the external shared-data reader, PyArrow, nuPlan SDK and its dependencies, maps, and the pinned official checkout. This existing environment is not a GPU dependency lock and must be validated again after changes. The official checkout is imported only in the isolated preparation process to avoid collision with this repository's package name.

For a bounded preparation test, supply the external paths and keep output on a filesystem with enough temporary and final space:

```bash
export PYTHONPATH=/path/to/PlanTF_from_Scratch:/path/to/nuplan-devkit
python scripts/prepare_compact_pool.py --pool /path/to/full_compact \
  --maps /path/to/maps --upstream /path/to/Diffusion-Planner \
  --splitter /path/to/nuplan-devkit/nuplan/planning/script/config/common/splitter/nuplan.yaml \
  --output data/compact-pilot --train-goal 4 --validation-goal 4 --per-log 8 --reserve-gib 30
```

Use a new output directory for a new recipe. Repeating the same command checks already published manifests and files. Do not train from a job without `DATASET_READY.json`; inspect `failures/` and per-shard `pilot-report.json` even when it exists. The readiness marker is not a substitute for the training checks below.

## Measured bounded checks

- The archive contained 4,081 train and 10 validation log receipts matching the supplied SDK split. A pilot coordinator prepared and revalidated 4 train and 4 validation examples and their manifests, then a GPU epoch loaded them successfully. A separate capacity pilot prepared 93 valid examples from 100 selected train anchors and 92 from 100 validation anchors; its requested published manifests contained 70 and 4 respectively. These are bounded tests, not a full-pool yield estimate.
- A separate single-log extraction selected 400 anchors, of which the SDK returned 375; all 375 extracted without scene errors. The measured wall time was 91.34 seconds and peak RSS about 1.11 GiB. This is one log on a warm system, not a full-pool throughput or disk guarantee. The 25 SDK-excluded anchors are different from feature-extraction failures.
- On two scenes from one log, every stored upstream feature matched exactly when generated from the original source database versus the restored compact archive. Both paths use the same upstream feature extractor; this tests compact restoration, not independent preprocessing or released-checkpoint parity.
- Three-city pilots used 41 train scenes and 42 validation scenes from separate logs. In ten FP32 epochs at batch 4 and learning rate 1e-4, seed 42 had train loss 5.083873 → 3.743400 and validation loss 4.560432 → 3.455922; seed 123 had train loss 5.094805 → 3.781680 and validation loss 4.570446 → 3.591008. Validation diffusion draws vary by epoch, and the small set and short runs cannot establish a reliable seed ranking or long-term behavior. No real closed-loop score was measured.
- A larger pilot combined four distinct train logs and four distinct validation logs (134 scenes each). Over 20 FP32 epochs at batch 8 and learning rate 1e-4, seed 42 had train loss 5.167146 → 2.401891 and validation loss 3.766149 → 2.388413; seed 123 had train loss 5.167593 → 2.231393 and validation loss 3.773898 → 2.649887. This remains a small, nonrepresentative sample; comparisons do not guarantee convergence and do not justify tuning on validation indefinitely.
- On a separate 21-train/22-validation scene pilot, a six-epoch seed-42 GPU run resumed after epoch five matched the uninterrupted run's model and EMA tensors exactly. This is limited to that tested setup, not all devices or worker configurations.
- Warm-cache end-to-end FP32 benchmarks on 41 train examples reported approximately 146, 241, 353, and 390 samples/s at batch sizes 4, 8, 16, and 32, with peak allocated GPU memory 0.53, 0.95, 1.79, and 3.16 GiB respectively. These include short final batches and do not establish throughput on the full cache, a different effective batch, or a faithful paper recipe.
- A longer correctness-gated batch-4 tuning pass retained the FP32 baseline: fused AdamW and BF16 failed its comparison, while a half microbatch was correct but slower and pinned memory did not pass the speed threshold. A shorter pass had selected fused AdamW; do not use that earlier selection. At effective batch 32, the half-microbatch candidate was correct but slower. These controlled probes have documented limitations and do not prove universal batch-partition equivalence.
- The 83 pilot NPZ files averaged about 156,744 bytes each. A million files at that size alone would occupy roughly 146 GiB, before filesystem overhead, validation, checkpoints, database restoration and reserve. This is a size extrapolation from a small sample, not a storage guarantee.

The raw reports and temporary pilot files are currently under `/tmp/dp-*`; they are local diagnostic artifacts and are not part of the repository. Record fresh artifacts in durable storage for any real run.

## Remaining gates

1. Review the extraction and skipped-log behavior; audit substantially more scenes and compare restored versus original logs across cities, including route, traffic lights, masks, agent ordering and target timing. Verify each required dependency and provenance record.
2. Choose and document the actual full-run dataset size, sampling policy and practical versus paper-faithful recipe. Prepare its complete train/validation manifests with sufficient durable space and inspect failed and excluded logs; a partial job is not a full training dataset.
3. Establish a reproducible GPU environment, then benchmark loader, step and end-to-end throughput on representative prepared data. Confirm numerical behavior, augmentation, logging, validation and checkpoint recovery for the exact proposed configuration. A batch-size throughput comparison changes the effective optimization batch unless accumulation is adjusted.
4. Use multiple seeds and a longer pilot on disjoint, representative logs, with consistent validation protocol and checkpoints. Select settings without treating seed shopping or validation loss as a guarantee. Estimate runtime with measured validation and checkpoint overhead, and arrange monitoring and recovery.
5. Official nuPlan closed-loop evaluation, released-checkpoint parity, full paper-scale scheduler and multi-GPU fidelity remain separate unresolved gates. The current practical trainer must not be described as reproducing the paper's result.
