# SkillGraph status

**1 December 2026 · Synthetic lab and experiment runner**

| Area | Verified state |
| --- | --- |
| Experiment | Seed 42 generated 5,768 responses for 240 simulated learners. The default 70/15/15 learner split placed 871 responses from 36 learners in the test cohort. Five CPU models produced a probability for every test event. |
| Reproducibility | The lockfile fixes dependencies, including the optional CPU recurrent model. Local checks covered causal prediction, learner resets, multi-skill deduplication, unknowns, masked sequence padding, evaluation, and report privacy. |
| Browser | Eight Chromium tests exercise the replay, keyboard activation, four mobile and tablet widths, recovery from a missing report, synthetic-only display, and a 100 KiB payload budget. The five page assets total about 54 KiB before compression. |
| Research | EdNet KT1 is the provisional study dataset. The [data card](DATASET_CARD.md) records official release evidence, the companion metadata hash, and initial interaction audits. The [protocol](PROTOCOL.md) specifies the planned bundle-aware study. |
| ASSISTments | The corrected file is technically accessible and the adapter passed tests on authored examples. E-TRIALS lists written-agreement conditions. Further use awaits clarification for that release. |

## Synthetic results

| Model | Log loss | Brier | ROC-AUC |
| --- | ---: | ---: | ---: |
| Global prior | 0.6833 | 0.2451 | 0.5000 |
| Item prior | 0.6717 | 0.2394 | 0.5993 |
| History logistic | 0.6436 | 0.2263 | 0.6565 |
| Bayesian knowledge tracing | 0.6573 | 0.2328 | 0.6296 |
| Deep knowledge tracing | 0.6648 | 0.2358 | 0.6168 |

Reproduce with `uv run --locked --extra recurrent skillgraph demo --recurrent --output runs/synthetic.json`. These scores describe the synthetic generator and the fixed seed, with local CPU Torch 2.15.0. Real-student performance and educational impact require separate evidence.

## Real-data gates

1. Validate the local EdNet KT1 archive against its reported release size, freeze the complete digests, and reproduce the audit on the predeclared learner subset. Keep learner IDs and per-event data local.
2. Establish when earlier bundle responses became available. Implement group-aware replay and test that changing any response in the active group leaves all of its predictions unchanged.
3. Complete the planned training and separate calibration protocol before touching the frozen real-data test cohort. Report uncertainty and observed limitations with the corresponding aggregate artifacts.
