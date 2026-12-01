# SkillGraph status

**1 December 2026 · Synthetic lab and experiment runner**

| Area | Verified state |
| --- | --- |
| Experiment | Seed 42 generated 5,768 responses for 240 simulated learners. The default 70/15/15 learner split placed 871 responses from 36 learners in the test cohort. Five CPU models produced a probability for every test event. |
| Reproducibility | The lockfile fixes dependencies, including the optional CPU recurrent model. Local checks covered causal prediction, learner resets, multi-skill deduplication, unknowns, masked sequence padding, evaluation, and report privacy. |
| Browser | Eight Chromium tests exercise the replay, keyboard activation, four mobile and tablet widths, recovery from a missing report, synthetic-only display, and a 100 KiB payload budget. The five page assets total about 54 KiB before compression. |
| Delivery | The lab is live on GitHub Pages. GitHub Actions verified Linux, Windows, the recurrent-model smoke, and Chromium before deploying. [Live lab](https://ompatelz.github.io/SkillGraph/) · [First production run](https://github.com/ompatelz/SkillGraph/actions/runs/46669527499) |
| Research | Both official EdNet archives were hashed, and the offline audit parsed 1,258,911 rows from the predeclared subset of 10,000 learners. The [dataset card](DATASET_CARD.md) records counts and remaining timing limitations. |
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

Adding `--calibrate` fitted sigmoid maps on 290 responses from 12 validation learners. On the same synthetic test set calibrated log loss increased for all five models in this run. History logistic moved from 0.6436 to 0.6440 and the recurrent model from 0.6648 to 0.6860. This check illustrates why probability calibration should be tested on a separate cohort before adopting it.

## Real-data gates

1. Establish when earlier bundle responses became available. KT1 lacks explicit final submission events. Evaluate an EdNet KT2 protocol based on recorded bundle entry and submission times.
2. Implement and verify group-aware replay. Changing any response in the active group must leave all of its predictions unchanged.
3. Complete the planned training and separate calibration protocol before scoring the frozen real-data test cohort. Report uncertainty and observed limitations with the corresponding aggregate artifacts.
