# SkillGraph status

**Last verified 1 December 2026 · Phase 0 source audit and preregistration.**

| Area | Verified state |
| --- | --- |
| Research specification | The [protocol](PROTOCOL.md) records the learner-disjoint split, prediction-time contract, shared event cohort, selection and evaluation rules. It precedes model fitting and final test access. |
| EdNet | Official Riiid README, primary paper and license checked. Both official payloads were reachable. A 256 KiB KT1 ZIP prefix yielded three interaction headers and 373 rows for bounded, aggregate diagnostics. The full Contents ZIP was read in memory and hashed. See the [dataset card](DATASET_CARD.md) for exact sources, hashes and limitations. |
| ASSISTments | Official original and corrected-collapsed listings and the E-TRIALS catalog and terms checked. A transient 256 KiB check confirmed the corrected file's first 1,472 complete rows and schema. The written-agreement procedure for further use remains open. |
| Local runtime | Windows `uv 0.12.7` resolved and ran CPython `3.12.9` with `uv run --no-project --offline --python 3.12 python --version`. The bounded probes used this interpreter and standard-library tools. Project dependency locking and CI are outside the scope of this audit. |
| Experiments and Pages | This audit produced no benchmark runs, model fits, metrics, or Pages deployment. Public Pages is reserved for synthetic data and artifacts. |

## Next gates

1. **Synthetic implementation and validation · planned.** Use Python 3.12 with `uv` and a committed dependency lock when the project runtime exists. Verify deterministic learner splits, canonical event reconstruction, tie-group replay, prediction invariance under current/future label changes, training-only fit, shared evaluation keys and hand-checked metrics in a synthetic CPU run. Cite the actual local and CI runs here when available.
2. **EdNet release freeze · pending.** Acquire the complete official KT1 archive into ignored local storage, pin its digest against acquisition metadata and pair it with the verified Contents file. Verify member identities, response joins, duplicate keys, invalid values, tag coverage, bundle order and when previous-group outcomes become observable. Freeze the local learner manifest and report aggregate attrition. If the order gate fails, continue synthetic work and amend the real-data source or estimand before any held-out evaluation.
3. **Real-data comparison · planned.** Validate the prevalence, item and causal history baselines first. Add BKT and a small DKT-style model where the cohort and timing semantics support them. Run validation-only calibration and paired learner bootstrap under the protocol, then report the frozen test comparison with denominators and limitations.
4. **ASSISTments fallback or external robustness · conditional.** Clarify the exact written-agreement procedure and permissions for aggregate publication, then verify corrected-file identity, duplicate and ordering semantics before adopting that release. A dataset switch changes the population and response target and requires a dated protocol amendment.

Questions still open are the full KT1 archive hash, episode completion and cross-group label availability, whole-release attrition and duplicate handling coverage, and the exact use terms for the ASSISTments corrected file. There is no confirmed professor involvement, institutional approval, or live learner study.
