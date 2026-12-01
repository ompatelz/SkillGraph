# Model card

## Intended use

SkillGraph is an educational ML research and software demonstration. It estimates the likelihood of a correct response to a specified next exercise, conditional on prior observed responses. The hosted lab uses simulated responses. The probability describes an item and a modeled history. The results provide no evidence about learning gains or the effectiveness of an adaptive policy.

## Models

- **Global prior.** Add one success and one failure to the training totals.
- **Item prior.** Add 20 pseudo-observations at the global rate to each observed item. Fall back to the global rate for unknown items.
- **History logistic.** A sparse training-only item vocabulary, total prior correct and incorrect counts, and the means of the corresponding per-tag log counts. Counts are transformed with `log1p`, aggregated into one feature row per event, and updated after the prediction point. Unknown items have no fitted item indicator. An untagged item still uses learner-wide history. L2 regularization uses fixed `C=1`.
- **Bayesian knowledge tracing.** Four probability parameters (initial state, learning transition, guess and slip) are shared across training skills to reduce variance. Fit bounded parameters on training event log loss. Average the tag-level emissions for a multi-tag item and update each known tag after observing the response. This treats the shared outcome as evidence for each tagged skill, a simplified modeling assumption. Unknown and missing tags use the fitted initial emission. The latent state is model-derived.
- **Deep knowledge tracing.** An optional, small unidirectional LSTM trained on CPU. Each event consumes prior responses and the target's tags, with an empty prior at the first step. The vocabulary and weights come from training learners. The output is one probability per original event. See `src/skillgraph/dkt.py` for the fixed architecture and training budget.

## Evaluation and limitations

Held-out learner histories start empty. Earlier responses may update the history only after they occur. Fitted parameters stay fixed. Log loss uses probability clipping at 1e-7, and AUC is unavailable when only one label occurs. Reliability bins describe raw probability calibration. Paired bootstrap intervals resample complete learners and describe the tested cohort under the stated split. They do not account for training seed variation or calendar-time shift.

Synthetic results test the implementation. The source generator encodes artificial item difficulty and practice effects. Observational datasets reflect the source tutoring system's item selection, exposure, tutoring, and stopping rules. A skill tag describes a dataset mapping. Any future claim about effectiveness would require a separate prospective evaluation.
