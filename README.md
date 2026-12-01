# SkillGraph

SkillGraph estimates the chance of a correct answer on the next exercise from the item and the learner's prior responses. It includes a Python experiment runner and an interactive lab that replays simulated algebra practice one response at a time.

[Open the live lab](https://ompatelz.github.io/SkillGraph/) · [Read the evaluation protocol](docs/PROTOCOL.md) · [See verified project status](docs/PROJECT_STATUS.md)

## Run the lab

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and use Python 3.12. The default run uses CPU and generates its own data.

```sh
uv sync --locked
uv run --locked skillgraph demo --output web/report.json
uv run --locked python -m http.server 41373 --bind 127.0.0.1 --directory web
```

Open `http://127.0.0.1:41373`. Inspect a step's predictions and reveal the simulated outcome. The exercise panel shows its skill tags. Evaluation compares models on the same held-out learner events and plots predicted versus observed rates.

To include the compact CPU recurrent model, generate the report with:

```sh
uv sync --locked --extra recurrent
uv run --locked --extra recurrent skillgraph demo --recurrent --output web/report.json
```

## How it works

1. **Reconstruct attempts.** Multiple tags for an exercise become one event. Contradictory copies and ambiguous order are rejected.
2. **Split learners.** A seeded 70/15/15 split keeps entire learner histories in one partition. It estimates generalization to unseen learners from the same source.
3. **Predict, then observe.** Every model receives the same target events. The target's response becomes available only after its prediction and can inform future steps for that learner.
4. **Evaluate probabilities.** Log loss penalizes confident errors. The report also includes Brier score, ROC-AUC, learner-weighted averages, reliability bins, history-length slices, and paired learner-bootstrap intervals against the item prior.

| Model | Evidence it uses |
| --- | --- |
| Global prior | Training prevalence with a weak prior |
| Item prior | Training item frequency, shrunk toward the global prior |
| History logistic | Target item and prior correct and incorrect counts for the learner and target skills |
| Bayesian knowledge tracing | A fitted shared parameter set, with separate state for each learner and skill |
| Deep knowledge tracing | A compact LSTM that reads preceding interactions and scores against the target skill tags |

The probability concerns one upcoming answer. See the [model card](docs/MODEL_CARD.md) for assumptions and intended use.

## Evaluate a local dataset

The canonical CSV header is `learner_id,event_id,item_id,skill_id,order,correct`. Use one row per skill, or an empty skill field for an untagged attempt. Repeat the same event ID to attach multiple skills. Use a strict within-learner integer order and `0` or `1` for correctness.

```sh
uv run --locked skillgraph evaluate data/events.csv --output runs/validation.json
```

Local evaluation defaults to validation and produces aggregate metrics only. Review the [dataset card](docs/DATASET_CARD.md) and freeze the protocol before evaluating an external held-out test cohort. Keep source data and outputs in the ignored `data/` and `runs/` directories.

For a synthetic example of probability calibration, add `--calibrate` to the demo command. It fits a sigmoid on a reserved third of validation learners and reports raw and calibrated metrics on the same synthetic test cohort.

The corrected ASSISTments adapter accepts `--format assistments` and includes aggregate input counts in the report. Use it with an authorized local copy after checking the applicable terms. The [proposed EdNet study](docs/PROTOCOL.md) requires bundle-aware replay and its own data and evaluation gates.

To reproduce the EdNet data audit using both official archives in local storage, run:

```sh
uv run --locked python -m skillgraph.ednet_audit --interactions data/ednet-kt1.zip --contents data/ednet-contents.zip --limit 10000 --output runs/ednet-audit.json
```

The audit reads ZIP members in place and writes aggregate counts and checksums. For the results and the boundary between presentation order and response availability, see the [dataset card](docs/DATASET_CARD.md).

## Verify changes

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest
uv build --no-sources
```

Browser tests use Node.js 24 and Chromium. Generate `web/report.json` before running them.

```sh
npm ci
npx playwright install chromium
npm test
```

GitHub Actions runs Python checks on Linux and Windows, trains the optional recurrent model on Linux, and checks the generated lab in Chromium. The workflow archives the lab for every successful run. The main-branch deployment job publishes only the synthetic lab after the checks pass, using the repository's GitHub Actions Pages source.
