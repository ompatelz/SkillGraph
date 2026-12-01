"use strict";

const byId = (id) => document.getElementById(id);
const splitNames = { train: "Train", validation: "Validation", test: "Test" };
const integerFormat = new Intl.NumberFormat("en");
const probabilityFormat = new Intl.NumberFormat("en", {
  style: "percent",
  maximumFractionDigits: 1,
});

let report;
let currentStep = 0;
let responseShown = false;

function isRecord(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function isLabel(value) {
  return typeof value === "string" && value.trim().length > 0;
}

function isCount(value) {
  return Number.isSafeInteger(value) && value >= 0;
}

function isLoss(value) {
  return Number.isFinite(value) && value >= 0;
}

function isProbability(value) {
  return Number.isFinite(value) && value >= 0 && value <= 1;
}

function calibrationBins(model) {
  const bins = Array.isArray(model.calibration) ? model.calibration : [];
  return bins.filter((bin) => isRecord(bin)
    && isCount(bin.events) && bin.events > 0
    && isProbability(bin.mean_prediction) && isProbability(bin.observed_rate));
}

function isModel(model) {
  return isRecord(model)
    && isLabel(model.id)
    && isLabel(model.label)
    && isRecord(model.metrics)
    && isLoss(model.metrics.log_loss)
    && isProbability(model.metrics.brier)
    && (model.metrics.roc_auc === null || isProbability(model.metrics.roc_auc))
    && Array.isArray(model.slices)
    && model.slices.every((slice) => isRecord(slice)
      && isLabel(slice.label)
      && isCount(slice.events)
      && (slice.log_loss === null || isLoss(slice.log_loss)));
}

function isEvent(event) {
  return isRecord(event)
    && isLabel(event.item_id)
    && (event.item_label == null || isLabel(event.item_label))
    && (event.prompt == null || isLabel(event.prompt))
    && Array.isArray(event.skill_ids)
    && event.skill_ids.every(isLabel)
    && (event.correct === 0 || event.correct === 1)
    && isRecord(event.probabilities)
    && Object.values(event.probabilities).every(isProbability);
}

function isSyntheticReport(data) {
  return isRecord(data)
    && data.dataset === "synthetic"
    && Number.isFinite(data.seed)
    && isRecord(data.counts)
    && Object.keys(splitNames).every((split) => {
      const counts = data.counts[split];
      return isRecord(counts) && isCount(counts.learners) && isCount(counts.events);
    })
    && Array.isArray(data.models)
    && data.models.every(isModel)
    && new Set(data.models.map((model) => model.id)).size === data.models.length
    && Array.isArray(data.replay)
    && data.replay.every(isEvent);
}

function node(tag, content, className) {
  const element = document.createElement(tag);
  if (content !== undefined) element.textContent = content;
  if (className) element.className = className;
  return element;
}

function displayName(id) {
  const words = id.trim().replace(/[_-]+/g, " ").replace(/\s+/g, " ").trim();
  return words ? words[0].toUpperCase() + words.slice(1) : id;
}

function formatMetric(value) {
  return value === null ? "—" : value.toFixed(4);
}

function countLabel(count, singular) {
  const label = count === 1 ? singular : singular + "s";
  const line = node("span");
  line.append(node("strong", integerFormat.format(count)), " " + label);
  return line;
}

function showReportState(message, canRetry = false) {
  byId("report-state").hidden = false;
  byId("report-message").textContent = message;
  byId("retry").hidden = !canRetry;
}

function showReportError(message) {
  showReportState(message, true);
  const evaluationMessage = byId("evaluation-message");
  evaluationMessage.textContent = "Evaluation will appear when the synthetic report loads.";
  evaluationMessage.hidden = false;
}

async function loadReport() {
  showReportState("Loading the synthetic report…");
  byId("evaluation-message").hidden = true;

  let data;
  try {
    const response = await fetch("./report.json", { cache: "no-cache" });
    if (response.status === 404) {
      showReportError("No report found. Follow the project README to generate web/report.json, then retry.");
      return;
    }
    if (!response.ok) throw new Error("The report request failed");
    data = await response.json();
  } catch (error) {
    let message = "The report could not load. Serve web/ over HTTP and check that report.json is available, then retry.";
    if (error instanceof SyntaxError) {
      message = "The report contains invalid JSON. Regenerate web/report.json, then retry.";
    }
    showReportError(message);
    return;
  }

  if (!isSyntheticReport(data)) {
    showReportError("The report has an unsupported format. Regenerate the synthetic report, then retry.");
    return;
  }

  report = data;
  byId("run-seed").textContent = String(report.seed);
  byId("run-length").textContent = integerFormat.format(report.replay.length);
  byId("run-meta").hidden = false;
  renderEvaluation();

  if (report.replay.length === 0) {
    showReportState("This report contains no replay events.");
    return;
  }

  const step = Number(new URL(location.href).searchParams.get("event"));
  currentStep = Number.isSafeInteger(step) && step > 0 && step <= report.replay.length
    ? step - 1
    : 0;
  responseShown = false;
  const range = byId("step-range");
  range.max = report.replay.length;
  range.disabled = report.replay.length === 1;
  renderStep();
  byId("report-state").hidden = true;
  byId("step-count").hidden = false;
  byId("replay-content").hidden = false;
}

function renderPredictions(probabilities) {
  const rows = report.models.map((model) => {
    const row = node("li");
    const track = node("span", undefined, "prediction-track");
    track.setAttribute("aria-hidden", "true");
    const probability = Object.hasOwn(probabilities, model.id) ? probabilities[model.id] : null;
    const amount = node("span", undefined, "prediction-value");
    if (probability !== null) {
      const fill = node("span", undefined, "prediction-fill");
      fill.style.width = probability * 100 + "%";
      track.append(fill);
      amount.textContent = probabilityFormat.format(probability);
    } else {
      const dash = node("span", "—");
      dash.setAttribute("aria-hidden", "true");
      amount.append(dash, node("span", "Unavailable", "sr-only"));
    }
    row.append(node("span", model.label, "prediction-name"), track, amount);
    return row;
  });
  byId("predictions").replaceChildren(...rows);
  byId("predictions").hidden = rows.length === 0;
  byId("no-predictions").hidden = rows.length > 0;
  byId("probability-scale").hidden = rows.length === 0;
}

function renderResponse() {
  const status = byId("response-status");
  const reveal = byId("reveal");
  reveal.setAttribute("aria-expanded", String(responseShown));
  byId("reveal-label").textContent = responseShown ? "Hide response" : "Reveal response";

  if (!responseShown) {
    delete status.dataset.result;
    status.textContent = "Hidden for this event.";
    return;
  }

  const correct = report.replay[currentStep].correct === 1;
  status.dataset.result = correct ? "correct" : "incorrect";
  status.textContent = correct ? "Correct" : "Incorrect";
}

function renderStep(announcement) {
  const event = report.replay[currentStep];
  const eventNumber = currentStep + 1;
  const total = report.replay.length;
  const range = byId("step-range");
  const position = total > 1 ? (currentStep / (total - 1)) * 100 : 0;
  const count = "Event " + integerFormat.format(eventNumber) + " of " + integerFormat.format(total);
  const itemName = event.item_label ?? displayName(event.item_id);

  range.value = eventNumber;
  range.style.setProperty("--position", position + "%");
  range.setAttribute("aria-valuetext", count);
  byId("step-count").textContent = count;
  byId("previous").setAttribute("aria-disabled", String(currentStep === 0));
  byId("next").setAttribute("aria-disabled", String(eventNumber === total));
  byId("item-name").textContent = itemName;
  byId("item-prompt").textContent = event.prompt ?? "";
  byId("item-prompt").hidden = !event.prompt;

  const skills = event.skill_ids.map((skill) => {
    const tag = node("li");
    tag.append(node("span", displayName(skill)));
    return tag;
  });
  byId("skill-tags").replaceChildren(...skills);
  byId("no-skills").hidden = skills.length > 0;
  renderPredictions(event.probabilities);
  renderResponse();

  if (announcement) {
    const detail = itemName + ".";
    byId("step-announcement").textContent = announcement === "range" ? detail : count + ". " + detail;
  }
}

function goToStep(index, announcement) {
  if (index === currentStep || index < 0 || index >= report.replay.length) return;
  currentStep = index;
  responseShown = false;
  renderStep(announcement);
  const url = new URL(location.href);
  if (index === 0) url.searchParams.delete("event");
  else url.searchParams.set("event", index + 1);
  history.replaceState(history.state, "", url);
}

function modelRow(model) {
  const row = node("tr");
  const label = node("th", model.label);
  label.scope = "row";
  row.append(label);
  for (const metric of ["log_loss", "brier", "roc_auc"]) {
    row.append(node("td", formatMetric(model.metrics[metric])));
  }
  return row;
}

function renderSlices() {
  const model = report.models.find((entry) => entry.id === byId("slice-model").value);
  byId("slice-caption").textContent = model.label + " test metrics by slice";
  const rows = model.slices.map((slice) => {
    const row = node("tr");
    const label = node("th", slice.label);
    label.scope = "row";
    row.append(label, node("td", integerFormat.format(slice.events)), node("td", formatMetric(slice.log_loss)));
    return row;
  });
  byId("slices-body").replaceChildren(...rows);
}

function renderCalibration(models) {
  const model = models.get(byId("calibration-model").value);
  const bins = calibrationBins(model);
  const largestBin = Math.max(...bins.map((bin) => bin.events));
  const points = bins.map((bin) => {
    const point = node("span", undefined, "calibration-point");
    point.style.setProperty("--x", bin.mean_prediction * 100 + "%");
    point.style.setProperty("--y", bin.observed_rate * 100 + "%");
    point.style.setProperty("--size", 6 + 13 * Math.sqrt(bin.events / largestBin) + "px");
    return point;
  });
  const rows = bins.map((bin) => {
    const row = node("tr");
    row.append(
      node("td", probabilityFormat.format(bin.mean_prediction)),
      node("td", probabilityFormat.format(bin.observed_rate)),
      node("td", integerFormat.format(bin.events)),
    );
    return row;
  });
  byId("calibration-points").replaceChildren(...points);
  byId("calibration-bins").replaceChildren(...rows);
  byId("calibration-caption").textContent = model.label + " calibration bins";
}

function renderEvaluation() {
  const counts = Object.entries(splitNames).map(([key, label]) => {
    const { learners, events } = report.counts[key];
    const group = node("div");
    const description = node("dd");
    description.append(countLabel(learners, "learner"), " ", countLabel(events, "event"));
    group.append(node("dt", label), description);
    return group;
  });
  byId("split-counts").replaceChildren(...counts);
  byId("evaluation-content").hidden = false;

  if (report.models.length === 0) {
    const message = byId("evaluation-message");
    message.textContent = "This report contains no model metrics.";
    message.hidden = false;
    return;
  }

  byId("metrics-body").replaceChildren(...report.models.map(modelRow));
  byId("model-evaluation").hidden = false;

  const options = report.models.filter((model) => model.slices.length > 0).map((model) => {
    const option = node("option", model.label);
    option.value = model.id;
    return option;
  });
  if (options.length > 0) {
    byId("slice-model").replaceChildren(...options);
    renderSlices();
    byId("slice-details").hidden = false;
  }

  const modelsWithBins = new Map(report.models
    .filter((model) => calibrationBins(model).length > 0)
    .map((model) => [model.id, model]));
  if (modelsWithBins.size > 0) {
    const select = byId("calibration-model");
    select.replaceChildren(...Array.from(modelsWithBins.values(), (model) => {
      const option = node("option", model.label);
      option.value = model.id;
      return option;
    }));
    if (modelsWithBins.has("history")) select.value = "history";
    select.onchange = () => renderCalibration(modelsWithBins);
    renderCalibration(modelsWithBins);
    byId("calibration-panel").hidden = false;
  }
}

byId("previous").addEventListener("click", () => goToStep(currentStep - 1, "button"));
byId("next").addEventListener("click", () => goToStep(currentStep + 1, "button"));
byId("step-range").addEventListener("input", (event) => goToStep(event.target.valueAsNumber - 1, "range"));
byId("reveal").addEventListener("click", () => {
  responseShown = !responseShown;
  renderResponse();
});
byId("slice-model").addEventListener("change", renderSlices);
byId("retry").addEventListener("click", () => {
  byId("replay-title").focus();
  loadReport();
});

loadReport();
