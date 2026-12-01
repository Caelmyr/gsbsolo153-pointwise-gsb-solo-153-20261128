"use strict";

/* Conditioning mounting bench: slip planning and four-origin affine back-check. */

const mounting = {
  spec: null,
  planReport: null,
  slips: [],
  marks: {before_origins: [], after_origins: [], before_radial_axis: [], after_radial_axis: []},
  mode: "before_origins",
  view: "before",
};

const mEl = id => document.getElementById(id);
const mMake = (tag, text, className) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
};
const mountingURL = (suffix = "") => "/api/workspaces/" + state.survey.id + "/mounting/" + suffix;
const slipURL = (id, suffix = "") => "/api/mounting/slips/" + id + (suffix ? "/" + suffix : "");

const DEFAULT_RULERS = [
  {label: "horizontal bench ruler", angle: 0, station: "bench", role: "horizontal"},
  {label: "side-photo locating ruler", angle: 60, station: "side-photo", role: "oblique"},
  {label: "projection alignment ruler", angle: 120, station: "projection", role: "oblique"},
];
const MODE_LIMITS = {before_origins: 4, after_origins: 4, before_radial_axis: 2, after_radial_axis: 2};
const MODE_VIEW = {before_origins: "before", before_radial_axis: "before", after_origins: "after", after_radial_axis: "after"};

function paintRulerEditor() {
  const container = mEl("mounting-rulers");
  container.replaceChildren();
  DEFAULT_RULERS.forEach((ruler, index) => {
    const row = mMake("div", undefined, "ruler-row");
    const label = mMake("input");
    label.value = ruler.label;
    label.dataset.rulerField = "label";
    label.dataset.rulerIndex = String(index);
    const angle = mMake("input");
    angle.type = "number";
    angle.step = "any";
    angle.min = "0";
    angle.max = "360";
    angle.value = String(ruler.angle);
    angle.dataset.rulerField = "angle";
    angle.dataset.rulerIndex = String(index);
    const station = mMake("input");
    station.value = ruler.station;
    station.dataset.rulerField = "station";
    station.dataset.rulerIndex = String(index);
    const role = mMake("span", ruler.role, "ruler-role");
    row.append(label, angle, station, role);
    container.append(row);
  });
}

function readPlanSpec() {
  const form = mEl("mounting-plan-form");
  const rulers = DEFAULT_RULERS.map((ruler, index) => {
    const inputs = form.querySelectorAll(`[data-ruler-index="${index}"]`);
    const values = {};
    inputs.forEach(input => { values[input.dataset.rulerField] = input.value; });
    return {
      label: values.label || ruler.label,
      angle: Number(values.angle),
      station: values.station || ruler.station,
      role: ruler.role,
    };
  });
  return {
    sample_reference: form.elements.sample_reference.value,
    radial_retention: Number(form.elements.radial_retention.value),
    tangential_retention: Number(form.elements.tangential_retention.value),
    minimum_retention: Number(form.elements.minimum_retention.value),
    rulers,
  };
}

function metricGrid(target, stats) {
  const grid = mMake("div", undefined, "metrics");
  for (const [name, value] of Object.entries(stats || {})) {
    if (value === null || typeof value === "object") continue;
    const cell = mMake("div", undefined, "metric");
    cell.append(mMake("strong", String(value)), mMake("small", name.replaceAll("_", " ")));
    grid.append(cell);
  }
  target.append(grid);
}

function renderPlanReport(report) {
  const target = mEl("mounting-plan-result");
  target.replaceChildren();
  const head = mMake("div", undefined, "mounting-summary " + (report.decision === "all-stations" ? "ok" : "warn"));
  head.append(mMake("strong", report.summary));
  target.append(head);
  metricGrid(target, {
    mounting_angle: report.mounting_angle,
    feasible_window: report.feasible_window.join(" – "),
    minimum_retention: report.minimum_retention,
    served_stations: report.served_stations.join(", "),
    blocked_stations: report.blocked_stations.join(", ") || "none",
  });
  const table = mMake("table");
  const header = mMake("tr");
  ["ruler", "station", "bench angle", "predicted retention", "margin", "minimum met", "signed"].forEach(text =>
    header.append(mMake("th", text))
  );
  table.append(header);
  for (const row of report.rulers) {
    const tr = mMake("tr");
    tr.append(
      mMake("td", row.label), mMake("td", row.station), mMake("td", String(row.bench_angle)),
      mMake("td", String(row.predicted_retention)), mMake("td", String(row.margin)),
      mMake("td", row.meets_minimum ? "yes" : "no"), mMake("td", row.signed_for_delivery ? "yes" : "no")
    );
    table.append(tr);
  }
  target.append(table);
}

async function planMount(save) {
  const spec = readPlanSpec();
  mounting.spec = spec;
  mEl("mounting-plan-notice").textContent = save ? "Saving mounting slip…" : "Planning mount…";
  try {
    if (save) {
      const data = await fetchJSON(mountingURL("slips"), json(spec));
      mounting.planReport = data.report;
      mEl("mounting-plan-notice").textContent = "Mounting slip saved. Reopen it from the slip list.";
      await loadMountingSlips();
      selectMountingSlip(data.id);
    } else {
      const data = await fetchJSON(mountingURL("plan"), json(spec));
      mounting.planReport = data.report;
      mEl("mounting-plan-notice").textContent = "Plan ready. Save finding to issue the slip.";
    }
    renderPlanReport(mounting.planReport);
  } catch (error) {
    mEl("mounting-plan-notice").textContent = error.message;
  }
}

async function loadMountingSlips() {
  if (!state.survey) return;
  const data = await fetchJSON(mountingURL("slips"));
  mounting.slips = data.slips;
  const select = mEl("mounting-slip-select");
  select.replaceChildren(...data.slips.map(slip => {
    const option = mMake("option", `${slip.report.mounting_angle}° · ${slip.report.served_stations.join(", ")} · ${slip.created_at.substring(0, 10)}`);
    option.value = slip.id;
    return option;
  }));
  const list = mEl("mounting-slip-list");
  list.replaceChildren(...data.slips.map(slip => {
    const button = mMake("button", `${slip.report.mounting_angle}° mount · ${slip.report.decision} · ${slip.created_at.substring(0, 10)}`);
    button.type = "button";
    button.addEventListener("click", () => selectMountingSlip(slip.id));
    return button;
  }));
}

async function selectMountingSlip(id) {
  if (!id) return;
  mEl("mounting-slip-select").value = id;
  const data = await fetchJSON(slipURL(id));
  mounting.planReport = data.slip.report;
  mounting.spec = data.slip.spec;
  renderPlanReport(data.slip.report);
  renderCheckHistory(data.checks);
}

function renderCheckHistory(checks) {
  const list = mEl("mounting-slip-list");
  const history = mMake("div", undefined, "check-history");
  if (!checks.length) {
    history.append(mMake("p", "No back-check recorded for this slip yet."));
  }
  for (const check of checks) {
    const row = mMake("div", undefined, "check-row " + check.status);
    row.append(
      mMake("strong", check.status),
      mMake("span", check.created_at),
      mMake("span", check.report.reason || "")
    );
    history.append(row);
  }
  const existing = list.querySelector(".check-history");
  if (existing) existing.replaceWith(history);
  else list.append(history);
}

function refreshCaptureChoices() {
  const fill = (selectId) => {
    const select = mEl(selectId);
    const previous = select.value;
    select.replaceChildren(mMake("option", "Choose a capture"), ...state.captures.map(capture => {
      const option = mMake("option", capture.measurement.name);
      option.value = capture.id;
      return option;
    }));
    select.value = previous;
  };
  fill("mounting-before-capture");
  fill("mounting-after-capture");
}

function chosenCapture(which) {
  const id = mEl(which === "before" ? "mounting-before-capture" : "mounting-after-capture").value;
  return state.captures.find(capture => capture.id === id) || null;
}

async function showMountingImage() {
  const capture = chosenCapture(mounting.view);
  const figure = mEl("mounting-figure");
  if (!capture) {
    figure.hidden = true;
    mEl("mounting-empty").hidden = false;
    return;
  }
  mEl("mounting-empty").hidden = true;
  figure.hidden = false;
  const response = await fetch(capURL(capture.id, "view.png") + "?" + new URLSearchParams({view: "original"}));
  if (!response.ok) throw new Error("The mounting photograph could not be displayed.");
  const image = mEl("mounting-image");
  const blob = await response.blob();
  if (image.dataset.blob) URL.revokeObjectURL(image.dataset.blob);
  image.dataset.blob = URL.createObjectURL(blob);
  image.src = image.dataset.blob;
}

function mountingPointer(event) {
  const capture = chosenCapture(mounting.view);
  const bounds = mEl("mounting-overlay").getBoundingClientRect();
  if (!capture || !bounds.width || !bounds.height) return null;
  const x = Math.max(0, Math.min(capture.width - 1, Math.floor((event.clientX - bounds.left) * capture.width / bounds.width)));
  const y = Math.max(0, Math.min(capture.height - 1, Math.floor((event.clientY - bounds.top) * capture.height / bounds.height)));
  return [x, y];
}

function drawMountingOverlay() {
  const capture = chosenCapture(mounting.view);
  const canvas = mEl("mounting-overlay");
  if (!capture) return;
  canvas.width = capture.width;
  canvas.height = capture.height;
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);
  const drawSet = (key, color, line) => {
    const points = mounting.marks[key];
    context.strokeStyle = color;
    context.fillStyle = color;
    context.lineWidth = Math.max(1, canvas.width / 450);
    if (line && points.length === 2) {
      context.beginPath();
      context.moveTo(points[0][0], points[0][1]);
      context.lineTo(points[1][0], points[1][1]);
      context.stroke();
    }
    points.forEach(([x, y], index) => {
      context.beginPath();
      context.arc(x, y, Math.max(2.5, canvas.width / 170), 0, 2 * Math.PI);
      context.fill();
      context.fillStyle = "#102126";
      context.font = `${Math.max(9, canvas.width / 42)}px sans-serif`;
      context.fillText(String(index + 1), x + 4, y - 4);
      context.fillStyle = color;
    });
  };
  if (mounting.view === "before") {
    drawSet("before_origins", "#f4d35e", false);
    drawSet("before_radial_axis", "#8ad1a8", true);
  } else {
    drawSet("after_origins", "#f4a259", false);
    drawSet("after_radial_axis", "#80b6e8", true);
  }
}

function setMountingMode(mode) {
  mounting.mode = mode;
  mounting.view = MODE_VIEW[mode];
  document.querySelectorAll(".marker-mode").forEach(button =>
    button.classList.toggle("active", button.dataset.mode === mode)
  );
  updateMarkStatus();
  showMountingImage().catch(err);
}

function updateMarkStatus() {
  const limits = MODE_LIMITS;
  const parts = Object.entries(limits).map(([key, limit]) => `${key}: ${mounting.marks[key].length}/${limit}`);
  mEl("mounting-mark-status").textContent = parts.join(" · ");
  drawMountingOverlay();
}

function pickMountingPoint(event) {
  const mark = mountingPointer(event);
  if (!mark) return;
  const key = mounting.mode;
  if (mounting.marks[key].length >= MODE_LIMITS[key]) {
    mEl("mounting-check-notice").textContent =
      `${key} already has ${MODE_LIMITS[key]} marks. Use "Clear current marks" before replacing them.`;
    return;
  }
  mounting.marks[key].push(mark);
  mEl("mounting-check-notice").textContent = "";
  updateMarkStatus();
}

function readCheckPayload() {
  const form = mEl("mounting-check-form");
  const advanced = mEl("mounting-advanced").value.trim();
  const payload = {
    before_capture_id: mEl("mounting-before-capture").value,
    after_capture_id: mEl("mounting-after-capture").value,
    orientation_tolerance_deg: Number(form.elements.orientation_tolerance_deg.value),
    point_tolerance_mm: Number(form.elements.point_tolerance_mm.value),
    check_origin: Number(form.elements.check_origin.value),
    ...mounting.marks,
  };
  if (advanced) Object.assign(payload, JSON.parse(advanced));
  return payload;
}

function renderCheckReport(report) {
  const target = mEl("mounting-check-result");
  target.replaceChildren();
  const banner = mMake("div", undefined, "mounting-summary " + (report.conforms ? "ok" : report.status === "incomplete" ? "warn" : "bad"));
  banner.append(mMake("strong", report.reason));
  target.append(banner);
  if (report.status === "incomplete") {
    target.append(mMake("p", "Missing: " + report.missing_evidence.join(", ")));
    return;
  }
  metricGrid(target, {
    status: report.status,
    held_out_origin: report.held_out_origin,
    held_out_residual_mm: report.held_out_residual_mm,
    point_tolerance_mm: report.point_tolerance_mm,
    shear_angle_deg: report.affine.shear_angle_deg,
    determinant: report.affine.determinant,
    planned_angle: report.orientation.planned_mounting_angle,
    measured_before: report.orientation.measured_before_angle,
    measured_after: report.orientation.measured_after_angle,
    slip_gap_deg: report.orientation.slip_gap_deg,
    repeat_gap_deg: report.orientation.repeat_gap_deg,
  });
  const table = mMake("table");
  const header = mMake("tr");
  ["ruler", "station", "angle", "signed", "measured retention", "minimum", "met"].forEach(text => header.append(mMake("th", text)));
  table.append(header);
  for (const row of report.rulers) {
    const tr = mMake("tr");
    tr.append(
      mMake("td", row.label), mMake("td", row.station), mMake("td", String(row.bench_angle)),
      mMake("td", row.signed_for_delivery ? "yes" : "no"), mMake("td", String(row.measured_retention)),
      mMake("td", String(row.minimum_retention)), mMake("td", row.meets_minimum ? "yes" : "no")
    );
    table.append(tr);
  }
  target.append(table);
}

async function runBackCheck(save) {
  const slipId = mEl("mounting-slip-select").value;
  if (!slipId) {
    mEl("mounting-check-notice").textContent = "Save or choose a mounting slip first.";
    return;
  }
  let payload;
  try {
    payload = readCheckPayload();
  } catch (error) {
    mEl("mounting-check-notice").textContent = error.message;
    return;
  }
  mEl("mounting-check-notice").textContent = save ? "Verifying…" : "Previewing back-check…";
  try {
    const endpoint = slipURL(slipId, save ? "check" : "check/preview");
    const data = save ? await fetchJSON(endpoint, json(payload)) : await fetchJSON(endpoint, json(payload));
    renderCheckReport(data.report || data.check?.report);
    mEl("mounting-check-notice").textContent = save
      ? (data.check?.status === "verified" ? "Back-check verified and saved." : "Non-conformity recorded; choose another return photo and recompute.")
      : "Preview complete.";
    if (save) {
      await loadMountingSlips();
      await selectMountingSlip(slipId);
    }
  } catch (error) {
    mEl("mounting-check-notice").textContent = error.message;
  }
}

function initMounting() {
  paintRulerEditor();
  mEl("mounting-preview").addEventListener("click", () => planMount(false).catch(err));
  mEl("mounting-save").addEventListener("click", () => planMount(true).catch(err));
  mEl("mounting-check-preview").addEventListener("click", () => runBackCheck(false).catch(err));
  mEl("mounting-check-save").addEventListener("click", () => runBackCheck(true).catch(err));
  mEl("mounting-clear-marks").addEventListener("click", () => {
    mounting.marks[mounting.mode] = [];
    updateMarkStatus();
  });
  document.querySelectorAll(".marker-mode").forEach(button =>
    button.addEventListener("click", () => setMountingMode(button.dataset.mode))
  );
  mEl("mounting-before-capture").addEventListener("change", () => {
    mounting.view = "before";
    if (MODE_VIEW[mounting.mode] !== "before") setMountingMode("before_origins");
    else showMountingImage().catch(err);
  });
  mEl("mounting-after-capture").addEventListener("change", () => {
    mounting.view = "after";
    if (MODE_VIEW[mounting.mode] !== "after") setMountingMode("after_origins");
    else showMountingImage().catch(err);
  });
  mEl("mounting-slip-select").addEventListener("change", event => selectMountingSlip(event.target.value).catch(err));
  mEl("mounting-overlay").addEventListener("click", pickMountingPoint);
  mEl("mounting-image").addEventListener("load", drawMountingOverlay);
  setMountingMode("before_origins");
}

document.addEventListener("DOMContentLoaded", initMounting);
