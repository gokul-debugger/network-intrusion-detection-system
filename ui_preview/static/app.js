"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const colors = {
  normal: "#64a58c",
  dos: "#cc7b70",
  probe: "#6e91ab",
  r2l: "#c7a45a",
  u2r: "#9a87a5",
};
const state = {
  meta: null,
  rows: [],
  referenceRows: [],
  threshold: 0,
  sourceMode: "reference",
  batchSource: "reference",
  batchName: "Reference sample",
  selected: null,
  page: 0,
  pageSize: 8,
  sort: false,
  detailTab: "summary",
  view: "connections",
  revision: 0,
  shap: new Map(),
  evidence: null,
  benchmark: "historical_test",
  matrixTask: "binary",
  importance: null,
  explanationTask: "binary",
  local: null,
  logs: null,
  logSource: "synthetic",
  logFile: null,
  seed: 42,
  logLimit: 100,
};
const percent = (value, digits = 1) =>
  new Intl.NumberFormat("en", {
    style: "percent",
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(value);
const number = (value) =>
  new Intl.NumberFormat("en", { maximumFractionDigits: 3 }).format(value);
const featureName = (name) =>
  name.replaceAll("_", " ").replace(/^./, (letter) => letter.toUpperCase());
function node(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = String(text);
  return element;
}
function icon(name) {
  const element = node("i");
  element.dataset.lucide = name;
  return element;
}
function icons() {
  lucide.createIcons({ icons: lucide.icons });
}
function replace(target, ...children) {
  target.replaceChildren(...children.filter(Boolean));
}
function press(group, attribute, value) {
  $$(`button[${attribute}]`, group).forEach((button) =>
    button.setAttribute(
      "aria-pressed",
      String(button.getAttribute(attribute) === value),
    ),
  );
}
function notice(message, error = false) {
  const target = $("#notice");
  target.hidden = !message;
  target.textContent = message;
  target.classList.toggle("error", error);
}
async function api(path, options = {}) {
  const response = await fetch(path, { ...options, cache: "no-store" });
  const data = await response.json();
  if (!response.ok)
    throw new Error(data.error || "The request could not be completed.");
  return data;
}
function post(path, data) {
  return api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
}
async function busy(button, operation) {
  const previous = button.disabled;
  button.disabled = true;
  button.setAttribute("aria-busy", "true");
  try {
    notice("");
    return await operation();
  } catch (error) {
    notice(error.message, true);
    return null;
  } finally {
    button.disabled = previous;
    button.removeAttribute("aria-busy");
  }
}
function metric(label, value, detail, style = "", symbol = "") {
  const item = node("div", "metric"),
    labelNode = node("div", "metric-label", label);
  if (symbol) labelNode.prepend(icon(symbol));
  item.append(
    labelNode,
    node("div", `metric-value ${style}`, value),
    node("div", "metric-detail", detail),
  );
  return item;
}
function badge(decision) {
  const result = node(
    "span",
    `badge ${decision === "Attack" ? "attack" : ""}`,
    decision,
  );
  result.prepend(icon(decision === "Attack" ? "triangle-alert" : "check"));
  return result;
}
function chart(id, data, layout = {}) {
  const element = typeof id === "string" ? $(id) : id;
  if (!element || !element.getBoundingClientRect().width) return;
  const base = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: {
      family: "Inter, -apple-system, BlinkMacSystemFont, sans-serif",
      size: 12,
      color: "#84959c",
    },
    margin: { l: 35, r: 12, t: 8, b: 30 },
    showlegend: false,
    xaxis: {
      gridcolor: "#edf1f2",
      zeroline: false,
      fixedrange: true,
      tickfont: { size: 11 },
    },
    yaxis: {
      gridcolor: "#edf1f2",
      zeroline: false,
      fixedrange: true,
      tickfont: { size: 11 },
    },
    ...layout,
  };
  return Plotly.react(element, data, base, {
    responsive: true,
    displayModeBar: false,
    displaylogo: false,
  });
}
function resizeCharts() {
  requestAnimationFrame(() =>
    $$(".js-plotly-plot")
      .filter(
        (element) =>
          element.offsetWidth && element.getBoundingClientRect().height,
      )
      .forEach((element) => Plotly.Plots.resize(element)),
  );
}
function selectedRow() {
  return state.rows.find((row) => row.id === state.selected);
}
function filteredConnections() {
  const query = $("#connection-search").value.toLowerCase().trim(),
    filter = $("#decision-filter").value;
  let rows = state.rows.filter((row) =>
    `${row.source_row ?? row.id + 1} ${row.features.protocol_type} ${row.features.service} ${row.features.flag} ${row.attack_category} ${row.reference_label || ""}`
      .toLowerCase()
      .includes(query),
  );
  if (filter === "disagreement")
    rows = rows.filter(
      (row) =>
        (row.binary_prediction === "Normal") !==
        (row.attack_category === "normal"),
    );
  else if (filter !== "all")
    rows = rows.filter((row) => row.binary_prediction === filter);
  if (state.sort)
    rows.sort((a, b) => b.attack_probability - a.attack_probability);
  return rows;
}
function setBatch(data, source, name) {
  state.rows = data.rows;
  state.threshold = data.threshold;
  state.batchSource = source;
  state.batchName = name;
  state.page = 0;
  state.selected = data.rows[0]?.id ?? null;
  state.shap.clear();
  state.local = null;
  state.detailTab = "summary";
  if (source === "reference") state.referenceRows = data.rows;
  $("#nav-count").textContent = number(data.rows.length);
  if (data.unknown_categories.length)
    notice(
      `Unseen categories use all-zero indicators: ${data.unknown_categories.join(", ")}.`,
    );
  renderConnections();
  updateExplanationRows();
  updateExport();
}
async function referenceBatch() {
  const revision = ++state.revision;
  const data = await api(
    `/api/reference?threshold=${encodeURIComponent(state.threshold)}`,
  );
  if (revision !== state.revision) return;
  setBatch(data, "reference", "Reference sample");
}

function renderConnections() {
  const count = state.rows.length,
    attacks = state.rows.filter(
      (row) => row.binary_prediction === "Attack",
    ).length,
    disagreement = state.rows.filter(
      (row) =>
        (row.binary_prediction === "Normal") !==
        (row.attack_category === "normal"),
    ).length;
  replace(
    $("#connection-metrics"),
    metric("Connections", number(count), state.batchName, "", "network"),
    metric(
      "Flagged as attack",
      number(attacks),
      count
        ? `${percent(attacks / count, 0)} of selected input batch`
        : "No input analyzed",
      "coral",
      "shield-alert",
    ),
    metric(
      "Normal decisions",
      number(count - attacks),
      count
        ? `${percent((count - attacks) / count, 0)} of selected input batch`
        : "No input analyzed",
      "green",
      "shield-check",
    ),
    metric(
      "Model disagreement",
      number(disagreement),
      "Binary vs. category model",
      "blue",
      "git-compare-arrows",
    ),
  );
  const bins = Array(10).fill(0),
    attackBins = Array(10).fill(0);
  for (const row of state.rows)
    (row.binary_prediction === "Attack" ? attackBins : bins)[
      Math.min(9, Math.floor(row.attack_probability * 10))
    ]++;
  chart(
    "#score-chart",
    [
      {
        type: "bar",
        x: bins.map((_, i) => (i + 0.5) / 10),
        y: bins,
        marker: { color: "#75b39b" },
        width: 0.078,
        hovertemplate:
          "Score bin %{x:.0%}<br>%{y} normal decisions<extra></extra>",
      },
      {
        type: "bar",
        x: bins.map((_, i) => (i + 0.5) / 10),
        y: attackBins,
        marker: { color: "#d49a8e" },
        width: 0.078,
        hovertemplate:
          "Score bin %{x:.0%}<br>%{y} attack decisions<extra></extra>",
      },
    ],
    {
      barmode: "stack",
      margin: { l: 29, r: 7, t: 4, b: 22 },
      xaxis: {
        range: [0, 1],
        tickvals: [0, 0.25, 0.5, 0.75, 1],
        tickformat: ".0%",
        showgrid: false,
        zeroline: false,
        fixedrange: true,
        tickfont: { size: 11 },
      },
      yaxis: {
        gridcolor: "#e8eeeb",
        zeroline: false,
        fixedrange: true,
        nticks: 4,
        tickfont: { size: 10 },
      },
      shapes: [
        {
          type: "line",
          xref: "x",
          yref: "paper",
          x0: state.threshold,
          x1: state.threshold,
          y0: 0,
          y1: 1,
          line: { color: "#90a59a", width: 1, dash: "dot" },
        },
      ],
    },
  );
  $("#threshold-caption").textContent =
    `Decision threshold ${percent(state.threshold, 2)}`;
  $("#sample-note").textContent =
    state.batchSource === "reference"
      ? "Category-balanced demonstration sample, not a measure of traffic prevalence."
      : `${state.batchName}. Ground-truth labels are not available for these inputs.`;
  renderConnectionRows();
  icons();
}
function renderConnectionRows() {
  const rows = filteredConnections(),
    pages = Math.max(1, Math.ceil(rows.length / state.pageSize));
  state.page = Math.min(state.page, pages - 1);
  const shown = rows.slice(
    state.page * state.pageSize,
    (state.page + 1) * state.pageSize,
  );
  if (!shown.some((row) => row.id === state.selected))
    state.selected = shown[0]?.id ?? null;
  $("#list-count").textContent = number(rows.length);
  $("#connection-rows").replaceChildren();
  for (const row of shown) {
    const tr = node("tr", row.id === state.selected ? "selected" : "");
    tr.tabIndex = 0;
    tr.setAttribute(
      "aria-label",
      `Connection ${row.id + 1}, ${row.binary_prediction}, ${row.attack_category}`,
    );
    tr.setAttribute("aria-selected", String(row.id === state.selected));
    const connection = node("td"),
      identifier = node(
        "div",
        "connection-id",
        `NIM-${String(row.id + 1).padStart(3, "0")}`,
      );
    identifier.prepend(icon("waypoints"));
    connection.append(
      identifier,
      node(
        "div",
        "table-secondary",
        row.source_row !== null
          ? `Source row ${number(row.source_row)}`
          : "Custom input",
      ),
    );
    const service = node("td");
    service.append(
      node("div", "protocol", row.features.protocol_type.toUpperCase()),
      node("div", "service", `${row.features.service} · ${row.features.flag}`),
    );
    const score = node("td", "score-cell"),
      track = node(
        "div",
        `score-track ${row.binary_prediction === "Attack" ? "attack" : ""}`,
      ),
      fill = node("span");
    fill.style.width = percent(row.attack_probability, 3);
    track.append(fill);
    score.append(node("strong", "", percent(row.attack_probability, 2)), track);
    const decision = node("td");
    decision.append(badge(row.binary_prediction));
    const category = node("td"),
      categoryText = node(
        "span",
        "category-label",
        row.attack_category.toUpperCase(),
      ),
      dot = node("i");
    dot.style.background = colors[row.attack_category];
    categoryText.prepend(dot);
    category.append(categoryText);
    tr.append(connection, service, score, decision, category);
    const select = () => {
      state.selected = row.id;
      state.detailTab = "summary";
      renderConnectionRows();
      if (matchMedia("(max-width:980px)").matches) {
        $("#connection-detail").classList.add("mobile-selected");
        $("#connection-detail").scrollIntoView({
          behavior: matchMedia("(prefers-reduced-motion:reduce)").matches
            ? "instant"
            : "smooth",
          block: "nearest",
        });
      }
    };
    tr.addEventListener("click", select);
    tr.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        select();
      }
    });
    $("#connection-rows").append(tr);
  }
  if (!shown.length) {
    const row = node("tr"),
      cell = node(
        "td",
        "",
        state.rows.length
          ? "No connections match these filters."
          : "No connection inputs analyzed.",
      );
    cell.colSpan = 5;
    row.append(cell);
    $("#connection-rows").append(row);
  }
  $("#pagination-label").textContent = rows.length
    ? `${state.page * state.pageSize + 1}-${Math.min((state.page + 1) * state.pageSize, rows.length)} of ${rows.length} connections`
    : "0 connections";
  $("#page-number").textContent = `${state.page + 1} / ${pages}`;
  $("#previous-page").disabled = state.page === 0;
  $("#next-page").disabled = state.page >= pages - 1;
  renderDetail();
  icons();
}
function ring(score, attack) {
  const wrap = node("div", "score-orbit"),
    svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 66 66");
  for (const [stroke, dash] of [
    ["#edf2ef", null],
    [attack ? "#cf8b7a" : "#73aa91", `${Math.max(1, score * 176)} 176`],
  ]) {
    const circle = document.createElementNS(svg.namespaceURI, "circle");
    for (const [key, value] of Object.entries({
      cx: 33,
      cy: 33,
      r: 28,
      fill: "none",
      stroke,
      "stroke-width": 5,
      ...(dash ? { "stroke-dasharray": dash } : {}),
    }))
      circle.setAttribute(key, value);
    svg.append(circle);
  }
  wrap.append(svg, node("span", "", "SCORE"));
  return wrap;
}
function renderDetail() {
  const target = $("#connection-detail"),
    row = selectedRow();
  target.replaceChildren();
  if (!row) {
    const empty = node("div", "empty-state");
    empty.append(icon("scan-line"), node("h3", "", "No selected connection"));
    target.append(empty);
    return;
  }
  const header = node("div", "detail-heading"),
    kicker = node("div", "detail-kicker", "CONNECTION DETAIL");
  kicker.prepend(icon("crosshair"));
  const title = node(
    "div",
    "detail-title",
    `NIM-${String(row.id + 1).padStart(3, "0")}`,
  );
  title.append(badge(row.binary_prediction));
  header.append(
    kicker,
    title,
    node(
      "div",
      "detail-source",
      row.reference_label
        ? `Reference label: ${row.reference_label.toUpperCase()}`
        : "Ground truth: unavailable",
    ),
  );
  const tabs = node("div", "detail-tabs");
  tabs.setAttribute("role", "tablist");
  for (const [key, label] of [
    ["summary", "Summary"],
    ["shap", "SHAP"],
    ["features", "Features"],
  ]) {
    const button = node("button", "", label);
    button.type = "button";
    button.setAttribute("role", "tab");
    button.setAttribute("aria-selected", String(state.detailTab === key));
    button.addEventListener("click", () => {
      state.detailTab = key;
      renderDetail();
      icons();
    });
    tabs.append(button);
  }
  const body = node("div", "detail-body");
  if (state.detailTab === "summary") {
    const score = node("div", "detail-score"),
      left = node("div");
    left.append(
      node("div", "score-caption", "Attack score"),
      node(
        "div",
        `score-number ${row.binary_prediction === "Attack" ? "attack" : ""}`,
        percent(row.attack_probability, 2),
      ),
    );
    score.append(
      left,
      ring(row.attack_probability, row.binary_prediction === "Attack"),
    );
    body.append(
      score,
      node("div", "small-heading", "Category model probabilities"),
    );
    for (const category of Object.keys(colors)) {
      const line = node("div", "prob-row"),
        track = node("div", "prob-track"),
        fill = node("span");
      fill.style.width = percent(row[`p_${category}`], 3);
      fill.style.background = colors[category];
      track.append(fill);
      line.append(
        node("span", "", category.toUpperCase()),
        track,
        node("strong", "", percent(row[`p_${category}`], 1)),
      );
      body.append(line);
    }
    const summary = node("dl", "feature-summary");
    for (const [name, label] of [
      ["service", "Service"],
      ["duration", "Duration (s)"],
      ["src_bytes", "Source bytes"],
      ["dst_bytes", "Destination bytes"],
    ]) {
      const item = node("div");
      item.append(
        node("dt", "", label),
        node(
          "dd",
          "",
          typeof row.features[name] === "number"
            ? number(row.features[name])
            : row.features[name],
        ),
      );
      summary.append(item);
    }
    body.append(summary);
    if (
      (row.binary_prediction === "Normal") !==
      (row.attack_category === "normal")
    )
      body.append(
        node(
          "p",
          "detail-alert",
          "The independently trained binary and category models disagree on normal versus attack.",
        ),
      );
  } else if (state.detailTab === "features") {
    const list = node("div", "feature-list");
    for (const name of state.meta.features) {
      const line = node("div", "feature-line");
      line.append(
        node("span", "", name),
        node("strong", "", row.features[name]),
      );
      list.append(line);
    }
    body.append(list);
  } else {
    const button = node(
      "button",
      "button primary detail-local-button",
      "Compute SHAP",
    );
    button.prepend(icon("sparkles"));
    const result = node("div");
    body.append(button, result);
    const key = JSON.stringify([row.features, "binary", "1"]);
    if (state.shap.has(key))
      requestAnimationFrame(() => {
        if (result.isConnected) renderLocal(result, state.shap.get(key), true);
      });
    else
      result.append(
        node(
          "p",
          "explanation-note",
          "Binary model output · log-odds · 64 training background rows.",
        ),
      );
    button.addEventListener("click", () =>
      busy(button, async () => {
        const data = await explainConnection(row, "binary", "1");
        if (result.isConnected) renderLocal(result, data, true);
      }),
    );
  }
  target.append(
    header,
    tabs,
    body,
    node(
      "div",
      "detail-footer",
      `Threshold ${percent(state.threshold, 2)} · Not calibrated real-world risk`,
    ),
  );
  icons();
}

function clearBatch(mode) {
  state.revision++;
  state.rows = [];
  state.selected = null;
  state.page = 0;
  state.batchSource = mode;
  state.batchName = mode === "manual" ? "Manual input" : "CSV upload";
  state.local = null;
  state.shap.clear();
  renderConnections();
  updateExport();
}
async function setSource(mode) {
  state.sourceMode = mode;
  press($(".list-top .segmented"), "data-source", mode);
  const workspace = $("#input-workspace");
  workspace.hidden = mode === "reference";
  workspace.replaceChildren();
  notice("");
  if (mode === "reference") {
    await referenceBatch();
    return;
  }
  clearBatch(mode);
  if (mode === "upload") {
    const zone = node("div", "upload-zone"),
      description = node("div"),
      label = node("label", "button secondary", "Choose CSV"),
      input = node("input", "visually-hidden");
    input.type = "file";
    input.accept = ".csv";
    input.id = "connection-file";
    input.setAttribute("aria-label", "Choose connection CSV");
    description.append(
      node("strong", "", "NSL-KDD connection CSV"),
      node("span", "", "41 features · Up to 500 rows · 2 MiB maximum"),
    );
    label.append(input);
    zone.append(icon("file-spreadsheet"), description, label);
    const template = node("a", "button secondary", "CSV template");
    template.href = "/api/template.csv";
    template.download = "connection-template.csv";
    template.prepend(icon("download"));
    workspace.append(zone, template);
    input.addEventListener("change", () =>
      busy(label, async () => {
        const file = input.files[0];
        if (!file) return;
        if (file.size > state.meta.limits.bytes)
          throw new Error("The file exceeds the 2 MiB input limit.");
        const revision = ++state.revision;
        const data = await api(
          `/api/connections?threshold=${encodeURIComponent(state.threshold)}`,
          {
            method: "POST",
            headers: { "Content-Type": "text/csv" },
            body: file,
          },
        );
        if (revision === state.revision)
          setBatch(data, "upload", `Uploaded: ${file.name}`);
      }),
    );
  } else renderManual(workspace);
  icons();
}
function renderManual(workspace) {
  const form = node("form", "manual-form");
  form.noValidate = true;
  form.id = "manual-form";
  const prefill = node("label", "manual-prefill", "Reference template"),
    select = node("select");
  select.id = "manual-template";
  for (const row of state.referenceRows) {
    const option = node(
      "option",
      "",
      `${row.reference_label.toUpperCase()} · source ${row.source_row}`,
    );
    option.value = String(row.id);
    select.append(option);
  }
  prefill.append(select);
  const tabs = node("div", "segmented manual-tabs"),
    groups = {
      connection: node("div", "manual-fields"),
      rates: node("div", "manual-fields"),
      access: node("div", "manual-fields"),
    };
  for (const [key, title] of [
    ["connection", "Connection"],
    ["rates", "Rates"],
    ["access", "Access indicators"],
  ]) {
    const button = node("button", "", title);
    button.type = "button";
    button.dataset.group = key;
    button.setAttribute("aria-pressed", String(key === "connection"));
    groups[key].hidden = key !== "connection";
    button.addEventListener("click", () => {
      press(tabs, "data-group", key);
      for (const [name, group] of Object.entries(groups))
        group.hidden = name !== key;
    });
    tabs.append(button);
  }
  const primary = new Set([
      "duration",
      "src_bytes",
      "dst_bytes",
      "count",
      "srv_count",
      "dst_host_count",
      "dst_host_srv_count",
    ]),
    template = state.referenceRows[0].features;
  for (const name of state.meta.features) {
    const categorical = Boolean(state.meta.categories[name]),
      label = node("label"),
      input = node(categorical ? "select" : "input");
    input.dataset.feature = name;
    input.name = name;
    input.setAttribute("aria-label", featureName(name));
    if (categorical) {
      for (const value of [
        ...new Set([template[name], ...state.meta.categories[name]]),
      ]) {
        const option = node("option", "", value);
        option.value = value;
        input.append(option);
      }
    } else {
      input.type = "number";
      input.min = "0";
      input.max = state.meta.binary_fields.includes(name)
        ? "1"
        : name === "su_attempted"
          ? "2"
          : name.endsWith("_rate")
            ? "1"
            : "1000000000000";
      input.step = name.endsWith("_rate") ? "any" : "1";
    }
    input.value = String(template[name]);
    label.append(node("span", "", featureName(name)), input);
    groups[
      categorical || primary.has(name)
        ? "connection"
        : name.endsWith("_rate")
          ? "rates"
          : "access"
    ].append(label);
  }
  select.addEventListener("change", () => {
    const row = state.referenceRows.find(
      (row) => row.id === Number(select.value),
    );
    for (const input of $$("[data-feature]", form)) {
      const value = row.features[input.name];
      if (
        input.tagName === "SELECT" &&
        !$$("option", input).some((option) => option.value === String(value))
      ) {
        const option = node("option", "", value);
        option.value = String(value);
        input.append(option);
      }
      input.value = String(value);
    }
  });
  const submit = node("button", "button primary", "Run detection");
  submit.type = "submit";
  submit.id = "run-manual";
  submit.prepend(icon("scan-line"));
  form.append(prefill, tabs, ...Object.values(groups), submit);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    busy(submit, async () => {
      const features = {};
      for (const input of $$("[data-feature]", form)) {
        features[input.name] =
          input.tagName === "SELECT" ? input.value : Number(input.value);
        if (
          input.value === "" ||
          (typeof features[input.name] === "number" &&
            !Number.isFinite(features[input.name]))
        )
          throw new Error(
            `${featureName(input.name)} requires a finite value.`,
          );
      }
      const revision = ++state.revision;
      const data = await post("/api/predict", {
        features: [features],
        threshold: state.threshold,
      });
      if (revision === state.revision)
        setBatch(data, "manual", "Manual connection");
    });
  });
  workspace.append(form);
}

async function loadEvidence() {
  const data = await api(`/api/evidence?benchmark=${state.benchmark}`);
  if (data.benchmark !== state.benchmark) return;
  state.evidence = data;
  renderEvidence();
  updateExport();
}
function renderEvidence() {
  const data = state.evidence;
  if (!data) return;
  const binary = data.metrics.binary.metrics,
    category = data.metrics.multiclass.metrics;
  $("#benchmark-context").textContent =
    `${number(data.rows)} historical test connections`;
  $("#benchmark-warning").hidden = state.benchmark !== "harder_test";
  replace(
    $("#evidence-metrics"),
    metric(
      "Attack precision",
      percent(binary.precision, 2),
      "Positive predictive value",
      "green",
    ),
    metric(
      "Attack recall",
      percent(binary.recall, 2),
      "Detected attack share",
      "blue",
    ),
    metric("Attack F1", percent(binary.f1, 2), "Precision / recall balance"),
    metric(
      "Category macro-F1",
      percent(category.macro_f1, 2),
      "Equal class weighting",
      "coral",
    ),
  );
  renderMatrix();
  $("#frozen-threshold").textContent =
    `Frozen threshold ${percent(data.threshold, 2)}`;
  const curve = data.curve;
  chart(
    "#tradeoff-chart",
    [
      ["precision", "#6d8fa9"],
      ["recall", "#c4a16b"],
      ["f1", "#499a7d"],
    ].map(([key, color]) => ({
      type: "scatter",
      mode: "lines",
      x: curve.map((row) => row.threshold),
      y: curve.map((row) => row[key]),
      name: featureName(key),
      line: { color, width: 2 },
      hovertemplate: `${featureName(key)} %{y:.2%}<br>Threshold %{x:.3f}<extra></extra>`,
    })),
    {
      showlegend: true,
      legend: { orientation: "h", x: 0, y: 1.15, font: { size: 12 } },
      margin: { l: 42, r: 14, t: 30, b: 30 },
      xaxis: {
        range: [0, 1],
        tickformat: ".0%",
        gridcolor: "#edf1f2",
        fixedrange: true,
      },
      yaxis: {
        range: [0, 1.02],
        tickformat: ".0%",
        gridcolor: "#edf1f2",
        fixedrange: true,
      },
      shapes: [
        {
          type: "line",
          xref: "x",
          yref: "paper",
          x0: data.threshold,
          x1: data.threshold,
          y0: 0,
          y1: 1,
          line: { color: "#96aa9e", width: 1, dash: "dot" },
        },
      ],
    },
  );
  icons();
}
function classLabel(value) {
  return typeof value === "number"
    ? value === 0
      ? "Normal"
      : "Attack"
    : String(value).toUpperCase();
}
function renderMatrix() {
  if (!state.evidence) return;
  const data = state.evidence.metrics[state.matrixTask].metrics,
    labels = data.labels.map(classLabel),
    normalize = $("#normalize-matrix").checked,
    matrix = data.confusion_matrix.map((row) =>
      row.map((value) =>
        normalize ? value / (row.reduce((a, b) => a + b, 0) || 1) : value,
      ),
    ),
    maximum = Math.max(...matrix.flat(), 1e-9);
  const annotations = [];
  matrix.forEach((row, y) =>
    row.forEach((value, x) =>
      annotations.push({
        x: labels[x],
        y: labels[y],
        text: normalize ? percent(value, 1) : number(value),
        showarrow: false,
        font: { size: 13, color: value / maximum > 0.55 ? "white" : "#658e7f" },
      }),
    ),
  );
  chart(
    "#matrix-chart",
    [
      {
        type: "heatmap",
        z: matrix,
        x: labels,
        y: labels,
        xgap: 3,
        ygap: 3,
        colorscale: [
          [0, "#f0f6f3"],
          [1, "#488e77"],
        ],
        showscale: false,
        hovertemplate:
          "Actual %{y}<br>Predicted %{x}<br>Value %{z}<extra></extra>",
      },
    ],
    {
      margin: { l: 65, r: 12, t: 5, b: 55 },
      annotations,
      xaxis: {
        title: { text: "Predicted", font: { size: 12 } },
        fixedrange: true,
        side: "bottom",
      },
      yaxis: {
        title: { text: "Actual", font: { size: 12 } },
        autorange: "reversed",
        fixedrange: true,
      },
    },
  );
  $("#class-report").replaceChildren();
  for (const label of data.labels) {
    const report = data.classification_report[String(label)],
      row = node("tr");
    for (const value of [
      classLabel(label),
      percent(report.precision, 1),
      percent(report.recall, 1),
      percent(report["f1-score"], 1),
      number(report.support),
    ])
      row.append(node("td", "", value));
    $("#class-report").append(row);
  }
}

async function loadImportance() {
  const task = state.explanationTask,
    data = await api(`/api/importance?task=${task}`);
  if (task !== state.explanationTask) return;
  state.importance = data;
  const select = $("#explanation-class"),
    previous = select.value;
  select.replaceChildren();
  for (const label of [...new Set(data.rows.map((row) => String(row.class)))]) {
    const option = node(
      "option",
      "",
      task === "binary" ? "Attack" : label.toUpperCase(),
    );
    option.value = label;
    select.append(option);
  }
  if ($$("option", select).some((option) => option.value === previous))
    select.value = previous;
  renderImportance();
  updateExport();
}
function renderImportance() {
  const data = state.importance;
  if (!data) return;
  const selected = $("#explanation-class").value,
    rows = data.rows
      .filter((row) => String(row.class) === selected)
      .sort((a, b) => b.mean_abs_grouped_shap - a.mean_abs_grouped_shap)
      .slice(0, 12)
      .reverse();
  chart(
    "#importance-chart",
    [
      {
        type: "bar",
        orientation: "h",
        x: rows.map((row) => row.mean_abs_grouped_shap),
        y: rows.map((row) => row.feature),
        marker: { color: rows.map((_, i) => (i > 8 ? "#4f977e" : "#92bbad")) },
        hovertemplate: "%{y}<br>Mean |SHAP| %{x:.4f}<extra></extra>",
      },
    ],
    {
      margin: { l: 150, r: 16, t: 6, b: 45 },
      xaxis: {
        title: {
          text:
            state.explanationTask === "binary"
              ? "Mean |SHAP| · log-odds"
              : "Mean |SHAP| · raw class margin",
          font: { size: 12 },
        },
        gridcolor: "#edf1f2",
        fixedrange: true,
      },
      yaxis: { fixedrange: true, automargin: true, tickfont: { size: 12 } },
    },
  );
}
function explanationRows() {
  return state.rows.length ? state.rows : state.referenceRows;
}
function updateExplanationRows() {
  const select = $("#explanation-row"),
    previous = select.value;
  select.replaceChildren();
  for (const row of explanationRows()) {
    const option = node(
      "option",
      "",
      `NIM-${String(row.id + 1).padStart(3, "0")} · ${row.features.protocol_type.toUpperCase()} / ${row.features.service}`,
    );
    option.value = String(row.id);
    select.append(option);
  }
  if ($$("option", select).some((option) => option.value === previous))
    select.value = previous;
}
async function explainConnection(row, task, label) {
  const key = JSON.stringify([row.features, task, label]);
  if (state.shap.has(key)) return state.shap.get(key);
  const result = await post("/api/explain", {
    features: row.features,
    task,
    label,
  });
  if (state.shap.size >= 4) state.shap.delete(state.shap.keys().next().value);
  state.shap.set(key, result);
  return result;
}
function renderLocal(target, data, compact = false) {
  const ordered = [...data.features]
      .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
      .slice(0, compact ? 7 : 10)
      .reverse(),
    plot = node("div", compact ? "detail-shap-chart" : "explanation-chart"),
    meta = node("div", "explanation-meta"),
    units =
      data.units === "log_odds"
        ? "log-odds"
        : data.units === "class_margin"
          ? "raw class margin"
          : "probability";
  for (const [label, value] of [
    ["Background", data.base.toFixed(4)],
    ["Model output", data.output.toFixed(4)],
    ["Reconstruction", data.error.toExponential(1)],
  ]) {
    const item = node("div");
    item.append(node("span", "", label), node("strong", "", value));
    meta.append(item);
  }
  replace(
    target,
    meta,
    plot,
    node(
      "p",
      "explanation-note",
      `${units}. Background + all 41 signed contributions = model output. ${ordered.length} largest contributions shown; not probability-point changes or causal effects.`,
    ),
  );
  chart(
    plot,
    [
      {
        type: "bar",
        orientation: "h",
        x: ordered.map((row) => row.contribution),
        y: ordered.map((row) => row.feature),
        marker: {
          color: ordered.map((row) =>
            row.contribution >= 0 ? "#c28a75" : "#5c9a8c",
          ),
        },
        hovertemplate: "%{y}<br>Contribution %{x:.5f}<extra></extra>",
      },
    ],
    {
      margin: { l: compact ? 112 : 145, r: 14, t: 14, b: 30 },
      xaxis: {
        gridcolor: "#edf1f2",
        zeroline: true,
        zerolinecolor: "#bdcbc6",
        fixedrange: true,
      },
      yaxis: {
        fixedrange: true,
        automargin: true,
        tickfont: { size: compact ? 10 : 12 },
      },
    },
  );
  if (!compact) {
    const details = node("details", "contribution-details"),
      summary = node("summary", "", "All feature contributions"),
      table = node("table", "data-table"),
      head = node("thead"),
      headRow = node("tr"),
      body = node("tbody");
    ["Feature", "Value", "Contribution"].forEach((value) =>
      headRow.append(node("th", "", value)),
    );
    head.append(headRow);
    for (const item of [...data.features].sort(
      (a, b) => Math.abs(b.contribution) - Math.abs(a.contribution),
    )) {
      const row = node("tr");
      [item.feature, item.value, item.contribution.toFixed(6)].forEach(
        (value) => row.append(node("td", "", value)),
      );
      body.append(row);
    }
    table.append(head, body);
    const scroll = node("div", "table-scroll");
    scroll.append(table);
    details.append(summary, scroll);
    target.append(details);
  }
}

async function loadLogs() {
  const source = state.logSource,
    masked = $("#mask-addresses").checked;
  let data;
  if (source === "upload") {
    if (!state.logFile) return;
    data = await api(`/api/logs?masked=${masked}`, {
      method: "POST",
      headers: { "Content-Type": "text/plain" },
      body: state.logFile,
    });
  } else data = await api(`/api/logs?masked=${masked}&seed=${state.seed}`);
  if (source !== state.logSource || masked !== $("#mask-addresses").checked)
    return;
  state.logs = data;
  state.logLimit = 100;
  renderTraffic();
  updateExport();
}
function renderTraffic() {
  const data = state.logs,
    summary = data?.summary;
  replace(
    $("#traffic-metrics"),
    metric(
      "Requests",
      summary ? number(summary.requests) : "--",
      data
        ? data.source === "synthetic"
          ? "Synthetic sample"
          : "Uploaded log"
        : "No input loaded",
      "",
      "logs",
    ),
    metric(
      "Unique addresses",
      summary ? number(summary.unique_ips) : "--",
      "Before display masking",
      "blue",
      "network",
    ),
    metric(
      "HTTP error rate",
      summary ? percent(summary.error_rate, 1) : "--",
      "Responses with status 400+",
      "coral",
      "triangle-alert",
    ),
    metric(
      "High rule score",
      summary ? number(summary.high_risk_requests) : "--",
      "Transparent request rules",
      "",
      "shield-alert",
    ),
  );
  const volume = data?.volume || [],
    statuses = data ? Object.entries(data.statuses) : [];
  chart(
    "#volume-chart",
    [
      {
        type: "scatter",
        mode: "lines+markers",
        x: volume.map((row) => row.minute),
        y: volume.map((row) => row.requests),
        line: { color: "#4a997d", width: 2, shape: "linear" },
        marker: { size: 4, color: "#4a997d" },
        fill: "tozeroy",
        fillcolor: "rgba(94,162,133,.10)",
        hovertemplate: "%{x}<br>%{y} requests<extra></extra>",
      },
    ],
    {
      margin: { l: 34, r: 10, t: 8, b: 32 },
      xaxis: {
        type: "date",
        tickformat: "%H:%M",
        gridcolor: "#eff2f2",
        fixedrange: true,
      },
      yaxis: {
        gridcolor: "#e9efed",
        zeroline: false,
        rangemode: "tozero",
        fixedrange: true,
      },
    },
  );
  chart(
    "#status-chart",
    [
      {
        type: "bar",
        x: statuses.map(([code]) => code),
        y: statuses.map(([, count]) => count),
        marker: {
          color: statuses.map(([code]) =>
            Number(code) >= 400 ? "#ce9a85" : "#7fada0",
          ),
        },
        width: 0.5,
        hovertemplate: "HTTP %{x}<br>%{y} requests<extra></extra>",
      },
    ],
    {
      margin: { l: 30, r: 6, t: 8, b: 32 },
      xaxis: { type: "category", fixedrange: true, showgrid: false },
      yaxis: { gridcolor: "#e9efed", zeroline: false, fixedrange: true },
    },
  );
  renderLogRows();
  icons();
}
function filteredLogs() {
  const query = $("#log-search").value.toLowerCase().trim(),
    filter = $("#log-filter").value;
  return [...(state.logs?.rows || [])]
    .reverse()
    .filter(
      (row) =>
        `${row.ip} ${row.method} ${row.path} ${row.status}`
          .toLowerCase()
          .includes(query) &&
        (filter === "all" ||
          (filter === "high" && row.risk_level === "high") ||
          (filter === "error" && row.status >= 400)),
    );
}
function renderLogRows() {
  const rows = filteredLogs(),
    target = $("#log-rows");
  target.replaceChildren();
  for (const item of rows.slice(0, state.logLimit)) {
    const row = node("tr");
    row.append(
      node(
        "td",
        "",
        new Intl.DateTimeFormat("en-GB", {
          timeZone: "UTC",
          hour: "2-digit",
          minute: "2-digit",
          second: "2-digit",
        }).format(new Date(item.timestamp)),
      ),
      node("td", "", item.ip),
      node("td", "protocol", item.method),
      node("td", "path-text", item.path),
    );
    const status = node("td"),
      score = node("td"),
      pill = node(
        "span",
        `badge ${item.risk_level === "high" ? "attack" : item.risk_level === "medium" ? "amber" : "neutral"}`,
        `${item.risk_score} / 100`,
      );
    status.append(
      node(
        "span",
        `http-status ${item.status >= 400 ? "error" : ""}`,
        item.status,
      ),
    );
    score.append(pill);
    row.append(status, score);
    target.append(row);
  }
  if (!rows.length) {
    const row = node("tr"),
      cell = node(
        "td",
        "",
        state.logs
          ? "No requests match these filters."
          : "No log input loaded.",
      );
    cell.colSpan = 6;
    row.append(cell);
    target.append(row);
  }
  $("#log-count").textContent = number(rows.length);
  const audit = state.logs?.audit;
  $("#log-audit").textContent = audit
    ? `${audit.accepted} accepted · ${audit.rejected} rejected · ${Math.min(state.logLimit, rows.length)} shown`
    : "No input loaded";
  let more = $("#load-more-logs");
  if (!more) {
    more = node("button", "button secondary", "Load more requests");
    more.id = "load-more-logs";
    $("#log-rows").closest(".table-scroll").after(more);
    more.addEventListener("click", () => {
      state.logLimit += 100;
      renderLogRows();
    });
  }
  more.hidden = rows.length <= state.logLimit;
}

function csv(columns, rows) {
  const escape = (value) => {
    if (
      typeof value === "string" &&
      (/^[\s]*[=+\-@]/.test(value) || /^[\t\r]/.test(value))
    )
      value = "'" + value;
    return '"' + String(value ?? "").replaceAll('"', '""') + '"';
  };
  return [columns, ...rows.map((row) => columns.map((name) => row[name]))]
    .map((row) => row.map(escape).join(","))
    .join("\r\n");
}
function download(content, name, type) {
  const url = URL.createObjectURL(new Blob([content], { type })),
    anchor = node("a");
  anchor.href = url;
  anchor.download = name;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function updateExport() {
  const button = $("#export-button");
  button.disabled =
    state.view === "connections"
      ? !state.rows.length
      : state.view === "traffic"
        ? !state.logs
        : state.view === "evidence"
          ? !state.evidence
          : !state.importance;
  $("span", button).textContent =
    state.view === "evidence" ? "Export JSON" : "Export CSV";
}
function exportCurrent() {
  if (state.view === "evidence")
    return download(
      JSON.stringify(state.evidence, null, 2),
      "benchmark-evidence.json",
      "application/json",
    );
  let rows, name;
  if (state.view === "connections") {
    rows = state.rows.map(({ features, ...row }) => row);
    name = "connection-results.csv";
  } else if (state.view === "traffic") {
    rows = filteredLogs();
    name = "request-analysis.csv";
  } else {
    rows = state.local ? state.local.features : state.importance.rows;
    name = state.local ? "local-shap.csv" : "global-shap.csv";
  }
  if (rows.length)
    download(csv(Object.keys(rows[0]), rows), name, "text/csv;charset=utf-8");
}
async function navigate() {
  if (!state.meta) return;
  const requested = location.hash.slice(1),
    view = ["connections", "evidence", "explanations", "traffic"].includes(
      requested,
    )
      ? requested
      : "connections";
  state.view = view;
  for (const element of $$(".view"))
    element.hidden = element.id !== `view-${view}`;
  for (const link of $$("nav [data-view]")) {
    if (link.dataset.view === view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  const titles = {
    connections: [
      "Connections",
      "Connection analysis",
      "CONNECTION INTELLIGENCE",
      "LightGBM reference models · 41 connection features",
    ],
    evidence: [
      "Model evidence",
      "Model evidence",
      "EVALUATION WORKSPACE",
      "Retrospective benchmarks · Frozen model and threshold selection",
    ],
    explanations: [
      "Explanations",
      "Model explanations",
      "EXPLAINABILITY WORKSPACE",
      "SHAP evidence · Explicit model-output scales",
    ],
    traffic: [
      "Traffic logs",
      "Access-log analysis",
      "TRAFFIC WORKSPACE",
      "Transparent request rules · Independent of connection classifiers",
    ],
  }[view];
  $("#breadcrumb-page").textContent = titles[0];
  $("#page-title").textContent = titles[1];
  $("#page-eyebrow").textContent = titles[2];
  $("#page-subtitle").textContent = titles[3];
  $("#sidebar").classList.remove("open");
  $("#menu-button").setAttribute("aria-expanded", "false");
  notice("");
  try {
    if (view === "connections") renderConnections();
    else if (view === "evidence") {
      if (!state.evidence) await loadEvidence();
      else renderEvidence();
    } else if (view === "explanations") {
      updateExplanationRows();
      if (!state.importance) await loadImportance();
      else renderImportance();
      if (state.local) renderLocal($("#explanation-result"), state.local);
    } else {
      if (!state.logs && state.logSource === "synthetic") await loadLogs();
      else renderTraffic();
    }
  } catch (error) {
    notice(error.message, true);
  }
  updateExport();
  icons();
  resizeCharts();
}

function wireEvents() {
  const closeNavigation = () => {
    $("#sidebar").classList.remove("open");
    $("#menu-button").setAttribute("aria-expanded", "false");
  };
  for (const link of $$("nav [data-view]"))
    link.addEventListener("click", closeNavigation);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeNavigation();
  });
  $("#menu-button").addEventListener("click", () => {
    const open = $("#sidebar").classList.toggle("open");
    $("#menu-button").setAttribute("aria-expanded", String(open));
  });
  $("#workspace").addEventListener("click", () => {
    $("#sidebar").classList.remove("open");
    $("#menu-button").setAttribute("aria-expanded", "false");
  });
  window.addEventListener("hashchange", navigate);
  window.addEventListener("resize", resizeCharts);
  for (const button of $$("[data-source]"))
    button.addEventListener("click", () =>
      busy(button, () => setSource(button.dataset.source)),
    );
  for (const selector of ["#connection-search", "#decision-filter"])
    $(selector).addEventListener(
      selector.includes("search") ? "input" : "change",
      () => {
        state.page = 0;
        renderConnectionRows();
      },
    );
  $("#sort-score").addEventListener("click", () => {
    state.sort = !state.sort;
    state.page = 0;
    $("#sort-score")
      .closest("th")
      .setAttribute("aria-sort", state.sort ? "descending" : "none");
    renderConnectionRows();
  });
  $("#previous-page").addEventListener("click", () => {
    state.page--;
    renderConnectionRows();
  });
  $("#next-page").addEventListener("click", () => {
    state.page++;
    renderConnectionRows();
  });
  $("#export-button").addEventListener("click", exportCurrent);
  for (const button of $$(".close-dialog"))
    button.addEventListener("click", () => button.closest("dialog").close());
  $("#policy-button").addEventListener("click", () => {
    $("#threshold-number").value = String(state.threshold);
    $("#threshold-range").value = String(state.threshold);
    $("#reference-policy-value").textContent = state.meta.threshold.toFixed(6);
    $("#policy-dialog").showModal();
  });
  $("#threshold-range").addEventListener("input", () => {
    $("#threshold-number").value = $("#threshold-range").value;
  });
  $("#threshold-number").addEventListener("input", () => {
    $("#threshold-range").value = $("#threshold-number").value;
  });
  $("#reset-policy").addEventListener("click", () => {
    $("#threshold-number").value = String(state.meta.threshold);
    $("#threshold-range").value = String(state.meta.threshold);
  });
  $("#policy-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const button = $('button[type="submit"]', event.currentTarget);
    busy(button, async () => {
      const value = Number($("#threshold-number").value);
      if (!Number.isFinite(value) || value < 0 || value > 1)
        throw new Error("Threshold must be between zero and one.");
      const revision = ++state.revision;
      if (state.rows.length) {
        const data =
          state.batchSource === "reference"
            ? await api(`/api/reference?threshold=${value}`)
            : await post("/api/predict", {
                features: state.rows.map((row) => row.features),
                threshold: value,
              });
        if (revision !== state.revision) return;
        setBatch(data, state.batchSource, state.batchName);
      } else {
        state.threshold = value;
        renderConnections();
      }
      $("#policy-dialog").close();
    });
  });
  $("#bundle-button").addEventListener("click", () => {
    const target = $("#bundle-details");
    target.replaceChildren();
    for (const [label, value] of [
      ["Dataset", state.meta.dataset],
      ["Model family", state.meta.model],
      ["Input features", state.meta.features.length],
      ["SHAP background", `${state.meta.background_rows} training rows`],
      ["Reference threshold", state.meta.threshold.toFixed(6)],
      ["Deployment", "Local dashboard only"],
    ]) {
      const row = node("div", "bundle-detail-row");
      row.append(node("span", "", label), node("strong", "", value));
      target.append(row);
    }
    target.append(
      node("p", "hash-value", `Study SHA-256: ${state.meta.study_sha256}`),
    );
    $("#bundle-dialog").showModal();
  });
  for (const button of $$("[data-benchmark]"))
    button.addEventListener("click", () =>
      busy(button, async () => {
        state.benchmark = button.dataset.benchmark;
        press($("#benchmark-switch"), "data-benchmark", state.benchmark);
        await loadEvidence();
      }),
    );
  for (const button of $$("#matrix-task [data-task]"))
    button.addEventListener("click", () => {
      state.matrixTask = button.dataset.task;
      press($("#matrix-task"), "data-task", state.matrixTask);
      renderMatrix();
    });
  $("#normalize-matrix").addEventListener("change", renderMatrix);
  for (const button of $$("#explanation-task [data-task]"))
    button.addEventListener("click", () =>
      busy(button, async () => {
        state.explanationTask = button.dataset.task;
        state.local = null;
        press($("#explanation-task"), "data-task", state.explanationTask);
        $("#explanation-result").replaceChildren(
          node(
            "div",
            "empty-state",
            "No local explanation computed for this task.",
          ),
        );
        await loadImportance();
      }),
    );
  $("#explanation-class").addEventListener("change", () => {
    state.local = null;
    renderImportance();
    $("#explanation-result").replaceChildren(
      node(
        "div",
        "empty-state",
        "No local explanation computed for this class.",
      ),
    );
    updateExport();
  });
  $("#explanation-row").addEventListener("change", () => {
    state.local = null;
    $("#explanation-result").replaceChildren(
      node(
        "div",
        "empty-state",
        "No local explanation computed for this connection.",
      ),
    );
    updateExport();
  });
  $("#compute-explanation").addEventListener("click", (event) =>
    busy(event.currentTarget, async () => {
      const row = explanationRows().find(
          (row) => row.id === Number($("#explanation-row").value),
        ),
        task = state.explanationTask,
        label = $("#explanation-class").value;
      if (!row) throw new Error("No connection is selected.");
      const data = await explainConnection(row, task, label);
      if (
        task !== state.explanationTask ||
        label !== $("#explanation-class").value ||
        row.id !== Number($("#explanation-row").value)
      )
        return;
      state.local = data;
      renderLocal($("#explanation-result"), data);
      updateExport();
    }),
  );
  for (const button of $$("[data-logsource]"))
    button.addEventListener("click", () =>
      busy(button, async () => {
        state.logSource = button.dataset.logsource;
        state.logs = null;
        press($("#log-source"), "data-logsource", state.logSource);
        $("#log-upload").hidden = state.logSource !== "upload";
        $("#refresh-logs").hidden = state.logSource !== "synthetic";
        if (state.logSource === "synthetic") await loadLogs();
        else {
          renderTraffic();
          if (state.logFile) await loadLogs();
        }
        updateExport();
      }),
    );
  $("#refresh-logs").addEventListener("click", (event) =>
    busy(event.currentTarget, async () => {
      state.seed++;
      await loadLogs();
    }),
  );
  $("#mask-addresses").addEventListener("change", async () => {
    try {
      await loadLogs();
    } catch (error) {
      notice(error.message, true);
    }
  });
  $("#log-file").addEventListener("change", async (event) => {
    try {
      const file = event.target.files[0];
      if (!file) return;
      if (file.size > state.meta.limits.bytes)
        throw new Error("The log exceeds the 2 MiB input limit.");
      state.logFile = file;
      await loadLogs();
    } catch (error) {
      notice(error.message, true);
    }
  });
  for (const selector of ["#log-search", "#log-filter"])
    $(selector).addEventListener(
      selector.includes("search") ? "input" : "change",
      () => {
        state.logLimit = 100;
        renderLogRows();
      },
    );
}
async function initialize() {
  icons();
  wireEvents();
  try {
    const [meta, reference] = await Promise.all([
      api("/api/bootstrap"),
      api("/api/reference"),
    ]);
    state.meta = meta;
    state.threshold = meta.threshold;
    $("#loading").hidden = true;
    setBatch(reference, "reference", "Reference sample");
    await navigate();
  } catch (error) {
    $("#loading").hidden = true;
    notice(`Preview could not load: ${error.message}`, true);
  }
}
initialize();
