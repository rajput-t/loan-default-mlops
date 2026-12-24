"use strict";

// ─────────────────────────────────────────────
// Field definitions
// kind "count": whole-number stepper.  kind "slider": slider + typed input.
// scale converts API units to display units (0.25 → 25%).
// ─────────────────────────────────────────────
const GROUPS = [
  { id: "history",  title: "Payment history", note: "Last 2 years" },
  { id: "credit",   title: "Credit usage" },
  { id: "income",   title: "Income & debt" },
  { id: "personal", title: "About the applicant" },
];

const FIELDS = [
  { key: "NumberOfTimes90DaysLate", group: "history", kind: "count", min: 0, max: 99,
    label: "90+ days late", short: "Times 90+ days late", help: "Serious delinquencies" },
  { key: "NumberOfTime60_89DaysPastDueNotWorse", group: "history", kind: "count", min: 0, max: 99,
    label: "60–89 days late", short: "Times 60–89 days late", help: "Times past due, not worse" },
  { key: "NumberOfTime30_59DaysPastDueNotWorse", group: "history", kind: "count", min: 0, max: 99,
    label: "30–59 days late", short: "Times 30–59 days late", help: "Times past due, not worse" },

  { key: "RevolvingUtilizationOfUnsecuredLines", group: "credit", kind: "slider",
    label: "Credit card utilization", short: "Card utilization", help: "Card balances ÷ credit limits",
    scale: 100, min: 0, sliderMax: 100, inputMax: 100, step: 1, suffix: "%" },
  { key: "NumberOfOpenCreditLinesAndLoans", group: "credit", kind: "count", min: 0, max: 99,
    label: "Open credit lines & loans", short: "Open credit lines", help: "Cards, car loans, other credit" },
  { key: "NumberRealEstateLoansOrLines", group: "credit", kind: "count", min: 0, max: 99,
    label: "Mortgages & real-estate loans", short: "Real-estate loans", help: "Including home-equity lines" },

  { key: "MonthlyIncome", group: "income", kind: "slider",
    label: "Monthly income", short: "Monthly income", help: "Gross, before tax",
    min: 0, sliderMax: 25000, inputMax: null, step: 100, prefix: "$" },
  { key: "DebtRatio", group: "income", kind: "slider",
    label: "Debt-to-income ratio", short: "Debt-to-income", help: "Monthly debt payments ÷ gross income",
    scale: 100, min: 0, sliderMax: 200, inputMax: null, step: 1, suffix: "%" },

  { key: "age", group: "personal", kind: "slider", integer: true,
    label: "Age", short: "Age", help: "Years",
    min: 18, sliderMax: 100, inputMax: 100, step: 1 },
  { key: "NumberOfDependents", group: "personal", kind: "count", min: 0, max: 20,
    label: "Dependents", short: "Dependents", help: "Excluding the applicant" },
];
const FIELD_BY_KEY = Object.fromEntries(FIELDS.map(f => [f.key, f]));

// Sample applicants (same profiles as src/predict.py). "typical" is filled from /model-info.
const PRESETS = {
  low: {
    RevolvingUtilizationOfUnsecuredLines: 0.1, age: 45, NumberOfTime30_59DaysPastDueNotWorse: 0,
    DebtRatio: 0.2, MonthlyIncome: 8000, NumberOfOpenCreditLinesAndLoans: 6, NumberOfTimes90DaysLate: 0,
    NumberRealEstateLoansOrLines: 1, NumberOfTime60_89DaysPastDueNotWorse: 0, NumberOfDependents: 2,
  },
  medium: {
    RevolvingUtilizationOfUnsecuredLines: 0.45, age: 35, NumberOfTime30_59DaysPastDueNotWorse: 1,
    DebtRatio: 0.5, MonthlyIncome: 4500, NumberOfOpenCreditLinesAndLoans: 8, NumberOfTimes90DaysLate: 0,
    NumberRealEstateLoansOrLines: 1, NumberOfTime60_89DaysPastDueNotWorse: 1, NumberOfDependents: 1,
  },
  high: {
    RevolvingUtilizationOfUnsecuredLines: 0.95, age: 28, NumberOfTime30_59DaysPastDueNotWorse: 4,
    DebtRatio: 0.85, MonthlyIncome: 2500, NumberOfOpenCreditLinesAndLoans: 12, NumberOfTimes90DaysLate: 3,
    NumberRealEstateLoansOrLines: 0, NumberOfTime60_89DaysPastDueNotWorse: 2, NumberOfDependents: 3,
  },
  typical: null,
};

const RISK_TEXT = { LOW: "Low risk", MEDIUM: "Medium risk", HIGH: "High risk" };
const ICONS = {
  check: '<svg viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>',
  alert: '<svg viewBox="0 0 24 24"><path d="M12 6v7M12 17.5v.5"/></svg>',
  cross: '<svg viewBox="0 0 24 24"><path d="M7 7l10 10M17 7L7 17"/></svg>',
};
const RISK_ICON = { LOW: ICONS.check, MEDIUM: ICONS.alert, HIGH: ICONS.cross };

// ─────────────────────────────────────────────
// State
// ─────────────────────────────────────────────
const state = { ...PRESETS.medium };
const invalid = new Set();
const controls = {};
let policy = { low_risk_max: 0.15, approve_max: 0.40 };
let portfolioRate = 0.0668;
let lastResult = null;

// ─────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────
const $ = id => document.getElementById(id);

function h(tag, props = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) {
    if (kid == null || kid === false) continue;
    el.append(kid instanceof Node ? kid : String(kid));
  }
  return el;
}

const nf0 = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
const nf1 = new Intl.NumberFormat("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const nf3 = new Intl.NumberFormat("en-US", { minimumFractionDigits: 3, maximumFractionDigits: 3 });

function fmtProb(p) {
  if (p > 0 && p < 0.001) return "<0.1%";
  return `${nf1.format(p * 100)}%`;
}
function fmtPts(impact) {
  const pts = impact * 100;
  if (Math.abs(pts) < 0.05) return "0.0 pts";
  return `${pts > 0 ? "+" : "−"}${nf1.format(Math.abs(pts))} pts`;
}
function fmtCut(p) { return `${nf0.format(p * 100)}%`; }

function toDisplay(f, apiValue) {
  const v = f.scale ? apiValue * f.scale : apiValue;
  return Math.round(v * 100) / 100;
}
function toApi(f, displayValue) {
  return f.scale ? Number((displayValue / f.scale).toFixed(4)) : displayValue;
}
function fmtFieldValue(f, apiValue) {
  return `${f.prefix || ""}${nf0.format(toDisplay(f, apiValue))}${f.suffix || ""}`;
}

// ─────────────────────────────────────────────
// Form
// ─────────────────────────────────────────────
function buildForm() {
  const form = $("applicant-form");
  form.addEventListener("submit", e => e.preventDefault());

  for (const g of GROUPS) {
    const fields = FIELDS.filter(f => f.group === g.id).map(buildField);
    form.append(
      h("section", { class: "card group", "aria-labelledby": `group-${g.id}` },
        h("div", { class: "group-head" },
          h("h3", { id: `group-${g.id}`, text: g.title }),
          g.note ? h("span", { class: "muted small", text: g.note }) : null),
        h("div", { class: "group-fields" }, fields))
    );
  }
}

function buildField(f) {
  const id = `f-${f.key}`;
  const errId = `${id}-err`;
  const helpId = `${id}-help`;
  const typicalEl = h("span", { class: "typical" });
  const help = h("p", { class: "help", id: helpId }, f.help, typicalEl);
  const err = h("p", { class: "field-error", id: errId, hidden: true });
  const describedBy = `${helpId} ${errId}`;
  let field, setValue, preview;

  if (f.kind === "count") {
    const input = h("input", {
      id, type: "number", inputmode: "numeric", min: f.min, max: f.max, step: 1,
      "aria-describedby": describedBy,
    });
    const dec = h("button", { type: "button", "aria-label": `Decrease ${f.label}`, tabindex: "-1", text: "−" });
    const inc = h("button", { type: "button", "aria-label": `Increase ${f.label}`, tabindex: "-1", text: "+" });

    // preview: reflect a typed value in the other controls without rewriting the input
    preview = v => {
      dec.disabled = v <= f.min;
      inc.disabled = v >= f.max;
    };
    setValue = v => {
      input.value = v;
      preview(v);
    };
    const bump = d => {
      const next = Math.min(f.max, Math.max(f.min, (Number.isFinite(state[f.key]) ? state[f.key] : 0) + d));
      setInvalid(f, null);
      setValue(next);
      commit(f, next);
    };
    dec.addEventListener("click", () => bump(-1));
    inc.addEventListener("click", () => bump(1));
    input.addEventListener("input", () => onTyped(f, input.value));
    input.addEventListener("change", () => { if (!invalid.has(f.key)) setValue(state[f.key]); });

    field = h("div", { class: "field field-count" },
      h("div", { class: "field-head" },
        h("div", {}, h("label", { for: id, text: f.label }), help),
        h("div", { class: "stepper" }, dec, input, inc)),
      err);
  } else {
    const input = h("input", {
      id, type: "number", inputmode: "decimal", min: f.min, max: f.inputMax ?? null, step: f.step,
      "aria-describedby": describedBy,
    });
    const range = h("input", {
      type: "range", min: f.min, max: f.sliderMax, step: f.step,
      "aria-label": `${f.label} slider`, tabindex: "-1",
    });
    const tick = h("span", { class: "typical-tick", hidden: true });

    preview = displayValue => {
      const clamped = Math.min(f.sliderMax, Math.max(f.min, displayValue));
      range.value = clamped;
      range.style.setProperty("--fill", `${((clamped - f.min) / (f.sliderMax - f.min)) * 100}%`);
    };
    setValue = apiValue => {
      const d = toDisplay(f, apiValue);
      input.value = d;
      preview(d);
    };
    range.addEventListener("input", () => {
      const d = Number(range.value);
      setInvalid(f, null);
      input.value = d;
      preview(d);
      commit(f, toApi(f, d));
    });
    input.addEventListener("input", () => onTyped(f, input.value));
    input.addEventListener("change", () => { if (!invalid.has(f.key)) setValue(state[f.key]); });

    controls[f.key] = { tick };
    field = h("div", { class: "field" },
      h("div", { class: "field-head" },
        h("label", { for: id, text: f.label }),
        h("div", { class: "value-input" },
          f.prefix ? h("span", { class: "affix affix-pre", text: f.prefix }) : null,
          input,
          f.suffix ? h("span", { class: "affix affix-post", text: f.suffix }) : null)),
      h("div", { class: "range" }, range, tick),
      help, err);
  }

  controls[f.key] = { ...controls[f.key], field, err, setValue, preview, typicalEl };
  return field;
}

function onTyped(f, raw) {
  const display = raw.trim() === "" ? NaN : Number(raw);
  const max = f.kind === "count" ? f.max : f.inputMax;
  let problem = null;
  if (!Number.isFinite(display)) problem = "Enter a number";
  else if ((f.kind === "count" || f.integer) && !Number.isInteger(display)) problem = "Use a whole number";
  else if (display < f.min) problem = `Minimum is ${fmtFieldValue(f, toApi(f, f.min))}`;
  else if (max != null && display > max) problem = `Maximum is ${fmtFieldValue(f, toApi(f, max))}`;

  setInvalid(f, problem);
  if (problem) { scheduleScore(); return; }
  controls[f.key].preview(display);
  commit(f, toApi(f, display));
}

function setInvalid(f, message) {
  const c = controls[f.key];
  if (message) {
    invalid.add(f.key);
    c.field.dataset.invalid = "";
    c.err.textContent = message;
    c.err.hidden = false;
  } else {
    invalid.delete(f.key);
    delete c.field.dataset.invalid;
    c.err.hidden = true;
  }
}

function commit(f, apiValue) {
  state[f.key] = apiValue;
  setActivePreset(null);
  scheduleScore();
}

function applyValues(values) {
  for (const f of FIELDS) {
    state[f.key] = values[f.key];
    setInvalid(f, null);
    controls[f.key].setValue(values[f.key]);
  }
  scheduleScore(0);
}

function setActivePreset(name) {
  document.querySelectorAll("[data-preset]").forEach(b =>
    b.setAttribute("aria-pressed", String(b.dataset.preset === name)));
}

function wirePresets() {
  document.querySelectorAll("[data-preset]").forEach(btn => {
    btn.addEventListener("click", () => {
      const values = PRESETS[btn.dataset.preset];
      if (!values) return;
      applyValues(values);
      setActivePreset(btn.dataset.preset);
    });
  });
  document.querySelector("[data-preset='typical']").disabled = true; // enabled once /model-info loads
}

// ─────────────────────────────────────────────
// Scoring
// ─────────────────────────────────────────────
let scoreTimer, inflight, loadingTimer;

function scheduleScore(delay = 160) {
  updateCurl();
  clearTimeout(scoreTimer);
  scoreTimer = setTimeout(score, delay);
}

async function score() {
  const card = $("result-card");
  if (invalid.size) {
    showError("Fix the highlighted field to update the score.");
    return;
  }
  inflight?.abort();
  const controller = (inflight = new AbortController());
  clearTimeout(loadingTimer);
  loadingTimer = setTimeout(() => { card.dataset.loading = ""; }, 150);

  try {
    const res = await fetch("/explain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state),
      signal: controller.signal,
    });
    const body = await res.json().catch(() => null);
    if (!res.ok) throw new Error(apiErrorMessage(res.status, body));
    showError(null);
    renderResult(body);
  } catch (e) {
    if (e.name === "AbortError") return;
    showError(e instanceof TypeError
      ? "Can't reach the API. Is the server running?"
      : e.message);
  } finally {
    if (inflight === controller) {
      clearTimeout(loadingTimer);
      delete card.dataset.loading;
    }
  }
}

function apiErrorMessage(status, body) {
  if (status === 422 && Array.isArray(body?.detail)) {
    return body.detail.map(d => {
      const f = FIELD_BY_KEY[d.loc?.[d.loc.length - 1]];
      return `${f ? f.label : "Input"}: ${d.msg}`;
    }).join(" · ");
  }
  return typeof body?.detail === "string" ? `Scoring failed: ${body.detail}` : `Scoring failed (HTTP ${status})`;
}

function showError(message) {
  const el = $("result-error");
  el.hidden = !message;
  el.textContent = message || "";
}

// ─────────────────────────────────────────────
// Result rendering
// ─────────────────────────────────────────────
function scalePosition(p) {
  // Each band takes a third of the track; position is linear within a band.
  const { low_risk_max: lo, approve_max: hi } = policy;
  if (p < lo) return (p / lo) / 3;
  if (p < hi) return 1 / 3 + ((p - lo) / (hi - lo)) / 3;
  return 2 / 3 + ((p - hi) / (1 - hi)) / 3;
}

function renderResult(r) {
  lastResult = r;
  const p = r.default_probability;
  const card = $("result-card");
  card.dataset.state = "ready";

  $("prob-value").textContent = fmtProb(p);

  const chip = $("risk-chip");
  chip.hidden = false;
  chip.dataset.risk = r.risk_category;
  chip.querySelector(".risk-icon").innerHTML = RISK_ICON[r.risk_category];
  $("risk-label").textContent = RISK_TEXT[r.risk_category];

  const ratio = p / portfolioRate;
  $("prob-context").textContent =
    `${ratio >= 10 ? nf0.format(ratio) : nf1.format(ratio)}× the portfolio default rate of ${fmtProb(portfolioRate)}`;

  $("scale-marker").style.left = `${scalePosition(p) * 100}%`;

  const decision = $("decision");
  decision.hidden = false;
  const icon = decision.querySelector(".decision-icon");
  icon.dataset.risk = r.approve_loan ? "LOW" : "HIGH";
  icon.innerHTML = r.approve_loan ? ICONS.check : ICONS.cross;
  $("decision-title").textContent = r.approve_loan ? "Approve" : "Decline";
  $("decision-rule").textContent = r.approve_loan
    ? `Below the ${fmtCut(policy.approve_max)} decline threshold`
    : `At or above the ${fmtCut(policy.approve_max)} decline threshold`;

  renderDrivers(r);
  renderMini(r);
  updateMiniVisibility();
}

function renderDrivers(r) {
  const list = $("driver-list");
  const shown = r.drivers.filter(d => Math.abs(d.impact) >= 0.0005);
  const quiet = r.drivers.filter(d => Math.abs(d.impact) < 0.0005);
  const maxAbs = Math.max(0.01, ...shown.map(d => Math.abs(d.impact)));

  list.replaceChildren(...shown.map(d => {
    const f = FIELD_BY_KEY[d.feature];
    const up = d.impact > 0;
    const width = (Math.abs(d.impact) / maxAbs) * 50;
    const row = h("div", { class: "driver-row", role: "row", tabindex: "0" },
      h("div", { role: "cell" },
        h("div", { class: "driver-name", text: f.short }),
        h("div", { class: "driver-val", text: `${fmtFieldValue(f, d.value)} · typical ${fmtFieldValue(f, d.typical_value)}` })),
      h("div", { class: "diverge", role: "presentation" },
        h("div", { class: `diverge-bar ${up ? "up" : "down"}`, style: `width:${width}%` })),
      h("div", { class: "driver-impact", role: "cell", text: fmtPts(d.impact) }));

    attachTooltip(row, () => ({
      value: fmtPts(d.impact),
      color: up ? "var(--raises)" : "var(--lowers)",
      label: f.short,
      note: `With a typical value (${fmtFieldValue(f, d.typical_value)}), the score would be ${fmtProb(r.default_probability - d.impact)}`,
    }));
    return row;
  }));

  $("typical-factors").textContent =
    !shown.length ? "Every factor is at a typical applicant's value, so nothing pushes this score up or down."
    : quiet.length ? `No effect at these values: ${quiet.map(d => FIELD_BY_KEY[d.feature].short).join(", ")}.`
    : "";
}

function renderMini(r) {
  $("mini-prob").textContent = fmtProb(r.default_probability);
  $("mini-risk").textContent = RISK_TEXT[r.risk_category];
  $("mini-decision").textContent = r.approve_loan ? "Approve" : "Decline";
}

// ─────────────────────────────────────────────
// Tooltip (enhances values that are already visible in each row)
// ─────────────────────────────────────────────
const tooltip = $("tooltip");

function attachTooltip(el, content) {
  const show = (x, y) => {
    const c = content();
    tooltip.replaceChildren(
      h("strong", {}, h("span", { class: "tt-key", style: `background:${c.color}` }), c.value),
      h("span", { text: c.label }),
      c.note ? h("span", { class: "muted", text: c.note }) : null);
    tooltip.hidden = false;
    const { width, height } = tooltip.getBoundingClientRect();
    const left = Math.min(window.innerWidth - width - 8, x + 14);
    const top = y + 14 + height > window.innerHeight ? y - height - 10 : y + 14;
    tooltip.style.left = `${Math.max(8, left)}px`;
    tooltip.style.top = `${Math.max(8, top)}px`;
  };
  const hide = () => { tooltip.hidden = true; };
  el.addEventListener("pointermove", e => show(e.clientX, e.clientY));
  el.addEventListener("pointerleave", hide);
  el.addEventListener("focus", () => {
    const b = el.getBoundingClientRect();
    show(b.left + b.width * 0.4, b.bottom - 8);
  });
  el.addEventListener("blur", hide);
}

// ─────────────────────────────────────────────
// API snippet
// ─────────────────────────────────────────────
function updateCurl() {
  const body = JSON.stringify(state, null, 2).replace(/\n/g, "\n  ");
  $("curl-snippet").textContent =
    `curl -X POST ${location.origin}/predict \\\n` +
    `  -H "Content-Type: application/json" \\\n` +
    `  -d '${body}'`;
}

function wireCopy() {
  const btn = $("copy-curl");
  btn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText($("curl-snippet").textContent);
      btn.textContent = "Copied";
    } catch {
      getSelection().selectAllChildren($("curl-snippet"));
      btn.textContent = "Press Ctrl+C";
    }
    setTimeout(() => { btn.textContent = "Copy"; }, 1600);
  });
}

// ─────────────────────────────────────────────
// Model page
// ─────────────────────────────────────────────
function renderModelInfo(info) {
  policy = info.thresholds;
  portfolioRate = info.portfolio_default_rate;
  $("tick-low").textContent = fmtCut(policy.low_risk_max);
  $("tick-low").style.left = "33.333%";
  $("tick-high").textContent = fmtCut(policy.approve_max);
  $("tick-high").style.left = "66.667%";

  // Typical applicant: preset + per-field hints
  const typical = {};
  for (const feat of info.features) {
    const f = FIELD_BY_KEY[feat.feature];
    if (!f) continue;
    const rounded = Math.round(toDisplay(f, feat.typical_value));
    typical[f.key] = toApi(f, rounded);
    const c = controls[f.key];
    c.typicalEl.textContent = ` · typical ${fmtFieldValue(f, typical[f.key])}`;
    if (c.tick && rounded <= f.sliderMax) {
      c.tick.style.left = `${((rounded - f.min) / (f.sliderMax - f.min)) * 100}%`;
      c.tick.title = `Typical applicant: ${fmtFieldValue(f, typical[f.key])}`;
      c.tick.hidden = false;
    }
  }
  PRESETS.typical = typical;
  document.querySelector("[data-preset='typical']").disabled = false;

  const m = info.model;
  $("model-status").dataset.state = "ok";
  $("model-status-text").replaceChildren("Model online · ", h("code", { text: m.label }));
  $("model-subtitle").textContent = [
    m.run_name,
    m.version ? `${m.name} v${m.version}` : m.name,
    `alias @${m.alias}`,
    m.run_id ? `MLflow run ${m.run_id.slice(0, 8)}` : null,
  ].filter(Boolean).join(" · ");

  renderStats(info);
  renderExperiments(info.experiments);
  renderImportance(info.features);
  renderPolicy();
}

function renderStats(info) {
  const champ = info.experiments.find(e => e.is_champion);
  const row = $("stat-row");
  if (!champ) {
    row.replaceChildren(h("p", { class: "muted", text: "Experiment metrics are unavailable (MLflow runs could not be read)." }));
    return;
  }
  const lift = champ.pr_auc / info.portfolio_default_rate;
  const stats = [
    ["PR-AUC", champ.pr_auc, `${nf1.format(lift)}× a random model (${nf3.format(info.portfolio_default_rate)})`],
    ["Test ROC-AUC", champ.test_auc, "Held-out 20% test split"],
    ["Cross-validated ROC-AUC", champ.cv_auc, "5-fold, on the training split"],
    ["F1 (weighted)", champ.f1_weighted, "At the default 0.5 cut-off"],
  ];
  row.replaceChildren(...stats.map(([label, value, note]) =>
    h("div", { class: "card stat" },
      h("div", { class: "stat-label", text: label }),
      h("div", { class: "stat-value", text: value == null ? "—" : nf3.format(value) }),
      h("div", { class: "stat-note", text: note }))));
}

function renderExperiments(experiments) {
  const tbody = document.querySelector("#experiments-table tbody");
  if (!experiments.length) {
    tbody.replaceChildren(h("tr", {}, h("td", { colspan: 5, class: "muted", text: "No runs found." })));
    return;
  }
  const cols = ["pr_auc", "test_auc", "cv_auc", "f1_weighted"];
  const best = Object.fromEntries(cols.map(c => [c, Math.max(...experiments.map(e => e[c] ?? -1))]));
  tbody.replaceChildren(...experiments.map(e =>
    h("tr", { class: e.is_champion ? "is-champion" : null },
      h("td", {}, e.name, e.is_champion ? h("span", { class: "badge", text: "Champion" }) : null),
      cols.map(c => h("td", {
        class: `num${e[c] === best[c] ? " best" : ""}`,
        text: e[c] == null ? "—" : nf3.format(e[c]),
      })))));
}

function renderImportance(features) {
  const sorted = [...features].sort((a, b) => b.importance - a.importance);
  const max = sorted[0]?.importance || 1;
  $("importance-list").replaceChildren(...sorted.map(feat => {
    const f = FIELD_BY_KEY[feat.feature];
    const pct = `${nf1.format(feat.importance * 100)}%`;
    const row = h("div", { class: "bar-row", role: "row", tabindex: "0" },
      h("div", { class: "bar-name", role: "cell", text: f.short }),
      h("div", { class: "bar-track", role: "presentation" },
        h("div", { class: "bar-fill", style: `width:${(feat.importance / max) * 100}%` })),
      h("div", { class: "bar-value", role: "cell", text: pct }));
    attachTooltip(row, () => ({
      value: pct, color: "var(--accent)", label: f.label,
      note: `Typical applicant: ${fmtFieldValue(f, feat.typical_value)}`,
    }));
    return row;
  }));
}

function renderPolicy() {
  const { low_risk_max: lo, approve_max: hi } = policy;
  const rows = [
    ["LOW", `Below ${fmtCut(lo)}`, "Approve"],
    ["MEDIUM", `${fmtCut(lo)} – ${fmtCut(hi)}`, "Approve"],
    ["HIGH", `${fmtCut(hi)} and above`, "Decline"],
  ];
  $("policy-list").replaceChildren(...rows.map(([risk, range, decision]) => {
    const icon = h("span", { class: "policy-icon", "data-risk": risk });
    icon.innerHTML = RISK_ICON[risk];
    return h("li", {},
      icon,
      h("div", {},
        h("div", { class: "policy-band", text: RISK_TEXT[risk] }),
        h("div", { class: "policy-range muted small", text: `Default probability ${range.toLowerCase()}` })),
      h("span", { class: "policy-decision", text: decision }));
  }));
}

async function loadModelInfo() {
  try {
    const res = await fetch("/model-info");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    renderModelInfo(await res.json());
  } catch {
    $("model-status").dataset.state = "error";
    $("model-status-text").textContent = "API unreachable";
    $("model-subtitle").textContent = "Couldn't load model details from the API.";
  }
}

// ─────────────────────────────────────────────
// Tabs, theme, mini result
// ─────────────────────────────────────────────
function wireTabs() {
  const tabs = [...document.querySelectorAll("[role='tab']")];
  const select = (tab, focus) => {
    for (const t of tabs) {
      const on = t === tab;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      $(t.getAttribute("aria-controls")).hidden = !on;
    }
    if (focus) tab.focus();
    history.replaceState(null, "", tab.id === "tab-model" ? "#model" : location.pathname);
    updateMiniVisibility();
  };
  tabs.forEach((t, i) => {
    t.addEventListener("click", () => select(t));
    t.addEventListener("keydown", e => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        const next = tabs[(i + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
        select(next, true);
      }
    });
  });
  const fromHash = () => select($(location.hash === "#model" ? "tab-model" : "tab-assess"));
  window.addEventListener("hashchange", fromHash);
  if (location.hash === "#model") fromHash();
}

function wireTheme() {
  $("theme-toggle").addEventListener("click", () => {
    const root = document.documentElement;
    const current = root.dataset.theme
      || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const next = current === "dark" ? "light" : "dark";
    root.dataset.theme = next;
    localStorage.setItem("theme", next);
  });
}

let resultVisible = true;
function updateMiniVisibility() {
  const show = !resultVisible && lastResult && !$("panel-assess").hidden;
  $("mini-result").toggleAttribute("data-show", Boolean(show));
}
function wireMini() {
  new IntersectionObserver(([entry]) => {
    resultVisible = entry.isIntersecting;
    updateMiniVisibility();
  }, { threshold: 0.15 }).observe($("result-card"));
  $("mini-result").addEventListener("click", () =>
    $("result-card").scrollIntoView({ behavior: "smooth", block: "start" }));
}

// ─────────────────────────────────────────────
// Boot
// ─────────────────────────────────────────────
buildForm();
wirePresets();
wireCopy();
wireTabs();
wireTheme();
wireMini();
applyValues(state);
setActivePreset("medium");
loadModelInfo();
