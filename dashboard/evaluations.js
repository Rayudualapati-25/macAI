// The "Evaluations" view: test a model, see every result, and compare two runs.

import { get, post } from "./api.js";
import { rangeChart } from "./chart.js";
import { $, el, fill, fillOptions, percent, table, when } from "./dom.js";
import { caseProgress, currentEvaluation } from "./runs.js";

const CHART_ROWS = 10;
const HEADINGS = ["Compare", "Model", "Thinking", "Passed", "95% range", "Time per task", "Speed", "Repeats", "Date"];

export function createEvaluations({ attempt, refresh }) {
  let chosen = [];
  let followed = null;

  const details = (id) => attempt(async () => {
    const run = await get(`/evaluations/${encodeURIComponent(id)}`);
    const rows = run.results.map((r) => [
      el("span", { className: `badge ${r.passed ? "good" : "bad"}`, textContent: r.passed ? "Passed" : "Failed" }),
      r.case_id, r.trial, `${r.seconds} s`, r.detail, el("pre", {}, el("code", { textContent: r.output })),
    ]);
    fill($("#evaluation"), el("h2", { textContent: `${run.model}, ${when(run.started_at)}` }),
      el("div", { className: "scroll" }, table(["Result", "Task", "Repeat", "Time", "Problem", "Answer"], rows, "")));
    $("#evaluation").hidden = false;
    $("#evaluation").scrollIntoView({ block: "start" });
  });

  function choose(id, on) {
    chosen = on ? [...chosen, id] : chosen.filter((other) => other !== id);
    $("#compare").disabled = chosen.length !== 2;
  }

  function row(run) {
    const box = el("input", { type: "checkbox", checked: chosen.includes(run.id), onchange: (event) => choose(run.id, event.target.checked) });
    box.ariaLabel = `Compare ${run.model} from ${when(run.started_at)}`;
    return [
      box, el("button", { type: "button", className: "link", textContent: run.model, onclick: () => details(run.id) }), { true: "On", false: "Off" }[run.think] ?? "Default",
      `${run.passed} of ${run.total} (${percent(run.rate)})`, `${percent(run.low)} to ${percent(run.high)}`, `${run.median_seconds} s`,
      run.tokens_per_second ? `${run.tokens_per_second} tokens/s` : "", run.trials, when(run.started_at),
    ];
  }

  async function open() {
    const [runs, system] = await Promise.all([get("/evaluations"), get("/system")]);
    const models = system.installed_models.map((model) => model.name).filter((name) => !name.includes("embed"));
    fillOptions($("#evaluation-model"), [["", "Main model"], ...models.map((name) => [name, name])]);
    const current = runs.filter((run) => run.suite_version === runs[0].suite_version);
    const older = runs.length - current.length;
    $("#chart-note").textContent = runs.length
      ? `The dot is the share passed and the line its 95% range. If two lines overlap a lot, the difference may be chance.${older ? ` ${older} earlier evaluation(s) used other tasks and are only in the table.` : ""}`
      : "";
    fill($("#chart"), runs.length ? rangeChart(current.slice(0, CHART_ROWS)) : el("p", { className: "hint", textContent: "No evaluations yet." }));
    fill($("#evaluation-table"), table(HEADINGS, runs.map(row), "Run one above."));
  }

  $("#evaluation-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const think = { on: true, off: false }[$("#think").value] ?? null;
    attempt(async () => {
      await post("/runs", { kind: "evaluation", model: $("#evaluation-model").value || null, trials: Number($("#trials").value), think });
      await refresh();
    });
  });

  $("#compare").addEventListener("click", () => attempt(async () => {
    const [before, after] = [...chosen].sort();
    const result = await get(`/evaluations/compare/${encodeURIComponent(before)}/${encodeURIComponent(after)}`);
    const list = (tasks) => tasks.join(", ") || "none";
    fill($("#comparison"),
      el("p", {}, el("strong", { textContent: "Better in the newer one: " }), list(result.better)),
      el("p", {}, el("strong", { textContent: "Worse in the newer one: " }), list(result.worse)),
      el("p", { className: "hint", textContent: `${result.unchanged} unchanged. ${result.note}${result.same_suite ? "" : " The tasks themselves also changed in between."}` }));
  }));

  return {
    open,
    async update(runs) {
      const active = currentEvaluation(runs);
      const ended = followed && followed !== active?.id ? await get(`/runs/${followed}`) : null;
      if (ended) await open();
      if (active) $("#evaluation-state").textContent = active.status === "queued" ? "Waiting for the current run to finish." : caseProgress(await get(`/runs/${active.id}`));
      else if (ended) $("#evaluation-state").textContent = ended.error || ended.result.text || "Stopped, so nothing was saved.";
      followed = active?.id ?? null;
    },
  };
}
