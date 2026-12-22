// Shows one run: its tasks, the tools they used, and the answer.

import { duration, el, percent, when } from "./dom.js";
import { markdown } from "./markdown.js";

export const isOpen = (run) => run.status === "queued" || run.status === "running";
const canStop = (run) => isOpen(run) && !(run.kind === "brief" && run.status === "running");

/** The evaluation to follow: the running one, else the one that is next. Runs come newest first. */
export function currentEvaluation(runs) {
  const open = runs.filter((run) => run.kind === "evaluation" && isOpen(run));
  return open.find((run) => run.status === "running") ?? open.at(-1);
}

const STATUS = {
  queued: ["Waiting", "idle"],
  running: ["Working", "busy"],
  completed: ["Done", "good"],
  partial: ["Partly done", "warning"],
  failed: ["Failed", "bad"],
  stopped: ["Stopped", "idle"],
  interrupted: ["Interrupted by a restart", "warning"],
};
const TASK = { waiting: ["Waiting", "idle"], working: ["Working", "busy"], done: ["Done", "good"], failed: ["Failed", "bad"] };
const ENDED_TASK = { ...TASK, waiting: ["Not started", "idle"], working: ["Cut off", "idle"] };

const badge = ([text, tone]) => el("span", { className: `badge ${tone}`, textContent: text });
export const statusBadge = (run) => badge(run.stopping ? ["Stopping", "busy"] : STATUS[run.status]);

/** Rebuilds the state of every task from the events, in order. */
export function readTasks(events) {
  let tasks = [];
  let current = null;
  const change = (id, update) => { tasks = tasks.map((task) => (task.id === id ? { ...task, ...update(task) } : task)); };
  for (const { kind, data } of events) {
    if (kind === "planned") tasks = data.steps.map((step) => ({ ...step, state: "waiting", tools: [], note: "" }));
    else if (kind === "step_started") {
      current = data.id;
      change(current, () => ({ state: "working" }));
    } else if (kind === "tool") {
      const used = data.allowed ? data.tool : `${data.tool} (refused)`;
      change(current, (task) => ({ tools: task.tools.includes(used) ? task.tools : [...task.tools, used] }));
    } else if (kind === "step_finished") change(data.id, () => ({ state: data.ok ? "done" : "failed", note: data.note }));
  }
  return tasks;
}

function taskItem(task, labels) {
  return el("li", {},
    el("div", { className: "task" }, badge(labels[task.state]), el("span", { textContent: task.title }),
      el("span", { className: "hint", textContent: `${task.agent} agent` })),
    task.tools.length ? el("p", { className: "hint", textContent: `Used ${task.tools.join(", ")}` }) : null,
    task.note ? el("p", { className: "note", textContent: task.note }) : null);
}

export function caseProgress(run) {
  const cases = run.events.filter((event) => event.kind === "case").map((event) => event.data);
  if (!cases.length) return "Loading the model...";
  const { done, total } = cases.at(-1);
  return `${done} of ${total} tasks (${percent(done / total)}), ${cases.filter((c) => c.passed).length} passed so far`;
}

export function runDetails(run, { stop }) {
  const tasks = readTasks(run.events);
  const took = run.finished_at ? `, took ${duration(run.created_at, run.finished_at)}` : "";
  const progress = run.kind === "evaluation" && isOpen(run) ? caseProgress(run) : "";
  return [
    el("div", { className: "heading" },
      el("h2", { textContent: run.title }),
      canStop(run) ? el("button", { type: "button", id: "stop-run", textContent: "Stop", disabled: run.stopping, onclick: () => stop(run.id) }) : null),
    el("p", { className: "hint" }, statusBadge(run), ` Started ${when(run.created_at)}${took}`),
    run.stopping ? el("p", { className: "hint", textContent: "It stops when the model finishes its current reply." }) : null,
    progress ? el("p", { textContent: progress }) : null,
    tasks.length ? el("ol", { className: "tasks" }, ...tasks.map((task) => taskItem(task, isOpen(run) ? TASK : ENDED_TASK))) : null,
    run.error ? el("p", { className: "note", textContent: run.error }) : null,
    run.result.text ? el("div", { className: "text" }, markdown(run.result.text)) : null,
    run.result.files ? el("p", { className: "hint", textContent: `Saved as ${run.result.files.join(" and ")}` }) : null,
  ].filter(Boolean);
}
