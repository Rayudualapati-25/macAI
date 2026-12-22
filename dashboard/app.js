// Switches between views and keeps them up to date.

import { get } from "./api.js";
import { createApprovals } from "./approvals.js";
import { createAsk } from "./ask.js";
import { $ } from "./dom.js";
import { createEvaluations } from "./evaluations.js";
import { isOpen } from "./runs.js";
import { createSystem } from "./system.js";
import { createToday } from "./today.js";

const BUSY_MS = 1500;
const IDLE_MS = 8000;

let timer;

// Kept apart, so a successful background update does not wipe out the answer to something you did.
const problems = { action: "", update: "" };

async function report(source, action) {
  try {
    await action();
    problems[source] = "";
  } catch (error) {
    problems[source] = error.message;
  }
  const message = problems.action || problems.update;
  $("#problem").textContent = message;
  $("#problem").hidden = !message;
}

const attempt = (action) => report("action", action);

async function refresh() {
  const [runs, waiting] = await Promise.all([get("/runs"), get("/approvals")]);
  drawApprovals(waiting);
  await views[current()].update(runs);
  return runs.some(isOpen) || waiting.length > 0;
}

async function keepFresh() {
  clearTimeout(timer);
  let busy = false;
  await report("update", async () => { busy = await refresh(); });
  clearTimeout(timer);
  timer = setTimeout(keepFresh, busy ? BUSY_MS : IDLE_MS);
}

const drawApprovals = createApprovals((answer) => attempt(async () => {
  await answer();
  await refresh();
}));
const tools = { attempt, refresh: keepFresh };
const views = {
  ask: createAsk(tools),
  today: createToday(tools),
  evaluations: createEvaluations(tools),
  system: createSystem(tools),
};
const current = () => (location.hash.slice(1) in views ? location.hash.slice(1) : "ask");

async function openView() {
  const name = current();
  document.querySelectorAll("[data-view]").forEach((view) => { view.hidden = view.dataset.view !== name; });
  document.querySelectorAll("nav a").forEach((link) => {
    if (link.hash === `#${name}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  await report("update", () => views[name].open());
  await keepFresh();
}

async function showModelStatus() {
  const { ollama_online: online } = await get("/system");
  $("#model-status").textContent = online ? "Ollama is running" : "Ollama is off. Start it with: ollama serve";
}

addEventListener("hashchange", () => {
  if (location.hash.startsWith("#token=")) location.reload(); // a new link opened in this same tab
  else openView();
});
await openView();
await report("update", showModelStatus);
