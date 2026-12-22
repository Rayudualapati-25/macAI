// The "System" view: memory, models, jobs, permissions and the log of tool use.

import { get } from "./api.js";
import { meter } from "./chart.js";
import { $, el, fill, table, when } from "./dom.js";

const tile = (label, value, ...rest) =>
  el("div", { className: "card tile" }, el("p", { className: "hint", textContent: label }), el("p", { className: "value", textContent: value }), ...rest);

function tiles({ hardware, ollama_online: online, loaded_models: loaded }) {
  const { total_memory_gb: total, estimated_available_memory_gb: free, memory_pressure_high: low } = hardware;
  const inUse = loaded.reduce((sum, model) => sum + model.size_vram_gb, 0);
  return [
    tile("Memory available", free === null ? "Unknown" : `${Math.round(free)} GB`,
      total && free !== null ? meter((total - free) / total, low ? "critical" : "normal", `${Math.round(total - free)} of ${total} GB in use`) : null,
      el("p", { className: "hint", textContent: low ? `Low. ${total} GB in total` : `of ${total} GB` })),
    tile("Disk space free", `${Math.round(hardware.disk_free_gib)} GB`, el("p", { className: "hint", textContent: `of ${Math.round(hardware.disk_total_gib)} GB` })),
    tile("Models in memory", online ? String(loaded.length) : "Ollama is off",
      el("p", { className: "hint", textContent: online ? (loaded.length ? `${loaded.map((m) => m.name).join(", ")} (${inUse.toFixed(1)} GB)` : "They load when needed") : "Start it with: ollama serve" })),
  ];
}

const WORK = { main: "Thinking and planning", fast: "Quick small jobs", embed: "Searching notes by meaning" };

function roleList({ roles, installed_models: installed, ollama_online: online }) {
  const has = (name) => installed.some((model) => model.name === name || model.name === `${name}:latest`);
  const describe = ({ role, wanted, used }) => {
    if (!online || has(wanted)) return wanted;
    return has(used) ? `${used}, because ${wanted} is not installed` : `${wanted} is not installed`;
  };
  return el("ul", { className: "roles" }, ...roles.map((entry) =>
    el("li", {}, el("strong", { textContent: WORK[entry.role] }), el("span", { textContent: describe(entry) }))));
}

function modelTable({ installed_models: installed, model_use: records }) {
  const use = records.filter((record) => record.successes);
  const names = [...new Set([...installed.map((m) => m.name), ...use.map((u) => u.chosen_model)])];
  const rows = names.map((name) => {
    const model = installed.find((m) => m.name === name);
    const calls = use.filter((u) => u.chosen_model === name);
    const total = calls.reduce((sum, u) => sum + u.successes, 0);
    const average = (key) => calls.reduce((sum, u) => sum + (u[key] ?? 0) * u.successes, 0) / total;
    return [name, model ? `${model.size_gb} GB` : "not installed", total || "", total ? `${average("avg_wall_seconds").toFixed(1)} s` : "",
      total && average("avg_decode_tok_s") ? `${average("avg_decode_tok_s").toFixed(0)} tokens/s` : ""];
  });
  return table(["Model", "Size", "Replies", "Average time", "Average speed"], rows, "Start Ollama to see your models.");
}

const twoDigits = (number) => String(number).padStart(2, "0");
function schedule({ trigger_type: type, trigger_config: config }) {
  if (type === "calendar") return `Daily at ${twoDigits(config.hour)}:${twoDigits(config.minute)}`;
  if (type === "interval") return `Every ${Math.round((config.seconds ?? config.interval_seconds ?? 0) / 60)} minutes`;
  return "When files change";
}

function jobTable({ jobs, recent }) {
  const last = (id) => recent.find((run) => run.job_id === id);
  return table(["Job", "Runs", "Turned on", "Last run"],
    jobs.map((job) => [job.job_id, schedule(job), job.installed ? "Yes" : "No", last(job.job_id) ? `${when(last(job.job_id).started_at)}: ${last(job.job_id).summary}` : "Never"]),
    "No jobs yet. Add the standard ones with: automate schedule seed");
}

const agentItem = ({ name, description, tools }) => el("details", {},
  el("summary", {}, el("strong", { textContent: name }), ` ${description}`),
  el("ul", { className: "tools" }, ...tools.map((tool) =>
    el("li", {}, el("code", { textContent: tool.name }), tool.asks_first ? el("span", { className: "badge warning", textContent: "Asks first" }) : null))));

export function createSystem() {
  return {
    async open() {
      const [system, jobs, agents, audit] = await Promise.all([get("/system"), get("/jobs"), get("/agents"), get("/audit")]);
      fill($("#tiles"), ...tiles(system));
      fill($("#models"), roleList(system), modelTable(system));
      fill($("#jobs"), jobTable(jobs));
      fill($("#agents"), ...agents.map(agentItem));
      fill($("#audit"), table(["Time", "Agent", "Tool", "Result", "Details"],
        audit.map((entry) => [when(entry.at), entry.agent, entry.tool, el("span", { className: `badge ${entry.allowed ? "good" : "bad"}`, textContent: entry.allowed ? "Allowed" : "Refused" }),
          entry.allowed ? entry.arguments : entry.reason]), "No tool has been used yet."));
    },
    async update() {},
  };
}
