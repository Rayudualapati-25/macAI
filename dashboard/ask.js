// The "Ask" view: start something, follow it, and look back at earlier runs.

import { get, post } from "./api.js";
import { $, el, fill, fillOptions, onChange, when } from "./dom.js";
import { isOpen, runDetails, statusBadge } from "./runs.js";

export function createAsk({ attempt, refresh }) {
  let selected = null;

  const stop = (id) => attempt(async () => {
    await post(`/runs/${id}/stop`);
    await refresh();
  });
  const drawRun = onChange((run) => {
    $("#run").hidden = false;
    fill($("#run"), ...runDetails(run, { stop }));
  });
  const drawList = onChange((runs, open) => {
    const items = runs.map((run) =>
      el("li", {}, el("button", { type: "button", id: `open-${run.id}`, ariaCurrent: String(run.id === open), onclick: () => select(run.id) },
        statusBadge(run), el("span", { className: "title", textContent: run.title }),
        el("span", { className: "hint", textContent: when(run.created_at) }))));
    fill($("#runs"), ...(items.length ? items : [el("li", { className: "hint", textContent: "Nothing yet." })]));
  });

  function select(id) {
    selected = id;
    attempt(refresh);
  }

  const mode = () => $("input[name=mode]:checked").value;
  const showMode = () => {
    // A hidden part is also disabled, because its fields could otherwise block the form unseen.
    document.querySelectorAll("[data-mode]").forEach((part) => { part.hidden = part.disabled = part.dataset.mode !== mode(); });
  };
  const body = () => (mode() === "goal"
    ? { kind: "goal", goal: $("#goal").value, agent: $("#agent").value || null, review: $("#review").checked }
    : { kind: "literature", topic: $("#topic").value, papers: Number($("#papers").value), sort: $("#sort").value });

  $("#ask-form").addEventListener("change", showMode);
  $("#ask-form").addEventListener("submit", (event) => {
    event.preventDefault();
    attempt(async () => {
      const run = await post("/runs", body());
      $("#goal").value = "";
      $("#topic").value = "";
      select(run.id);
    });
  });
  $("#goal").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) $("#ask-form").requestSubmit();
  });
  showMode();

  return {
    async open() {
      const agents = await get("/agents");
      fillOptions($("#agent"), [["", "Choose for me"], ...agents.map(({ name }) => [name, name[0].toUpperCase() + name.slice(1)])]);
    },
    async update(runs) {
      selected ??= runs.find(isOpen)?.id ?? null;
      const wanted = selected;
      drawList(runs, wanted);
      if (!wanted) return;
      const run = await get(`/runs/${encodeURIComponent(wanted)}`);
      if (wanted === selected) drawRun(run); // another run may have been chosen in the meantime
    },
  };
}
