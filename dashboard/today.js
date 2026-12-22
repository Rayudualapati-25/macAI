// The "Today" view: deadlines and the daily brief.

import { get, post } from "./api.js";
import { $, el, fill } from "./dom.js";
import { markdown } from "./markdown.js";
import { isOpen } from "./runs.js";

const inDays = (days) => ({ 0: "Today", 1: "Tomorrow" })[days] ?? `In ${days} days`;

export function createToday({ attempt, refresh }) {
  let wasWriting = false;

  async function open() {
    const [deadlines, brief] = await Promise.all([get("/deadlines"), get("/brief")]);
    const items = deadlines.map(({ title, due, days_left: days }) => {
      const button = el("button", { type: "button", className: "link", textContent: "Remove", onclick: () => remove(title, due) });
      button.ariaLabel = `Remove ${title}, due ${due}`;
      return el("li", {}, el("strong", { textContent: inDays(days) }), el("span", { textContent: title }), el("span", { className: "hint", textContent: due }), button);
    });
    fill($("#deadlines"), ...(items.length ? items : [el("li", { className: "hint", textContent: "None coming up." })]));
    fill($("#brief"), brief ? markdown(brief.text) : el("p", { className: "hint", textContent: "No brief yet." }));
  }

  const remove = (title, due) => attempt(async () => {
    await post("/deadlines/remove", { title, due });
    $("#deadline-title").value = title;
    $("#deadline-due").value = due;
    $("#deadline-state").textContent = `Removed "${title}". To correct or restore it, add it again here.`;
    await open();
  });

  $("#deadline-form").addEventListener("submit", (event) => {
    event.preventDefault();
    attempt(async () => {
      await post("/deadlines", { title: $("#deadline-title").value, due: $("#deadline-due").value });
      event.target.reset();
      $("#deadline-state").textContent = "";
      await open();
    });
  });
  $("#write-brief").addEventListener("click", () => attempt(async () => {
    await post("/runs", { kind: "brief" });
    await refresh();
  }));

  return {
    open,
    async update(runs) {
      const latest = runs.find((run) => run.kind === "brief");
      const writing = Boolean(latest && isOpen(latest));
      $("#write-brief").disabled = writing;
      $("#brief-state").textContent = writing ? "Collecting papers and project changes..."
        : latest?.status === "failed" ? "The last brief failed. Its run on the Ask page says why." : "";
      if (wasWriting && !writing) await open();
      wasWriting = writing;
    },
  };
}
