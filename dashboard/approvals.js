// Requests from agents that need a person's answer.

import { post } from "./api.js";
import { $, el, fill, onChange, timeOf } from "./dom.js";

// A new request can appear just as you click, so its buttons start disabled for a moment.
const SETTLE_MS = 800;

function card(request, answered) {
  const lock = (locked) => buttons.forEach((button) => { button.disabled = locked; });
  const answer = async (approved) => {
    lock(true);
    try {
      await answered(() => post(`/approvals/${request.id}`, { approved }));
    } finally {
      lock(false); // the card is still here if the answer could not be sent
    }
  };
  const allow = el("button", { type: "button", disabled: true, textContent: "Allow once", onclick: () => answer(true) });
  const refuse = el("button", { type: "button", disabled: true, textContent: "Refuse", onclick: () => answer(false) });
  const buttons = [allow, refuse];
  setTimeout(() => lock(false), SETTLE_MS);
  return el("article", { className: "card approval" },
    el("h2", {}, `The ${request.agent} agent wants to use `, el("code", { textContent: request.tool })),
    el("pre", {}, el("code", { textContent: request.arguments_text })),
    el("p", { className: "hint", textContent: `Refused automatically if you do not answer by ${timeOf(request.expires_at)}.` }),
    el("div", { className: "row" }, refuse, allow));
}

export function createApprovals(answered) {
  return onChange((requests) => {
    document.title = requests.length ? "Your answer is needed - Personal AI" : "Personal AI";
    fill($("#approvals"), ...requests.map((request) => card(request, answered)));
  });
}
