// Runs the dashboard's modules in Node, with a small stand-in for the browser's page.
import assert from "node:assert/strict";
import { test } from "node:test";

class Element {
  constructor(tag) {
    Object.assign(this, { tag, id: "", value: "", hidden: false, disabled: false, children: [], listeners: {}, dataset: {} });
  }
  append(...items) { this.children = [...this.children, ...items]; }
  replaceChildren(...items) {
    this.children = items;
    if (items[0]?.tag === "option") this.value = items[0].value; // a browser goes back to the first choice
  }
  addEventListener(kind, listener) { this.listeners[kind] = listener; }
  contains(other) { return all(this).includes(other); }
  focus() { document.activeElement = this; }
}
const all = (node) => (node instanceof Element ? [node, ...node.children.flatMap(all)] : []);
const text = (node) => (node instanceof Element ? (node.textContent ?? "") + node.children.map(text).join("") : node);
const html = (node) => {
  if (!(node instanceof Element)) return node;
  const inside = (node.textContent ?? "") + node.children.map(html).join("");
  return node.tag ? `<${node.tag}${node.start > 1 ? ` start=${node.start}` : ""}>${inside}</${node.tag}>` : inside;
};

const page = {};
const replies = {};
Object.assign(globalThis, {
  Node: Element,
  location: { hash: "" },
  sessionStorage: { getItem: () => "token" },
  document: {
    activeElement: null,
    createElement: (tag) => new Element(tag),
    createDocumentFragment: () => new Element(""),
    querySelector: (selector) => (page[selector] ??= new Element(selector)),
    querySelectorAll: () => [],
    getElementById: (id) => Object.values(page).flatMap(all).find((node) => node.id === id) ?? null,
  },
  fetch: async (path) => ({ json: async () => ({ success: true, data: await replies[path.replace("/api", "")] }) }),
});

const { createApprovals } = await import("../dashboard/approvals.js");
const { createAsk } = await import("../dashboard/ask.js");
const { fillOptions } = await import("../dashboard/dom.js");
const { markdown } = await import("../dashboard/markdown.js");
const { currentEvaluation, runDetails } = await import("../dashboard/runs.js");
const { createToday } = await import("../dashboard/today.js");

const button = (node, label) => all(node).find((part) => part.tag === "button" && text(part).startsWith(label));

test("names, paths and formulas keep every character", () => {
  for (const line of [
    "Edit __init__.py and check __name__ == __main__.", "Look in src/*, tests/* now.", "Factor into $W^*$ and $H^*$.",
    "Use $\\mathbf{x}_{t}$ and $\\mathbf{y}_{t}$.", "x**2 + y**2 = z**2", "f(*args, **kwargs) and g(**options)", "2 * 3 * 4", "*p < 0.05, **p < 0.01",
  ]) assert.equal(text(markdown(line)), line);
});

test("emphasis, code and links", () => {
  for (const [line, shown] of [
    ["**Bold:** and *soft* and _soft_", "<strong>Bold:</strong> and <em>soft</em> and <em>soft</em>"],
    ["***both***, (*in brackets*)", "<strong><em>both</em></strong>, (<em>in brackets</em>)"],
    ["`a*b*c` and \\*plain\\*", "<code>a*b*c</code> and *plain*"],
    ["``a ` b`` and `open", "<code>a ` b</code> and `open"],
    ["[key]\\: text, arr[0]\\(x)", "[key]: text, arr[0](x)"],
    ["[Paper](https://arxiv.org/abs/1) [Bad](https://evil.test/x)", "<a>Paper</a> Bad (https://evil.test/x)"],
    ["<img src=x onerror=alert(1)>", "<img src=x onerror=alert(1)>"],
  ]) assert.equal(html(markdown(line)), `<p>${shown}</p>`);
});

test("addresses with brackets stay whole", () => {
  const doi = "https://doi.org/10.1016/S0022-2836(05)80360-2";
  for (const line of [`See ${doi}.`, `(See ${doi})`, `See [the paper](${doi}).`]) {
    assert.deepEqual(all(markdown(line)).filter((node) => node.tag === "a").map((node) => node.href), [doi]);
  }
});

test("tables", () => {
  const table = "<div><table><thead><tr><th>A</th><th>B</th></tr></thead><tbody><tr><td>1</td><td>2</td></tr></tbody></table></div>";
  assert.equal(html(markdown("Results:\n| A | B |\n|---|:-:|\n| 1 | 2 |\n\nDone")), `<p>Results:</p>${table}<p>Done</p>`);
  assert.equal(html(markdown("Use a | b\n---\nnext")), "<p>Use a | b</p><hr></hr><p>next</p>");
  assert.ok(html(markdown("| A | B |\n|---|---|\n| `x \\| y` | 1 |")).includes("<td><code>x | y</code></td><td>1</td>"));
});

test("lists", () => {
  for (const [lines, shown] of [
    ["1. Load\n\n2. Train\n\n3. Test", "<ol><li><p>Load</p></li><li><p>Train</p></li><li><p>Test</p></li></ol>"],
    ["1. Setup\n   - install\n   - configure\n2. Run",
      "<ol><li><p>Setup</p><ul><li><p>install</p></li><li><p>configure</p></li></ul></li><li><p>Run</p></li></ol>"],
    ["1. Run:\n   ```python\n   def f(*a, **k):\n       pass\n\n   ```\n2. Done",
      "<ol><li><p>Run:</p><pre><code>def f(*a, **k):\n    pass\n</code></pre></li><li><p>Done</p></li></ol>"],
    ["1. Run:\n```\nx = 1\n```\n2. Done",
      "<ol><li><p>Run:</p></li></ol><pre><code>x = 1</code></pre><ol start=2><li><p>Done</p></li></ol>"],
    ["- one\n  goes on\n\n  Second part\n- two\n\nAfter", "<ul><li><p>one goes on</p><p>Second part</p></li><li><p>two</p></li></ul><p>After</p>"],
  ]) assert.equal(html(markdown(lines)), shown);
});

test("code blocks", () => {
  assert.equal(html(markdown("````md\n```py\nx\n```\n````\nEnd")), "<pre><code>```py\nx\n```</code></pre><p>End</p>");
  assert.equal(html(markdown("```\ncut off")), "<pre><code>cut off</code></pre>");
  assert.equal(html(markdown("```x = 1``` is the line.\n\n## Next")), "<p><code>x = 1</code> is the line.</p><h4>Next</h4>");
});

test("very long or deeply nested text stays fast", () => {
  const started = performance.now();
  for (const part of [" *a", "[", "**a ", " _a", "- ", "`", "| "]) markdown(`${part.repeat(20000)}x`);
  assert.ok(performance.now() - started < 3000);
});

test("the running evaluation comes before the waiting one", () => {
  const run = (id, status, kind = "evaluation") => ({ id, status, kind });
  assert.equal(currentEvaluation([run("new", "queued"), run("old", "running"), run("goal", "running", "goal")]).id, "old");
  assert.equal(currentEvaluation([run("third", "queued"), run("second", "queued"), run("first", "completed")]).id, "second");
  assert.equal(currentEvaluation([run("first", "completed")]), undefined);
});

test("a run can be stopped unless it is a brief that has started", () => {
  const stops = (kind, status) => runDetails({ id: "r", title: "T", kind, status, events: [], result: {}, created_at: "2026-12-22" }, {})
    .some((part) => button(part, "Stop"));
  assert.deepEqual([stops("goal", "running"), stops("brief", "queued"), stops("brief", "running"), stops("goal", "completed")], [true, true, false, false]);
});

test("no task looks busy once its run has ended", () => {
  const steps = ["one", "two", "three"].map((id) => ({ id, title: id, agent: "general" }));
  const events = [["planned", { steps }], ["step_started", { id: "one" }], ["step_finished", { id: "one", ok: true, note: "" }], ["step_started", { id: "two" }]]
    .map(([kind, data]) => ({ kind, data }));
  const shown = (status) => runDetails({ id: "r", title: "T", kind: "goal", status, events, result: {}, created_at: "2026-12-22" }, {}).map(text).join(" ");
  assert.match(shown("running"), /Doneone.*Workingtwo.*Waitingthree/);
  assert.match(shown("stopped"), /Doneone.*Cut offtwo.*Not startedthree/);
});

test("a dropdown keeps its choice when it is filled again", () => {
  const select = new Element("select");
  fillOptions(select, [["", "Choose for me"], ["coding", "Coding"]]);
  select.value = "coding";
  fillOptions(select, [["", "Choose for me"], ["coding", "Coding"], ["research", "Research"]]);
  assert.equal(select.value, "coding");
  fillOptions(select, [["", "Choose for me"]]);
  assert.equal(select.value, "");
});

test("the approval buttons work again after an answer could not be sent", async () => {
  createApprovals(async () => {})([{ id: 1, agent: "coding", tool: "write_file", arguments_text: "{}", expires_at: 0 }]);
  const [refuse, allow] = ["Refuse", "Allow"].map((label) => button(page["#approvals"], label));
  assert.ok(refuse.disabled && allow.disabled, "a new request cannot be answered by accident");
  const answering = refuse.onclick();
  assert.ok(allow.disabled);
  await answering;
  assert.ok(!refuse.disabled && !allow.disabled);
});

const goal = (id) => ({ id, title: id, kind: "goal", status: "completed", events: [], result: { text: `answer ${id}` }, created_at: "2026-12-22" });

test("the chosen run stays, also when an earlier one answers late, and keeps the keyboard focus", async () => {
  page["input[name=mode]:checked"] = Object.assign(new Element("input"), { value: "goal" });
  const runs = [goal("run-1"), goal("run-2")];
  let ask;
  let refreshed;
  ask = createAsk({ attempt: (action) => action(), refresh: () => { refreshed = ask.update(runs); return refreshed; } });
  await ask.update(runs);
  let answerLate;
  replies["/runs/run-1"] = new Promise((resolve) => { answerLate = resolve; });
  replies["/runs/run-2"] = goal("run-2");
  button(page["#runs"], "Donerun-1").onclick();
  const late = refreshed;
  const second = button(page["#runs"], "Donerun-2");
  second.focus();
  second.onclick();
  await refreshed;
  answerLate(goal("run-1"));
  await late;
  assert.match(text(page["#run"]), /answer run-2/);
  assert.equal(document.activeElement, button(page["#runs"], "Donerun-2"));
  assert.notEqual(document.activeElement, second, "the list was drawn again");
});

test("a removed deadline goes back into the form, so that it can be corrected", async () => {
  Object.assign(replies, { "/deadlines": [{ title: "Papr", due: "2027-01-15", days_left: 24 }], "/deadlines/remove": {}, "/brief": null });
  const today = createToday({ attempt: (action) => action(), refresh: async () => {} });
  await today.open();
  await button(page["#deadlines"], "Remove").onclick();
  assert.deepEqual([page["#deadline-title"].value, page["#deadline-due"].value], ["Papr", "2027-01-15"]);
  assert.match(page["#deadline-state"].textContent, /Removed/);
});
