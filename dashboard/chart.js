// Two marks: a range chart (dot = share passed, line = 95% range) and a meter.

import { el, percent, when } from "./dom.js";

const TICKS = [0, 0.25, 0.5, 0.75, 1];

const settings = (run) => ({ true: "thinking on", false: "thinking off" })[run.think] ?? "default thinking";

function placed(node, left, width) {
  node.style.left = `${left * 100}%`;
  if (width !== undefined) node.style.width = `${width * 100}%`;
  return node;
}

function readout(run) {
  const line = (text) => el("div", { className: "hint", textContent: text });
  return [
    el("strong", { textContent: `${run.passed} of ${run.total} passed (${percent(run.rate)})` }),
    line(`95% range ${percent(run.low)} to ${percent(run.high)}`),
    line(`${run.model}, ${settings(run)}`),
    line(`${run.median_seconds} s per task${run.tokens_per_second ? `, ${run.tokens_per_second} tokens/s` : ""}`),
    line(when(run.started_at)),
  ];
}

export function rangeChart(runs) {
  const tooltip = el("div", { className: "tooltip", hidden: true });
  const hide = () => { tooltip.hidden = true; };
  const rows = runs.map((run) => {
    const plot = el("div", { className: "plot" },
      ...TICKS.map((tick) => placed(el("i", { className: "grid" }), tick)),
      placed(el("i", { className: "range" }), run.low, run.high - run.low),
      placed(el("i", { className: "dot" }), run.rate));
    const row = el("div", { className: "chart-row", tabIndex: 0, role: "img" },
      el("div", { className: "chart-label" }, el("span", { textContent: run.model }), el("span", { className: "hint", textContent: settings(run) })),
      plot);
    row.ariaLabel = `${run.model}, ${settings(run)}: ${run.passed} of ${run.total} passed, 95% range ${percent(run.low)} to ${percent(run.high)}`;
    const show = () => {
      tooltip.replaceChildren(...readout(run));
      tooltip.hidden = false;
      const space = chart.clientWidth - tooltip.offsetWidth;
      const wanted = plot.offsetLeft + run.rate * plot.clientWidth - tooltip.offsetWidth / 2;
      tooltip.style.left = `${Math.max(0, Math.min(space, wanted))}px`;
      tooltip.style.top = `${row.offsetTop + row.offsetHeight}px`;
    };
    row.addEventListener("pointerenter", show);
    row.addEventListener("focus", show);
    row.addEventListener("pointerleave", hide);
    row.addEventListener("blur", hide);
    return row;
  });
  const axis = el("div", { className: "chart-row axis", ariaHidden: "true" }, el("div"),
    el("div", { className: "plot" }, ...TICKS.map((tick) => placed(el("span", { textContent: percent(tick) }), tick))));
  const chart = el("div", { className: "chart" }, ...rows, axis, tooltip);
  return chart;
}

/** How full something is. The words beside it carry the same meaning as the color. */
export function meter(share, tone, label) {
  const bar = el("div", { className: `meter ${tone}`, role: "img" }, el("i"));
  bar.ariaLabel = label;
  bar.firstChild.style.width = percent(Math.max(0, Math.min(1, share)));
  return bar;
}
