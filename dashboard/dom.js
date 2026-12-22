// Small helpers for building the page. Text is always set as text, never as HTML.

export const $ = (selector) => document.querySelector(selector);

export function el(tag, properties = {}, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children.filter((child) => child !== null && child !== undefined));
  return node;
}

/** Replaces what is inside a node. A focused button keeps the focus if the new content has it too. */
export function fill(node, ...children) {
  const focused = node.contains(document.activeElement) ? document.activeElement.id : "";
  node.replaceChildren(...children.filter(Boolean));
  if (focused) document.getElementById(focused)?.focus({ preventScroll: true });
}

/** Fills a dropdown with [value, text] pairs and keeps the current choice if it still exists. */
export function fillOptions(select, options) {
  const chosen = select.value;
  fill(select, ...options.map(([value, text]) => el("option", { value, textContent: text })));
  if (options.some(([value]) => value === chosen)) select.value = chosen;
}

export function table(headings, rows, emptyText) {
  if (!rows.length) return el("p", { className: "hint", textContent: emptyText });
  const head = el("tr", {}, ...headings.map((text) => el("th", { scope: "col", textContent: text })));
  const body = rows.map((cells) =>
    el("tr", {}, ...cells.map((cell) => el("td", {}, cell instanceof Node ? cell : String(cell ?? "")))));
  return el("table", {}, el("thead", {}, head), el("tbody", {}, ...body));
}

const dateTime = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });
export const when = (iso) => (iso ? dateTime.format(new Date(iso)) : "");
export const timeOf = (seconds) => new Date(seconds * 1000).toLocaleTimeString(undefined, { timeStyle: "short" });
export const percent = (share) => `${Math.round(share * 100)}%`;

export function duration(from, to) {
  const seconds = Math.max(0, Math.round((new Date(to) - new Date(from)) / 1000));
  return seconds < 60 ? `${seconds} s` : `${Math.floor(seconds / 60)} min ${seconds % 60} s`;
}

/** Calls draw only when the data changed, so buttons and text selections stay put between updates. */
export function onChange(draw) {
  let last;
  return (data, ...rest) => {
    const current = JSON.stringify([data, ...rest]);
    if (current === last) return;
    last = current;
    draw(data, ...rest);
  };
}
