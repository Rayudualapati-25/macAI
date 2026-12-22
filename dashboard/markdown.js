// Shows the Markdown that models write, as page elements. It never creates HTML from text.
// Only links to arXiv and DOI pages can be clicked. Others show their full address, because a
// model could have been tricked into writing a harmful one.

import { el } from "./dom.js";

const SAFE_LINK = /^https:\/\/(?:www\.)?(?:arxiv\.org|doi\.org)\//;
// Bold and italics only count around whole words, so that names like __init__.py, paths like src/*
// and formulas keep every character. The length limits keep very long lines fast.
const ADDRESS_PART = String.raw`(?:[^\s()<>]|\([^\s()<>]*\))`; // DOIs may contain a pair of brackets
const INLINE = new RegExp(
  [
    String.raw`\\(?<escaped>[\\\x60*_{}\[\]()#+\-.!<>|:])`,
    String.raw`(?<!\x60)(?<ticks>\x60{1,3})(?!\x60)(?<code>.{1,1000}?)(?<!\x60)\k<ticks>(?!\x60)`,
    String.raw`(?<![\w*])\*\*(?!\s)(?<strong>.{1,500}?)(?<!\s)\*\*(?![\w*])`,
    String.raw`(?<![^\s("'\[“‘—–*])(?<mark>[*_])(?![*_\s])(?<emphasis>.{0,500}?[^\s*_])\k<mark>(?![\w*_])`,
    String.raw`\[(?<label>(?:\\.|[^\]\\]){1,500})\]\((?<url>https?:\/\/${ADDRESS_PART}{1,2000})\)`,
    String.raw`(?<address>https:\/\/(?:arxiv|doi)\.org\/${ADDRESS_PART}{0,2000}(?<![.,;:]))`,
  ].join("|"), "g");

function link(label, url) {
  if (!SAFE_LINK.test(url)) return [...inline(label), ` (${url})`];
  return [el("a", { href: url, target: "_blank", rel: "noopener noreferrer" }, ...inline(label))];
}

function inlinePart({ escaped, code, strong, emphasis, label, url, address }) {
  if (escaped) return [escaped];
  if (code) return [el("code", { textContent: code })];
  if (strong) return [el("strong", {}, ...inline(strong))];
  if (emphasis) return [el("em", {}, ...inline(emphasis))];
  if (label) return link(label, url);
  return [el("a", { href: address, target: "_blank", rel: "noopener noreferrer", textContent: address })];
}

function inline(text) {
  const parts = [];
  let end = 0;
  for (const match of text.matchAll(INLINE)) {
    parts.push(text.slice(end, match.index), ...inlinePart(match.groups));
    end = match.index + match[0].length;
  }
  return [...parts, text.slice(end)].filter((part) => part !== "");
}

const FENCE = /^\s*(`{3,})[^`]*$/;
const HEADING = /^\s*(#{1,6})\s+(.*)$/;
const RULE = /^\s*([-*_])(?:\s*\1){2,}\s*$/;
const MARKER = /^\s*(?:[-*+]|(\d{1,9})[.)])\s+/;
const MAX_NESTING = 8;

const indentOf = (line) => line.match(/^\s*/)[0].length;
const cells = (line) => line.trim().replace(/^\||\|$/g, "").split(/(?<!\\)\|/).map((cell) => cell.trim().replaceAll("\\|", "|"));

function isTable(lines, at) {
  const [head, rule] = [cells(lines[at]), cells(lines[at + 1] ?? "")];
  return lines[at].includes("|") && head.length === rule.length && rule.every((cell) => /^:?-+:?$/.test(cell));
}

/** The line after the closing fence, which has at least as many backticks as the opening one. */
function endOfCode(lines, start) {
  const [, fence] = lines[start].replace(MARKER, "").match(FENCE);
  const closes = (line) => /^\s*`+\s*$/.test(line) && line.trim().length >= fence.length;
  let end = start + 1;
  while (end < lines.length && !closes(lines[end])) end += 1;
  return end + 1;
}

function readCode(lines, start) {
  const end = endOfCode(lines, start);
  const indent = indentOf(lines[start]);
  const code = lines.slice(start + 1, end - 1).map((line) => line.slice(Math.min(indent, indentOf(line))));
  return [el("pre", {}, el("code", { textContent: code.join("\n") })), end];
}

function readTable(lines, start) {
  let end = start + 2;
  while (end < lines.length && lines[end].includes("|")) end += 1;
  const row = (tag) => (line) => el("tr", {}, ...cells(line).map((cell) => el(tag, {}, ...inline(cell))));
  const body = el("tbody", {}, ...lines.slice(start + 2, end).map(row("td")));
  return [el("div", { className: "scroll" }, el("table", {}, el("thead", {}, row("th")(lines[start])), body)), end];
}

/** A list item owns every line that is indented deeper than its marker, and whole code blocks. */
function endOfItem(lines, start) {
  const outside = indentOf(lines[start]);
  let end = FENCE.test(lines[start].replace(MARKER, "")) ? endOfCode(lines, start) : start + 1;
  for (let at = end; at < lines.length;) {
    const blank = !lines[at].trim();
    if (!blank && indentOf(lines[at]) <= outside) break;
    at = FENCE.test(lines[at]) ? endOfCode(lines, at) : at + 1;
    if (!blank) end = at;
  }
  return end;
}

function readList(lines, start, nesting) {
  const number = lines[start].match(MARKER)[1];
  const continues = (line) => MARKER.test(line) && !RULE.test(line) && Boolean(line.match(MARKER)[1]) === Boolean(number);
  const items = [];
  let end = start;
  for (let at = start; at < lines.length && continues(lines[at]);) {
    end = endOfItem(lines, at);
    const first = lines[at].replace(MARKER, (marker) => " ".repeat(marker.length));
    items.push(el("li", {}, ...readBlocks([first, ...lines.slice(at + 1, end)], nesting + 1)));
    at = end;
    while (at < lines.length && !lines[at].trim()) at += 1;
  }
  return [number ? el("ol", { start: Number(number) }, ...items) : el("ul", {}, ...items), end];
}

function readParagraph(lines, start) {
  const ends = (at) => !lines[at].trim() || [FENCE, HEADING, RULE, MARKER].some((sign) => sign.test(lines[at])) || isTable(lines, at);
  let end = start + 1;
  while (end < lines.length && !ends(end)) end += 1;
  return [el("p", {}, ...inline(lines.slice(start, end).map((line) => line.trim()).join(" "))), end];
}

function readBlock(lines, at, nesting) {
  const heading = lines[at].match(HEADING);
  if (FENCE.test(lines[at])) return readCode(lines, at);
  if (heading) return [el(`h${Math.min(6, heading[1].length + 2)}`, {}, ...inline(heading[2])), at + 1];
  if (RULE.test(lines[at])) return [el("hr"), at + 1];
  if (isTable(lines, at)) return readTable(lines, at);
  if (MARKER.test(lines[at]) && nesting < MAX_NESTING) return readList(lines, at, nesting);
  return readParagraph(lines, at);
}

function readBlocks(lines, nesting) {
  const blocks = [];
  for (let at = 0; at < lines.length;) {
    if (lines[at].trim()) {
      const [block, end] = readBlock(lines, at, nesting);
      blocks.push(block);
      at = end;
    } else at += 1;
  }
  return blocks;
}

export function markdown(text) {
  const page = document.createDocumentFragment();
  page.append(...readBlocks(text.split(/\r?\n/), 0));
  return page;
}
