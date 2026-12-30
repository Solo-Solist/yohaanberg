"use strict";
/* Without this file every page and form works. It adds the keys, new prices and the charts. */

const CHOSEN = ".tickets tbody.now";
const $ = (selector, root = document) => root.querySelector(selector);
const inField = (node) => node.matches("input, select, textarea");

// ----------------------------------------------------------------- the command line

const command = $("#q");

document.addEventListener("keydown", (event) => {
  if (event.isComposing || event.altKey || event.metaKey && event.key !== "k") return;
  if ((event.ctrlKey || event.metaKey) && event.key === "k") {
    event.preventDefault();
    command?.select();
    return;
  }
  if (event.ctrlKey) return;
  if (event.key === "Escape") {
    if (document.activeElement === command) command.value = "";
    document.activeElement.blur();
    return;
  }
  if (inField(event.target)) return;
  if (["/", "`"].includes(event.key)) {
    event.preventDefault();
    command?.focus();
  } else if (/^[a-z]$/i.test(event.key)) {
    command?.focus(); // and the letter goes there
  } else if (["ArrowDown", "ArrowUp"].includes(event.key) && $(".tickets .open")) {
    event.preventDefault();
    move(event.key === "ArrowDown" ? 1 : -1);
  } else if (event.key === "Enter" && !event.target.matches("a, button, summary")) {
    $(`${CHOSEN} [name=price]`)?.focus();
  }
});

// --------------------------------------------------------------------- the tickets

function choose(ticket) {
  $(CHOSEN)?.classList.remove("now");
  ticket.classList.add("now");
  ticket.scrollIntoView({ block: "nearest" });
}

function move(step) {
  const open = [...document.querySelectorAll(".tickets .open")];
  const at = open.findIndex((ticket) => ticket.classList.contains("now"));
  choose(open[Math.min(Math.max(at + step, 0), open.length - 1)]);
}

document.addEventListener("click", (event) => {
  const ticket = event.target.closest(".tickets .open");
  if (!ticket || event.target.closest(".entry")) return;
  event.preventDefault();
  choose(ticket);
  $("[name=price]", ticket).focus();
});

// ----------------------------------------------------------------------- the forms

document.addEventListener("input", (event) => {
  event.target.removeAttribute("data-now");
  event.target.closest("form")?.setAttribute("data-typed", "");
});
document.addEventListener("submit", (event) => {
  for (const button of event.target.querySelectorAll("button")) button.disabled = true;
});
// The page can come back from the memory of the browser, with its buttons as they were left.
window.addEventListener("pageshow", () => {
  for (const button of document.querySelectorAll("button:disabled")) button.disabled = false;
});

// ------------------------------------------------------------------ time and prices

const LATE = 90000; // milliseconds; the prices come once a minute
const minute = new Intl.DateTimeFormat("en-GB", { timeZone: "Asia/Kolkata", hour: "2-digit", minute: "2-digit" });
const main = $("#main");
const every = Number(document.body.dataset.refresh);
let ahead = 0; // of the clock of the server

function setClock() {
  const shown = $(".clock time");
  if (shown) ahead = Date.parse(shown.dateTime) - Date.now();
}

/* Nothing is taken away from under the trader: what is typed, selected or asked. */
const busy = () =>
  $("form[data-typed], [role=alert], details[open]:not([id])", main) ||
  document.activeElement?.closest("main form") ||
  !getSelection().isCollapsed;

async function look() {
  if (document.hidden || busy()) return;
  let page;
  try {
    const answer = await fetch(document.body.dataset.address, { headers: { Accept: "text/html" } });
    if (answer.status === 401) location.reload(); // which asks for a code
    if (!answer.ok) return;
    page = new DOMParser().parseFromString(await answer.text(), "text/html");
  } catch {
    return; // the header says how old the prices are
  }
  if (busy()) return;
  const chosen = $(CHOSEN)?.id;
  const notice = $("#main > .notice[role=status]");
  const open = [...main.querySelectorAll("details[open]")].map((details) => details.id);
  const reachable = () => [...main.querySelectorAll("a, button, summary, figure")];
  const focused = reachable().indexOf(document.activeElement);
  for (const part of ["bar", "clock", "tabs", "stops", "main"]) {
    document.getElementById(part).replaceChildren(...page.getElementById(part).childNodes);
  }
  if (notice) main.prepend(notice);
  for (const id of open) document.getElementById(id)?.setAttribute("open", "");
  const ticket = chosen && document.getElementById(chosen);
  if (ticket?.classList.contains("open")) choose(ticket);
  setClock();
  draw();
  if (focused >= 0) reachable()[focused]?.focus({ preventScroll: true });
}

function tick() {
  const now = Date.now() + ahead;
  for (const shown of document.querySelectorAll(".clock time")) shown.textContent = minute.format(now);
  for (const field of document.querySelectorAll("input[data-now]")) field.value = minute.format(now);
  const prices = $(".prices[data-at]");
  if (prices && now - Date.parse(prices.dataset.at) > LATE) {
    prices.textContent = `No new prices since ${minute.format(Date.parse(prices.dataset.at))}`;
    prices.classList.add("late");
    prices.removeAttribute("data-at");
  }
}

setClock();
if (every) {
  setInterval(look, every * 1000);
  setInterval(tick, 5000);
}

// ---------------------------------------------------------------------- the charts

const SVG = "http://www.w3.org/2000/svg";

function node(name, attributes, text) {
  const made = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) made.setAttribute(key, value);
  if (text !== undefined) made.textContent = text;
  return made;
}

/* Round numbers for the axis, three to six of them. */
function ticks(low, high) {
  const rough = (high - low) / 4;
  const size = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((times) => times * size).find((value) => value >= rough);
  const found = [];
  for (let i = Math.ceil(low / step); i * step <= high; i++) found.push(i * step);
  return [found, step];
}

function chart(figure) {
  const { form, points, axis, levels } = JSON.parse(figure.dataset.chart);
  const width = figure.clientWidth, height = figure.clientHeight;
  if (!width) return;
  const box = { left: 4, right: width - 62, top: 8, bottom: height - 22 };
  const values = points.map((point) => point[1]);
  // A level far away would press the curve flat: it is named at the edge instead.
  const [least, most] = [Math.min(...values, form === "percent" ? 0 : Infinity), Math.max(...values, form === "percent" ? 0 : -Infinity)];
  const near = levels.filter(([, value]) => value >= least - 1.5 * (most - least) - 1e-9 && value <= most + 1.5 * (most - least) + 1e-9);
  let low = Math.min(least, ...near.map((level) => level[1]));
  let high = Math.max(most, ...near.map((level) => level[1]));
  const room = (high - low || 1e-4) * 0.06;
  [low, high] = [low - room, high + room];
  const x = (i) => box.left + (i / (points.length - 1)) * (box.right - box.left);
  const y = (value) => box.bottom - ((value - low) / (high - low)) * (box.bottom - box.top);
  const [marks, step] = ticks(low, high);
  const places = form === "percent" ? Math.max(0, -Math.floor(Math.log10(step * 100) + 1e-9)) : Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  const write = (value, digits = places) => {
    const text = (form === "percent" ? 100 * Math.abs(value) : Math.abs(value)).toFixed(digits) + (form === "percent" ? "%" : "");
    return (value < 0 && /[1-9]/.test(text) ? "\u2212" : "") + text;
  };
  const svg = node("svg", { "aria-hidden": "true" });
  for (const value of marks) {
    const zero = form === "percent" && Math.abs(value) < step / 1e6;
    svg.append(node("line", { class: zero ? "zero" : "grid", x1: box.left, x2: box.right, y1: y(value), y2: y(value) }));
    if (!near.some((level) => Math.abs(y(level[1]) - y(value)) < 13)) svg.append(node("text", { x: box.right + 8, y: y(value) + 4 }, write(value)));
  }
  for (const [name, value] of near) {
    svg.append(node("line", { class: "level", x1: box.left, x2: box.right, y1: y(value), y2: y(value) }));
    svg.append(node("text", { x: box.right + 8, y: y(value) + 4 }, form === "percent" ? `${name} ${+(100 * value).toFixed(2)}%`.replace("-", "\u2212") : name));
  }
  const names = axis.length > 1 ? axis : [0, points.length - 1].map((i) => [i, points[i][0]]);
  let edge = -Infinity; // of the last name
  for (const [i, name] of names) {
    const half = 4 * name.length;
    const middle = Math.min(Math.max(x(i), box.left + half), box.right - half);
    if (middle - half < edge + 12) continue;
    svg.append(node("line", { class: "zero", x1: x(i), x2: x(i), y1: box.bottom, y2: box.bottom + 4 }));
    svg.append(node("text", { x: middle, y: height - 4, "text-anchor": "middle" }, name));
    edge = middle + half;
  }
  svg.append(node("path", { class: "curve", d: points.map((point, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(point[1]).toFixed(1)}`).join("") }));
  const cross = node("line", { class: "cross", y1: box.top, y2: box.bottom, visibility: "hidden" });
  const dot = node("circle", { r: 5, cx: x(points.length - 1), cy: y(values.at(-1)) });
  svg.append(cross, dot);
  const tip = document.createElement("div");
  tip.className = "tip";
  tip.hidden = true;
  figure.replaceChildren(svg, tip);
  figure.tabIndex = 0;
  let shown = points.length - 1;
  const show = (i) => {
    shown = Math.min(Math.max(i, 0), points.length - 1);
    const [name, value, more] = points[shown];
    const strong = document.createElement("b");
    strong.textContent = write(value, 2);
    tip.replaceChildren(strong, more ? `${more}, ${name}` : name);
    tip.hidden = false;
    for (const end of ["x1", "x2"]) cross.setAttribute(end, x(shown));
    cross.setAttribute("visibility", "visible");
    dot.setAttribute("cx", x(shown));
    dot.setAttribute("cy", y(value));
    tip.style.left = `${Math.min(Math.max(x(shown) - tip.offsetWidth / 2, 0), width - tip.offsetWidth)}px`;
  };
  const hide = () => {
    tip.hidden = true;
    cross.setAttribute("visibility", "hidden");
    dot.setAttribute("cx", x(points.length - 1));
    dot.setAttribute("cy", y(values.at(-1)));
  };
  figure.onpointermove = (event) => show(Math.round(((event.clientX - figure.getBoundingClientRect().left - box.left) / (box.right - box.left)) * (points.length - 1)));
  figure.onpointerleave = hide;
  figure.onfocus = () => show(points.length - 1);
  figure.onblur = hide;
  figure.onkeydown = (event) => {
    const steps = { ArrowLeft: -1, ArrowRight: 1, Home: -Infinity, End: Infinity }[event.key];
    if (steps === undefined) return;
    event.preventDefault();
    show(shown + steps);
  };
}

const draw = () => document.querySelectorAll(".chart").forEach(chart);
draw();
document.fonts?.ready.then(draw);
let wait;
window.addEventListener("resize", () => {
  clearTimeout(wait);
  wait = setTimeout(draw, 100);
});

// After a fill the price of the next ticket is typed: that is where the keys go.
if ($("#main > .notice[role=status]") && $(CHOSEN)) {
  choose($(CHOSEN));
  $(`${CHOSEN} [name=price]`).focus({ preventScroll: true });
}
// After a problem it is corrected.
const wrong = $("form[data-sent] :is([name=price], [name=reason])");
wrong?.select();
wrong?.closest("tbody").scrollIntoView({ block: "nearest" });
