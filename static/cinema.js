// Shared pieces of the "Neon picture house" design (see docs/design/).
"use strict";

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// The bulb frame round a sign must be a whole number of 18px bulbs both ways,
// so the bulbs run evenly round it. Width: 342px, or less on narrow screens;
// height: the board's natural height plus padding, rounded to whole bulbs
// (it may come up to SQUEEZE px short: the rows then just fill the board).
const BULB = 18;
const SQUEEZE = 14;  // rows may spill into the board's padding, as in the mockups
function sizeSign(sign) {
  const space = Math.min(342, document.documentElement.clientWidth - 18);
  sign.style.width = `${Math.floor(space / BULB) * BULB}px`;
  sign.style.height = "auto";
  const natural = sign.getBoundingClientRect().height;
  sign.style.height = `${Math.max(1, Math.ceil((natural - SQUEEZE) / BULB)) * BULB}px`;
}
function sizeSigns() {
  document.querySelectorAll(".sign").forEach(sizeSign);
}
addEventListener("resize", sizeSigns);
// Web fonts change the board's height once they arrive.
document.fonts?.ready.then(sizeSigns);

// A letter board: rows of [className, text]. Returns the .sign element.
function signBoard(rows, { tight = false } = {}) {
  const sign = el("div", "sign");
  const board = el("div", tight ? "board tight" : "board");
  for (const [className, text] of rows) board.append(el("p", className, text));
  sign.append(board);
  return sign;
}

// The reel stack: films [{state, content: Node}] and links [Node], one fewer.
// Film and link text are real list items in reading order; rims are drawn by
// CSS pseudo-elements, so screen readers skip them.
function reelStack(films, links) {
  const list = el("ol", "reels");
  list.style.setProperty("--n", films.length);
  films.forEach((film, i) => {
    const reel = el("li", `reel ${film.state}`);
    reel.style.setProperty("--i", i);
    const box = el("div", "reel-film");
    box.append(film.content);
    reel.append(box);
    list.append(reel);
    if (i < links.length) {
      const link = el("li", "reel-link");
      link.style.setProperty("--i", i);
      link.append(links[i]);
      list.append(link);
    }
  });
  return list;
}

// Label, title (a link if there's a URL) and year for a film inside a reel.
function filmText(film, label) {
  const frag = document.createDocumentFragment();
  if (label) frag.append(label instanceof Node ? label : el("div", "reel-label", label));
  const title = film.wikipedia_url ? el("a", "reel-title", film.title) : el("div", "reel-title", film.title);
  if (film.wikipedia_url) {
    title.href = film.wikipedia_url;
    title.target = "_blank";
    title.rel = "noopener";
  }
  frag.append(title);
  if (film.year) frag.append(el("div", "reel-year", String(film.year)));
  return frag;
}

function linkText(text, loading = false) {
  return el("p", loading ? "loading" : "", text);
}
