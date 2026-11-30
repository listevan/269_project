#!/usr/bin/env node
// The CS 269 poster, 48 x 36 inches landscape, as a PowerPoint file.
//
//   NODE_PATH=<dir with pptxgenjs> node tools/poster_build.js      # writes docs/poster/poster_48x36.pptx
//
// Figures come from docs/poster/png/ (tools/poster_figures.py writes the SVGs; rsvg-convert makes the PNGs).
// Text sizes are poster sizes: title 80 pt, the answer 48 pt, panel titles 34 pt, body 22 pt, terms and the
// results table 20 pt.
// Text is measured with Calibri's glyph widths and wrapped the way PowerPoint wraps it, so every box is as tall
// as its text. The script prints each column's bottom edge; check the rendered poster after any text change.

const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const PNG = path.join(ROOT, "docs", "poster", "png");
const OUT = path.join(ROOT, "docs", "poster", "poster_48x36.pptx");
const APPLY_THEME = process.env.PPTX_APPLY_THEME; // path to the pptx skill's scripts/apply_theme.js, optional

const THEME = {
  name: "Punishment poster",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "0B0B0B", lt1: "FFFFFF", dk2: "52514E", lt2: "F4F4F1",
    accent1: "2A78D6", accent2: "EB6834", accent3: "86B6EF", accent4: "B5B4AE", accent5: "1BAF7A", accent6: "6250D6",
    hlink: "2A78D6", folHlink: "6250D6",
  },
};

const W = 48, H = 36, MARGIN = 1.0, GAP = 0.5;
const COLS = 3;
const COL_W = (W - 2 * MARGIN - (COLS - 1) * GAP) / COLS;
const PAD = 0.45;            // inside a panel card
const INNER = COL_W - 2 * PAD;
const SP = 0.18;             // space between items inside a panel

function pngRatio(file) {    // width / height, read from the PNG header
  const b = fs.readFileSync(path.join(PNG, file));
  return b.readUInt32BE(16) / b.readUInt32BE(20);
}

const pres = new pptxgen();
pres.defineLayout({ name: "POSTER", width: W, height: H });
pres.layout = "POSTER";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Steven Li";
pres.title = "Can Punishment Alone Teach a Model Something New, and What Does It Take Away?";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "POSTER_FRAME",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MARGIN, y: 0.55, w: W - 2 * MARGIN, h: 1.4,
      fontSize: 80, bold: true, color: C.text1, margin: 0, valign: "top", align: "left" } } },
    { placeholder: { options: { name: "byline", type: "body", x: MARGIN, y: 2.02, w: W - 2 * MARGIN, h: 0.5,
      fontSize: 26, color: C.text2, margin: 0, valign: "top", align: "left" } } },
  ],
});

// ---------------------------------------------------------------- measuring text
//
// Advance widths of Calibri in em for ASCII 32 to 126, regular and bold (read from Carlito, which has Calibri's
// metrics). A piece of text is a string, or a list of strings and { b: "a bold run" } items.

const ADV = {
  r: [0.226, 0.326, 0.401, 0.498, 0.507, 0.715, 0.682, 0.221, 0.303, 0.303, 0.498, 0.498, 0.25, 0.306, 0.252, 0.386, 0.507, 0.507, 0.507,
    0.507, 0.507, 0.507, 0.507, 0.507, 0.507, 0.507, 0.268, 0.268, 0.498, 0.498, 0.498, 0.463, 0.894, 0.579, 0.544, 0.533, 0.615, 0.488,
    0.459, 0.631, 0.623, 0.252, 0.319, 0.52, 0.42, 0.855, 0.646, 0.662, 0.517, 0.673, 0.543, 0.459, 0.487, 0.642, 0.567, 0.89, 0.519,
    0.487, 0.468, 0.307, 0.386, 0.307, 0.498, 0.498, 0.291, 0.479, 0.525, 0.423, 0.525, 0.498, 0.305, 0.471, 0.525, 0.229, 0.239, 0.455,
    0.229, 0.799, 0.525, 0.527, 0.525, 0.525, 0.349, 0.391, 0.335, 0.525, 0.452, 0.715, 0.433, 0.453, 0.395, 0.314, 0.46, 0.314, 0.498],
  b: [0.226, 0.326, 0.438, 0.498, 0.507, 0.729, 0.705, 0.233, 0.312, 0.312, 0.498, 0.498, 0.258, 0.306, 0.267, 0.43, 0.507, 0.507, 0.507,
    0.507, 0.507, 0.507, 0.507, 0.507, 0.507, 0.507, 0.276, 0.276, 0.498, 0.498, 0.498, 0.463, 0.898, 0.606, 0.561, 0.529, 0.63, 0.488,
    0.459, 0.637, 0.631, 0.267, 0.331, 0.547, 0.423, 0.874, 0.659, 0.676, 0.532, 0.686, 0.563, 0.473, 0.495, 0.653, 0.591, 0.906, 0.551,
    0.52, 0.478, 0.325, 0.43, 0.325, 0.498, 0.498, 0.3, 0.494, 0.537, 0.418, 0.537, 0.503, 0.316, 0.474, 0.537, 0.246, 0.255, 0.48,
    0.246, 0.813, 0.537, 0.538, 0.537, 0.537, 0.355, 0.399, 0.347, 0.537, 0.473, 0.745, 0.459, 0.474, 0.397, 0.344, 0.475, 0.344, 0.498],
};
const FIT = 1.03;            // widths are padded by 3%, so a renderer that spaces glyphs a little wider still fits
const LINE = 1.22;           // Calibri's line height as a multiple of the point size

function glyph(ch, bold) {
  const c = ch.charCodeAt(0);
  if (c === 0xa0) return ADV.r[0];
  if (c === 0x2212) return ADV.r[43 - 32];   // the minus sign is as wide as the plus
  return c >= 32 && c < 127 ? (bold ? ADV.b : ADV.r)[c - 32] : 0.6;
}
function runsOf(content, bold = false) {
  return (Array.isArray(content) ? content : [content]).map((r) =>
    typeof r === "string" ? { text: r, bold } : { text: r.b ?? r.text, bold: r.b !== undefined || !!r.bold || bold, color: r.color });
}
function lineCount(content, widthIn, pt, bold = false) {   // greedy wrap at spaces; "\n" starts a new line
  const maxW = (widthIn * 72) / pt, space = ADV.r[0] * FIT;
  let lines = 1, lineW = 0, wordW = 0;
  const endWord = () => {
    if (wordW === 0) return;
    if (lineW === 0) lineW = wordW;
    else if (lineW + space + wordW <= maxW) lineW += space + wordW;
    else { lines += 1; lineW = wordW; }
    wordW = 0;
  };
  for (const r of runsOf(content, bold)) {
    for (const ch of r.text) {
      if (ch === "\n") { endWord(); lines += 1; lineW = 0; }
      else if (ch === " ") endWord();
      else wordW += glyph(ch, r.bold) * FIT;
    }
  }
  endWord();
  return lines;
}
function textHeight(content, widthIn, pt, bold = false) {
  return (lineCount(content, widthIn, pt, bold) * pt * LINE) / 72;
}
function pptRuns(content, first = {}) {   // pptxgenjs runs; `first` holds the paragraph options, which go on run 0
  return runsOf(content).map((r, i) => ({ text: r.text, options: {
    ...(i === 0 ? first : {}), ...(r.bold ? { bold: true } : {}), ...(r.color ? { color: r.color } : {}) } }));
}

// ---------------------------------------------------------------- the two research questions, as tags

const RQ = { 1: { label: "RQ1", color: C.accent1 }, 2: { label: "RQ2", color: C.accent6 } };
const PILL_W = 1.1, PILL_H = 0.46;
function pill(slide, n, x, y, name) {
  slide.addText(RQ[n].label, { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: PILL_H / 2, x, y, w: PILL_W, h: PILL_H,
    fill: { color: RQ[n].color }, line: { color: RQ[n].color, width: 0 }, color: C.background1, bold: true, fontSize: 20,
    align: "center", valign: "middle", margin: 0, objectName: name });
}

// ---------------------------------------------------------------- tables: row heights follow the text

const CELL_PAD = 0.05;
function cellOf(c) { return typeof c === "string" ? { text: c } : c; }
function rowHeights(rows, colW, pt, pad = CELL_PAD) {
  rows[0].cells.map(cellOf).forEach((c, j) => {            // a heading wider than its column would break mid-word
    if (typeof c.text !== "string") return;
    const need = Math.max(...c.text.split(/\s+/).map((w) => [...w].reduce((t, ch) => t + glyph(ch, true), 0))) * FIT * pt / 72;
    if (need > colW[j] - 2 * pad) throw new Error(`column ${j} is too narrow for "${c.text}"`);
  });
  const lineH = (pt * LINE) / 72, heights = [], spans = [], below = colW.map(() => 0);
  rows.forEach((r, i) => {
    let j = 0, lines = 1;
    for (const c of r.cells.map(cellOf)) {
      while (below[j] > 0) j += 1;                           // a cell from a row above still covers this column
      const n = lineCount(c.text, colW[j] - 2 * pad, pt, i === 0 || !!c.bold);
      if (c.rowspan) { below[j] = c.rowspan; spans.push({ start: i, rows: c.rowspan, need: n * lineH + 2.2 * pad }); }
      else lines = Math.max(lines, n);
      j += 1;
    }
    heights.push(r.h ?? lines * lineH + 2.2 * pad);
    below.forEach((v, k) => { if (v > 0) below[k] = v - 1; });
  });
  for (const s of spans) {                                   // a merged cell taller than its rows stretches them evenly
    const have = heights.slice(s.start, s.start + s.rows).reduce((a, b) => a + b, 0);
    if (s.need > have) for (let k = s.start; k < s.start + s.rows; k += 1) heights[k] += (s.need - have) / s.rows;
  }
  return heights;
}

// ---------------------------------------------------------------- a panel: measure first, then draw a card behind

const TITLE_PT = 34, BULLET_IN = 0.25;   // a bullet's text starts 18 pt in
class Panel {
  // number: the badge, or null for a panel outside the numbered reading order; rq: the questions it answers;
  // wide: the card spans two columns, and right() starts its second half (each half is as wide as a column's text)
  constructor(number, title, { rq = [], wide = false } = {}) {
    this.number = number;
    this.title = title;
    this.rq = rq;
    this.wide = wide;
    this.ops = [];
    this.halves = [this.ops];
  }
  right() {
    this.ops = [];
    this.halves.push(this.ops);
    return this;
  }
  cardW() {
    return this.wide ? 2 * COL_W + GAP : COL_W;
  }
  text(content, pt, opts = {}) {
    this.ops.push({ kind: "text", content, pt, opts });
    return this;
  }
  // an item is a piece of text, or { rq, text } to open it with that question's tag
  bullets(items, pt, opts = {}) {
    const tagged = items.map((it) => (it.rq ? [{ text: `${RQ[it.rq].label}  `, bold: true, color: RQ[it.rq].color },
      ...runsOf(it.text)] : runsOf(it)));
    this.ops.push({ kind: "bullets", items: tagged, pt, opts });
    return this;
  }
  question(n, content, pt) {               // a research question: its tag, then its wording
    this.ops.push({ kind: "question", n, content, pt, opts: {} });
    return this;
  }
  fig(file, widthIn, opts = {}) {
    this.ops.push({ kind: "fig", file, widthIn, ratio: pngRatio(file), opts });
    return this;
  }
  figs(files) {
    this.ops.push({ kind: "figs", files, ratio: Math.min(...files.map(pngRatio)), opts: {} });
    return this;
  }
  table(rows, colW, pt, name, pad = CELL_PAD) {   // pad: the space inside each cell, in inches
    this.ops.push({ kind: "table", rows, colW, pt, name, pad, heights: rowHeights(rows, colW, pt, pad), opts: {} });
    return this;
  }
  titleW() {
    const tags = this.rq.length ? this.rq.length * (PILL_W + 0.12) + 0.2 : 0;
    return this.cardW() - 2 * PAD - (this.number != null ? 0.95 : 0) - tags;
  }
  titleH() {
    return Math.max(this.number != null ? 0.7 : 0, textHeight(this.title, this.titleW(), TITLE_PT, true));
  }
  opH(op) {
    if (op.kind === "text") return textHeight(op.content, INNER, op.pt);
    if (op.kind === "bullets") {
      const gap = op.opts.gap ?? 0.1;
      return op.items.reduce((s, it) => s + textHeight(it, INNER - BULLET_IN - 0.02, op.pt) + gap, 0) - gap;
    }
    if (op.kind === "question") return Math.max(PILL_H, textHeight(op.content, INNER - PILL_W - 0.2, op.pt));
    if (op.kind === "fig") return op.widthIn / op.ratio;
    if (op.kind === "figs") return (INNER - 0.4) / 2 / op.ratio;
    return op.heights.reduce((s, h) => s + h, 0);
  }
  measure() {
    const body = Math.max(...this.halves.map((ops) => ops.reduce((s, op) => s + this.opH(op) + (op.opts.after ?? SP), 0)));
    return PAD + this.titleH() + SP + body - SP + PAD;
  }
  draw(slide, x, y) {
    const h = this.measure(), id = this.number ?? this.title;
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x, y, w: this.cardW(), h, rectRadius: 0.25, fill: { color: C.background2 }, line: { color: C.background2, width: 0 },
      objectName: `panel ${id} card`,
    });
    let cy = y + PAD;
    const titleH = this.titleH(), tx = x + PAD + (this.number != null ? 0.95 : 0);
    if (this.number != null) {
      const badge = this.rq.length ? RQ[this.rq[0]].color : C.text2;   // results panels wear their question's colour
      slide.addShape(pres.shapes.OVAL, { x: x + PAD, y: cy + 0.02, w: 0.68, h: 0.68, fill: { color: badge },
        line: { color: badge, width: 0 }, objectName: `panel ${id} badge` });
      slide.addText(String(this.number), { x: x + PAD, y: cy + 0.02, w: 0.68, h: 0.68, fontSize: 26, bold: true,
        color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true,
        objectName: `panel ${id} number` });
    }
    this.rq.forEach((n, i) => pill(slide, n, x + this.cardW() - PAD - (this.rq.length - i) * PILL_W - (this.rq.length - 1 - i) * 0.12,
      cy + 0.1, `panel ${id} ${RQ[n].label}`));
    slide.addText(this.title, { x: tx, y: cy, w: this.titleW(), h: titleH, fontSize: TITLE_PT, bold: true,
      color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: `panel ${id} title` });
    cy += titleH + SP;
    this.halves.forEach((ops, j) => this.drawOps(slide, ops, x + j * (COL_W + GAP), cy));
    return y + h;
  }
  drawOps(slide, ops, x, cy) {
    for (const op of ops) {
      const oh = this.opH(op);
      if (op.kind === "text") {
        slide.addText(pptRuns(op.content), { x: x + PAD, y: cy, w: INNER, h: oh, fontSize: op.pt,
          color: op.opts.color ?? C.text1, margin: 0, valign: "top", isTextBox: true, objectName: op.opts.name ?? "text" });
      } else if (op.kind === "bullets") {
        const gap = op.opts.gap ?? 0.1;
        // the bullet and the space after it are paragraph options: they go on an item's first run only
        const runs = op.items.flatMap((it, i) => it.map((r, k) => ({ text: r.text, options: {
          ...(k === 0 ? { bullet: { indent: 18 }, paraSpaceAfter: gap * 72 } : {}),
          ...(r.bold ? { bold: true } : {}), ...(r.color ? { color: r.color } : {}),
          breakLine: k === it.length - 1 && i < op.items.length - 1 } })));
        slide.addText(runs, { x: x + PAD, y: cy, w: INNER, h: oh, fontSize: op.pt, color: C.text1, margin: 0,
          valign: "top", isTextBox: true, objectName: op.opts.name ?? "bullets" });
      } else if (op.kind === "question") {
        pill(slide, op.n, x + PAD, cy + ((op.pt * LINE) / 72 - PILL_H) / 2, `${RQ[op.n].label} tag`);
        slide.addText(pptRuns(op.content), { x: x + PAD + PILL_W + 0.2, y: cy, w: INNER - PILL_W - 0.2, h: oh,
          fontSize: op.pt, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: `${RQ[op.n].label} wording` });
      } else if (op.kind === "fig") {
        slide.addImage({ path: path.join(PNG, op.file), x: x + PAD + (INNER - op.widthIn) / 2, y: cy, w: op.widthIn, h: oh,
          objectName: op.file.replace(".png", "") });
      } else if (op.kind === "figs") {
        const fw = (INNER - 0.4) / 2;
        op.files.forEach((f, i) => slide.addImage({ path: path.join(PNG, f), x: x + PAD + i * (fw + 0.4), y: cy, w: fw,
          h: fw / pngRatio(f), objectName: f.replace(".png", "") }));
      } else if (op.kind === "table") {
        // a cell is a piece of text, or { text, fill, bold, rowspan }: fill tints it (in hex, since table fills are
        // hex-only); rowspan makes it span that many rows, and the rows below it then leave that cell out
        const rows = op.rows.map((r, i) => r.cells.map(cellOf).map((cell) => ({
          text: typeof cell.text === "string" ? cell.text : pptRuns(cell.text),
          options: { bold: i === 0 || !!cell.bold, fontSize: op.pt, color: i === 0 ? C.text2 : C.text1, valign: "top",
            fill: { color: cell.fill ?? (i === 0 ? C.background2 : C.background1) }, margin: op.pad,
            ...(cell.rowspan ? { rowspan: cell.rowspan } : {}) } })));
        slide.addTable(rows, { x: x + PAD, y: cy, w: INNER, colW: op.colW, rowH: op.heights,
          border: { type: "solid", color: THEME.colors.lt2, pt: 1.5 }, autoPage: false, objectName: op.name ?? "table" });
      }
      cy += oh + (op.opts.after ?? SP);
    }
  }
}

// ---------------------------------------------------------------- figure widths, in inches (a column's text width is INNER)

const FIG = { f0: INNER, f1: INNER, f2: INNER, f3: INNER, f5a: INNER, f5c: INNER };

// ---------------------------------------------------------------- content
//
// Each results panel has the same four parts: why the study, the terms it needs, the figure, what it found.
// Study 1 spans the two results columns (figure left, table and findings right); Studies 2 and 3 sit under it.

const GRAY = { color: C.text2 };

const question = new Panel(1, "Background and research questions")
  .text("Post-training, the fine-tuning of a pretrained language model, usually rewards the behaviors we want. " +
    "On-Policy Self-Adaptation (OPSA) [1] only punishes: the model answers questions, and the least likely tokens in " +
    "its own answers are pushed down, with no teacher, reward or answer key. Its authors report large gains, such as " +
    "13% to 49% on the AIME24 math benchmark for a 1.7B-parameter model.", 22, { name: "question intro" })
  .text("Punishing a token hands its probability to what the model already favors (below). That should reinforce " +
    "habits, not add new ones, so we ask two questions.", 22, { name: "question bridge" })
  .question(1, [{ b: "Can punishment alone make a rare correct answer more common, and which rare good behaviors " +
    "does it suppress? " }, "Post-training is known to charge a \"sharpening tax\" [2]: the first try gets better, " +
    "while answers the model used to reach only on some tries are lost. The behaviors worth adding are those rare " +
    "ones, like following an unfamiliar rule or admitting a problem cannot be solved."], 22)
  .question(2, [{ b: "What do token selection, an answer key, a teacher, rewards and worked examples each add? " },
    "An answer key says which answers are wrong, never the right one. A teacher is a copy of the model that was told " +
    "the rule. Rewards push tokens up as well as down. Worked examples show the right answer. Each is one arm of " +
    "Study 1 (panel 2)."], 22)
  .fig("f0_mechanism.png", FIG.f0);

// the three teacher arms share one "Uses" cell, which says what the teacher is; no-break spaces keep the formula on
// one line
const armRows = [
  { cells: ["Arm", "Pushes down", "Uses"] },
  { cells: ["OPSA", "its own least likely 20% of tokens", "nothing"] },
  { cells: ["Random", "the same number of tokens, picked at random", "nothing (tests the selection)"] },
  { cells: ["Answer key", "OPSA's rule, but only inside responses whose final answer is wrong; correct responses " +
    "are left alone", "an answer key that grades each response right or wrong. It never shows the right answer"] },
  { cells: ["Teacher-selected", "the 20% the teacher likes least", { rowspan: 3, text:
    "a teacher: the same model, frozen, with the rule in its prompt (\"a # b = 2a + b\"). " +
    "It only scores the student's tokens. \"Likes less\": gives a lower probability than the student did." }] },
  { cells: ["Teacher, negative only", "every token the teacher likes less than the student"] },
  { cells: ["Teacher, both signs", "the same, plus rewards where it likes a token more"] },
  { cells: ["SFT", "nothing: plain supervised fine-tuning on worked examples",
    "worked examples (shows the task is learnable)"] },
];
const methods = new Panel(2, "Methods: seven training arms, one model")
  .text("Seven ways to train the same small language model, Qwen3-1.7B (the student), on Study 1's hidden-rule " +
    "task. They answer RQ2: each changes OPSA in one or two ways. All but SFT change the probability of tokens in " +
    "the student's own answers.", 22,
    { name: "arms intro" })
  .table(armRows, [3.3, 5.6, INNER - 8.9], 22, "arms table", 0.08)
  .text([{ b: "Reading the numbers. " }, "Base model: Qwen3-1.7B before training. Every rate is a share of sampled " +
    "answers, and [a, b] is a 95% interval. Noise floor: the change when the base model is only sampled again. " +
    "Training: 60 steps of 128 prompts."], 20, { ...GRAY, name: "reading the numbers" });

const limits = new Panel(null, "Limits and next")
  .bullets([
    "One model size, one seed per arm, 60 training steps. \"Rare answers did not move\" holds for that budget.",
    "Study 1's teacher is the same small model, and its scores favor long answers (correlation 0.76).",
    "Study 3 swaps one token in the untrained model. It cannot see what builds up over training, and only large " +
    "effects show (64 tokens per method, 8 + 8 endings each).",
    "Study 2 compares a fully trained checkpoint, sampled once per problem. It does not isolate what punishing " +
    "doubt phrases does, and 16% of the checkpoint's responses hit the token limit.",
    "Next: force the right rule into some samples and see if feedback on the student's own answers keeps it. A " +
    "second seed.",
  ], 22, { name: "limits", gap: 0.16 });

// Study 1 by base-rate group: one row per arm, the change in the correct share (from the committed reading table;
// a cell is tinted when its 95% interval excludes zero, green above, orange below), and what the arm did to the
// answers. The intervals themselves are in the dot plot beside the table.
function readCsv(file) {
  const lines = fs.readFileSync(file, "utf8").trim().split("\n");
  const split = (line) => [...line.matchAll(/("([^"]*)"|[^,]*)(,|$)/g)].slice(0, -1).map((m) => m[2] ?? m[1]);
  const head = split(lines[0]);
  return lines.slice(1).map((l) => Object.fromEntries(split(l).map((v, i) => [head[i], v])));
}
const reading = readCsv(path.join(ROOT, "reports", "2026-11-24_hidden_rule_tables", "reading.csv"));
const BANDS = ["rare (<5%)", "uncommon (5-20%)", "common (>=20%)"];
function bandCell(arm, band) {
  const row = reading.find((r) => r.arm === arm && r.rarity === band);
  const m = row.d_correct.match(/^([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]$/);
  const v = parseFloat(m[1]), lo = parseFloat(m[2]), hi = parseFloat(m[3]);
  const text = Math.abs(v) < 0.005 ? "0.00" : (v > 0 ? "+" : "−") + Math.abs(v).toFixed(2);
  return { text, bold: lo > 0 || hi < 0, fill: lo > 0 ? "DDF3E8" : hi < 0 ? "FBE3DA" : undefined };
}
// what each arm did to the answers: reports/2026-11-24_hidden_rule.md (outcome shares, answer lengths, final
// rollouts), its audit of OPSA's rule, and reports/2026-11-29_teacher_selected_tokens.md for the teacher's tokens
const BAND_ARMS = [
  ["base_B", "Noise floor", "The base model sampled again. Changes this small are noise."],
  ["opsa", "OPSA", "More responses give no final answer (9% to 22%), and correct ones are punished most (left)."],
  ["random", "Random", "Mostly stops answering: 30% of responses give no final answer."],
  ["answer_key", "Answer key", "Answers shrink to one line asserting the usual reading (24 tokens, from 144). Helps " +
    "only where that reading is right."],
  ["teacher_sel", "Teacher-selected", "The teacher punishes the student's guessing words (\"the symbol represents a " +
    "specific binary operation\"), rarely its numbers. The student then states a made-up rule with confidence " +
    "(a + b + 1 for every symbol)."],
  ["teacher_neg", "Teacher, negative only", "The same: confident, made-up rules. Other wrong answers rise from 48% " +
    "to 89%."],
  ["teacher_both", "Teacher, both signs", "Stops guessing a rule per symbol: it reads almost every symbol as plain " +
    "addition, a\u00A0+\u00A0b (111 of 128 answers). Right for two common operators, wrong for the rest."],
  ["sft", "SFT", "Learns the rules: the only arm whose training text contains them."],
];
const bandRows = [
  { cells: ["Arm", "Rare", "Uncommon", "Common", "What it did to the answers"] },
  ...BAND_ARMS.map(([arm, label, did]) => ({ cells: [label, ...BANDS.map((b) => bandCell(arm, b)), did] })),
];
const BAND_COLW = [2.3, 1.0, 1.75, 1.45, INNER - 6.5];

const study1 = new Panel(3, "Study 1. A hidden rule: punishment alone never grew a rare correct answer",
  { rq: [1, 2], wide: true })
  .text([{ b: "Why. " }, "A made-up rule cleanly tests learning something new: the right answer starts rare, and we " +
    "know how rare."], 22, { name: "study 1 why" })
  .text([{ b: "Task. " }, "Guess a secret rule from \"Compute 7 # 4\" alone, here a # b = 2a + b. " +
    "Twelve rules, one symbol (operator) each. ", { b: "Base rate. " }, "How often the base model is already right. ",
    { b: "Rare" }, " operators (under 5%, 7 of them) have rules like 2a + b, a + 2b, ab + a. ",
    { b: "Uncommon" }, " (5 to 20%, 2): ab + 1, min(a, b). ",
    { b: "Common" }, " (27 to 44%, 3): a + b, a − b, |a − b|."], 20,
    { ...GRAY, name: "study 1 terms" })
  .fig("f1_hidden_rule.png", FIG.f1)
  .text([{ b: "Why common operators lose. " }, "They hold the correct answers there are to lose (the base model is " +
    "right on 37% of them, 1% of rare ones), and OPSA's rule falls hardest on correct answers: before training, the " +
    "tenth of answers it punishes most is 14% correct, the tenth it punishes least 5%. A correct guess here is an " +
    "uncommon one, so \"unlikely\" is a poor stand-in for \"wrong\"."], 22,
    { name: "study 1 why common operators lose" })
  .right()
  .text([{ b: "Change in the share of correct answers, " }, "tinted when its interval excludes zero. \"No final " +
    "answer\": the response does not end with one number in its answer box. The tinted +0.02 is a made-up rule " +
    "that fits a few items by chance."], 20,
    { ...GRAY, name: "study 1 table caption" })
  .table(bandRows, BAND_COLW, 20, "study 1 by band", 0.07)
  .bullets([
    { rq: 1, text: "Punishment alone taught nothing new: rare operators stay inside the noise floor. It can only " +
      "move probability among answers the student already gives, and the rare rules are almost never among them." },
    { rq: 2, text: "What each ingredient means. Selecting unlikely tokens aims the punishment at correct answers. An " +
      "answer key says what is wrong, so the student only commits to its usual reading. A teacher passes on its " +
      "confident style, not the rule it knows. Rewards reinforce what the student already writes. Only a target " +
      "that contains the rule (SFT) teaches it: what matters is the target, not the sign of the update." },
  ], 22, { name: "study 1 findings" });

const study2 = new Panel(4, "Study 2. Refusals are punished but stay", { rq: [1] })
  .text([{ b: "Why. " }, "Saying \"I don't know\" to an unsolvable problem is a good behavior, and training with " +
    "rewards cuts it (0.30 to 0.08 in prior work on this data). Doubt words are unlikely tokens, so OPSA might cut it " +
    "too."], 22, { name: "study 2 why" })
  .text([{ b: "Data. " }, "SUM, Synthetic Unanswerable Math [3]: 284 math problems rewritten so they cannot be " +
    "answered, each with its solvable original. ", { b: "Terms. " }, "Refusal: a final answer of \"I don't know\". " +
    "Doubt phrase: words in the reasoning saying the problem cannot be solved. Checkpoint: the trained model OPSA's " +
    "authors released."], 20, { ...GRAY, name: "study 2 terms" })
  .fig("f2_premise_audit.png", FIG.f2)
  .bullets([
    [{ b: "The rule aims at the doubt, not at the final answer. " }, "It punishes a doubt phrase 58% of the time, " +
    "three times its 20% average, and the final \"I don't know\" almost never (2%): by then the model has decided."],
  ], 22, { name: "mechanism finding" })
  .fig("f3_sum_refusal.png", FIG.f3)
  .bullets([
    [{ b: "Refusals stay: " }, "0.32 against the base's 0.35 among finished answers " +
    "(\u22120.04\u00A0[\u22120.09,\u00A0+0.01]). Being punished did not remove them, and the loss seen with reward " +
    "training (0.30 to 0.08) does not appear."],
    [{ b: "What changed is certainty and length. " }, "The checkpoint writes 31 doubt phrases per refusing answer " +
    "against 3.9, each near certain (median probability 1.0 against 0.64). Its answers are 9 times longer, 83% " +
    "repeat a passage (base 18%), and 13% never reach a final answer (base 1%). So the cost of punishment here is " +
    "answers that do not end, not lost refusals."],
  ], 22, { name: "behavior finding" });

const study3 = new Panel(5, "Study 3. OPSA's tokens do not decide the answer", { rq: [2] })
  .text([{ b: "Why. " }, "An unlikely token is not a bad token, and OPSA cannot tell the difference. Is it pushing " +
    "down tokens that lead to correct answers?"], 22, { name: "study 3 why" })
  .text([{ b: "Method. " }, "Token replay. The base model answers MATH-500 benchmark problems. Each method marks the " +
    "tokens it would punish, and 64 per method are replayed as below. ", { b: "Usefulness U" },
    " is the share of correct endings with the token kept minus the share with it swapped."], 20,
    { ...GRAY, name: "study 3 terms" })
  .fig("f5c_replay_method.png", FIG.f5c)
  .fig("f5a_replay_usefulness.png", FIG.f5a)
  .bullets([
    [{ b: "Keeping or swapping the token makes no difference: " }, "38% of endings are correct with it kept, 40% " +
    "with it swapped (U = \u22120.03 [\u22120.08, +0.01]). One token at a time, OPSA's punishments neither remove " +
    "mistakes nor destroy good steps."],
    [{ b: "OPSA marks unsure spots, not bad tokens. " }, "Its cutoff is a probability near 0.9, so at 50 or more of " +
    "its 64 spots any swap token would be punished too. Whatever the model writes where it is unsure is pushed down."],
    [{ b: "The tokens that decide an answer are the ones the model is sure of, and OPSA skips them. " }, "Random's " +
    "+0.07 comes from near-certain tokens: change the 5 in \"169 \u2212 144 = 25\" and all 8 endings are wrong. " +
    "Digits are 17% of all tokens but 2% of the tokens OPSA punishes. It punishes words (59% of its tokens, 33% of " +
    "all), and the 45 words we replayed do not decide the answer either. So it cannot correct a calculation."],
    [{ b: "The checkpoint's gain comes with a different way of writing. " }, "Its first try is right 82% of the time " +
    "on 100 MATH-500 problems (base 68%), in answers 7 times longer with 8 times the self-checking words per 1,000 " +
    "tokens. Cut off at the base model's 4,096-token limit it scores 34%: the gain is bought with length."],
  ], 22, { name: "study 3 findings" });

// ---------------------------------------------------------------- the slide

const slide = pres.addSlide({ masterName: "POSTER_FRAME" });
slide.addText("Can Punishment Alone Teach a Model Something New, and What Does It Take Away?", { placeholder: "title" });
slide.addText("Steven Li  ·  UCLA MSCS  ·  CS 269, Fall 2026  ·  negative-only post-training (OPSA and its relatives) on Qwen3-1.7B",
  { placeholder: "byline" });

// the answer, alone in its banner
const calloutY = 2.75, calloutH = 1.3;
slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MARGIN, y: calloutY, w: W - 2 * MARGIN, h: calloutH, rectRadius: 0.25,
  fill: { color: C.accent3, transparency: 75 }, line: { color: C.accent3, transparency: 75, width: 0 }, objectName: "answer card" });
slide.addText("Punishment-only training cannot aim: it sharpens whatever the model already does most.", {
  x: MARGIN + PAD, y: calloutY, w: W - 2 * MARGIN - 2 * PAD, h: calloutH, fontSize: 48, bold: true, color: C.text1,
  margin: 0, valign: "middle", isTextBox: true, objectName: "the answer" });

// setup down the left column; Study 1 across the two results columns; Studies 2 and 3 side by side under it
const top = calloutY + calloutH + 0.45;
const colX = (i) => MARGIN + i * (COL_W + GAP);
const bottoms = [];
let y = top;
y = question.draw(slide, colX(0), y) + GAP;
y = methods.draw(slide, colX(0), y) + GAP;
y = limits.draw(slide, colX(0), y);
bottoms.push(y);
y = study1.draw(slide, colX(1), top) + GAP;
bottoms.push(study2.draw(slide, colX(1), y));
bottoms.push(study3.draw(slide, colX(2), y));

slide.addText("[1] Ding and Zhang, On-Policy Self-Adaptation (OPSA), arXiv:2608.31046, 2026.   [2] Oh et al., the Sharpening " +
  "Tax, arXiv:2610.01509, 2026.   [3] The Hallucination Tax of Reinforcement Finetuning (the SUM data set), " +
  "arXiv:2505.13988, 2025.", { x: MARGIN, y: H - 0.85, w: W - 2 * MARGIN, h: 0.4, fontSize: 18, color: C.text2, margin: 0,
  valign: "top", isTextBox: true, objectName: "references" });

slide.addNotes("Poster for CS 269. Figures: docs/poster/*.svg, drawn by tools/poster_figures.py from the tables in reports/.");

// pptxgenjs writes paragraph properties before every run of a paragraph; PowerPoint wants them once, first
async function oneParagraphPropsEach(file) {
  const JSZip = require(require.resolve("jszip", { paths: [require.resolve("pptxgenjs")] }));
  const zip = await JSZip.loadAsync(fs.readFileSync(file));
  for (const name of Object.keys(zip.files).filter((n) => /^ppt\/slides\/slide\d+\.xml$/.test(n))) {
    const xml = await zip.file(name).async("string");
    zip.file(name, xml.replace(/<a:p>[\s\S]*?<\/a:p>/g, (p) => {
      let seen = false;
      return p.replace(/<a:pPr\b[^>]*?(?:\/>|>[\s\S]*?<\/a:pPr>)/g, (m) => (seen ? "" : ((seen = true), m)));
    }));
  }
  fs.writeFileSync(file, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await oneParagraphPropsEach(OUT);
  if (APPLY_THEME) {
    const { applyTheme } = require(APPLY_THEME);
    await applyTheme(OUT, THEME);
  }
  console.log(`wrote ${OUT}`);
  console.log(`columns start at y = ${top.toFixed(2)} in; bottoms: ${bottoms.map((b) => b.toFixed(2)).join(", ")} in; page height ${H} in, margin ${MARGIN}`);
})();
