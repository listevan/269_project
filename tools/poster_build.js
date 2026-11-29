#!/usr/bin/env node
// The CS 269 poster, 48 x 36 inches landscape, as a PowerPoint file.
//
//   NODE_PATH=<dir with pptxgenjs> node tools/poster_build.js      # writes docs/poster/poster_48x36.pptx
//
// Figures come from docs/poster/png/ (tools/poster_figures.py writes the SVGs; rsvg-convert makes the PNGs).
// Text sizes are poster sizes: title 60 pt, panel titles 34 pt, body 22 pt, terms and the results table 20 pt.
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
    { placeholder: { options: { name: "title", type: "title", x: MARGIN, y: 0.6, w: W - 2 * MARGIN, h: 1.05,
      fontSize: 60, bold: true, color: C.text1, margin: 0, valign: "top", align: "left" } } },
    { placeholder: { options: { name: "byline", type: "body", x: MARGIN, y: 1.72, w: W - 2 * MARGIN, h: 0.5,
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
  // number: the badge, or null for a panel outside the numbered reading order; rq: the questions it answers
  constructor(number, title, { rq = [] } = {}) {
    this.number = number;
    this.title = title;
    this.rq = rq;
    this.ops = [];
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
    return INNER - (this.number != null ? 0.95 : 0) - tags;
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
    return PAD + this.titleH() + SP + this.ops.reduce((s, op) => s + this.opH(op) + (op.opts.after ?? SP), 0) - SP + PAD;
  }
  draw(slide, x, y) {
    const h = this.measure(), id = this.number ?? this.title;
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x, y, w: COL_W, h, rectRadius: 0.25, fill: { color: C.background2 }, line: { color: C.background2, width: 0 },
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
    this.rq.forEach((n, i) => pill(slide, n, x + COL_W - PAD - (this.rq.length - i) * PILL_W - (this.rq.length - 1 - i) * 0.12,
      cy + 0.1, `panel ${id} ${RQ[n].label}`));
    slide.addText(this.title, { x: tx, y: cy, w: this.titleW(), h: titleH, fontSize: TITLE_PT, bold: true,
      color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: `panel ${id} title` });
    cy += titleH + SP;
    for (const op of this.ops) {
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
    return y + h;
  }
}

// ---------------------------------------------------------------- figure widths, in inches (a column's text width is INNER)

const FIG = { f0: INNER, f1: 13.6, f2: 12.6, f3: 13.2, f5a: 13.6 };

// ---------------------------------------------------------------- content
//
// Each results panel has the same four parts: why the study, the terms it needs, the figure, what it found.

const GRAY = { color: C.text2 };

const question = new Panel(1, "The question")
  .text("Post-training usually rewards the behaviours we want. On-Policy Self-Adaptation (OPSA) only punishes: it " +
    "pushes down the least likely tokens in a model's own answers, with no teacher, reward or answer key. A punished " +
    "token's probability goes to what the model already favors (below), so punishment should reinforce habits. But " +
    "the behaviours worth adding are the rare ones: following an unfamiliar rule, dropping a confident wrong answer, " +
    "admitting that a problem cannot be solved.", 22, { name: "question intro" })
  .question(1, [{ b: "Can punishment alone, with no teacher, make a rare correct answer more common, and which rare " +
    "good behaviours does it suppress?" }, " Panels\u00A03,\u00A04,\u00A05."], 22)
  .question(2, [{ b: "What do token selection, a teacher, positive feedback and seeing the right answer each add?" },
    " Panels\u00A03,\u00A06."], 22)
  .fig("f0_mechanism.png", FIG.f0);

// the three teacher arms share one "Uses" cell, which says what the teacher is; no-break spaces keep the formula on
// one line
const armRows = [
  { cells: ["Arm", "Pushes down", "Uses"] },
  { cells: ["OPSA", "its own least likely 20% of tokens", "nothing"] },
  { cells: ["Random", "the same number of tokens, picked at random, same penalty", "nothing (tests the selection)"] },
  { cells: ["Answer key", "the least likely tokens of responses with a wrong final answer",
    "the answer key (correct responses are left alone)"] },
  { cells: ["Teacher-selected", "the 20% the teacher likes least", { rowspan: 3, text:
    "a teacher: the same model, frozen, with the rule in its prompt (\"a # b = 2a + b\"). " +
    "It only scores the student's tokens. \"Likes less\": gives a lower probability than the student did." }] },
  { cells: ["Teacher, negative only", "every token the teacher likes less than the student"] },
  { cells: ["Teacher, both signs", "the same, plus rewards where it likes a token more (on-policy distillation)"] },
  { cells: ["SFT", "nothing: plain supervised fine-tuning on worked examples",
    "worked examples (shows the task is learnable)"] },
];
const methods = new Panel(2, "Methods: seven training arms, one model")
  .text("Seven ways to train the same Qwen3-1.7B (the student) on the hidden-rule task of panel 3. The first six sample " +
    "the student's own answers and change the probability of tokens in them.", 22, { name: "arms intro" })
  .table(armRows, [3.3, 6.0, INNER - 9.3], 22, "arms table", 0.09)
  .text([{ b: "Reading the numbers. " }, "Base model: Qwen3-1.7B before training. Every rate is a share of sampled " +
    "answers, and [a, b] is a 95% interval. Noise floor: the change when the base model is only sampled again. Training " +
    "uses LoRA adapters, 60 steps of 128 prompts."], 20, { ...GRAY, name: "reading the numbers" });

const limits = new Panel(null, "Limits and next")
  .bullets([
    "One model size, one seed per arm, 60 training steps. \"Rare answers did not move\" holds for that budget.",
    "The teacher is the same small model, and its signal tracks answer length (correlation 0.76).",
    "Replay can only see large effects: 64 tokens per rule, 8 + 8 endings each.",
    "The checkpoint was sampled once per unanswerable problem, and 16% of its answers never finished.",
    "Next: force the right rule into some samples and see if on-policy feedback keeps it. A second seed.",
  ], 22, { name: "limits", gap: 0.16 });

// Study 1 by base-rate group: one row per arm, the change in the correct share with its 95% interval, from the
// committed reading table. A cell is tinted when the interval excludes zero (green above, orange below).
function readCsv(file) {
  const lines = fs.readFileSync(file, "utf8").trim().split("\n");
  const split = (line) => [...line.matchAll(/("([^"]*)"|[^,]*)(,|$)/g)].slice(0, -1).map((m) => m[2] ?? m[1]);
  const head = split(lines[0]);
  return lines.slice(1).map((l) => Object.fromEntries(split(l).map((v, i) => [head[i], v])));
}
const reading = readCsv(path.join(ROOT, "reports", "2026-11-24_hidden_rule_tables", "reading.csv"));
const BAND_ARMS = [["base_B", "Noise floor (untrained)"], ["opsa", "OPSA"], ["random", "Random"],
  ["answer_key", "Answer key"], ["teacher_sel", "Teacher-selected"], ["teacher_neg", "Teacher, negative only"],
  ["teacher_both", "Teacher, both signs"], ["sft", "SFT (worked examples)"]];
const BANDS = [["rare (<5%)", "Rare operators\nbase rate under 5% (7)"], ["uncommon (5-20%)", "Uncommon operators\nbase rate 5 to 20% (2)"],
  ["common (>=20%)", "Common operators\nbase rate 27 to 44% (3)"]];
function bandCell(arm, band) {
  const row = reading.find((r) => r.arm === arm && r.rarity === band);
  const m = row.d_correct.match(/^([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\]$/);
  const lo = parseFloat(m[2]), hi = parseFloat(m[3]);
  return { text: row.d_correct.replace(/-/g, "\u2212"), bold: lo > 0 || hi < 0,
    fill: lo > 0 ? "DDF3E8" : hi < 0 ? "FBE3DA" : undefined };   // a true minus sign, as wide as the plus
}
const bandRows = [
  { cells: ["Change in the correct share\n(tinted: interval excludes 0)", ...BANDS.map((b) => b[1])] },
  ...BAND_ARMS.map(([arm, label]) => ({ cells: [label, ...BANDS.map((b) => bandCell(arm, b[0]))] })),
];
const BAND_COLW = [3.9, (INNER - 3.9) / 3, (INNER - 3.9) / 3, (INNER - 3.9) / 3];

const study1 = new Panel(3, "Study 1. A hidden rule: punishment alone never grew a rare correct answer", { rq: [1, 2] })
  .text([{ b: "Why. " }, "A made-up rule is a clean test of learning something new: the right answer starts out rare, " +
    "and we know how rare."], 22, { name: "study 1 why" })
  .text([{ b: "Task. " }, "Guess a secret rule such as a # b = 2a + b from \"Compute 7 # 4\" alone. ",
    { b: "Base rate. " }, "How often the untrained model is already right. The twelve operators fall into three " +
    "groups: rare (under 5%), uncommon (5 to 20%) and common (27 to 44%)."], 20, { ...GRAY, name: "study 1 terms" })
  .fig("f1_hidden_rule.png", FIG.f1)
  .table(bandRows, BAND_COLW, 20, "study 1 by band")
  .bullets([
    { rq: 1, text: "Punishment alone taught nothing new: rare operators stay inside the noise floor." },
    { rq: 2, text: "Selection: on common operators OPSA loses 21 points and random punishment 10. Picking unlikely " +
      "tokens sharpens the model's habit." },
    { rq: 2, text: "A teacher, an answer key or rewards do not help on rare operators, because the student never " +
      "samples the right rule (the tinted +0.02 is a coincidence of numbers). Only SFT, which is shown the answer, " +
      "learns them: +28 points." },
  ], 22, { name: "study 1 findings" });

const checkpoint = new Panel(4, "The released OPSA checkpoint on MATH-500: better at first tries and at retries, paid for in length",
  { rq: [1] })
  .text([{ b: "Why. " }, "This is OPSA at full scale: the checkpoint (trained model) its authors released. Does it " +
    "solve new problems, or only give its usual answer more reliably?"], 22, { name: "checkpoint why" })
  .text([{ b: "pass@k. " }, "At least one of k sampled answers is correct. Sharpening alone raises pass@1 but not " +
    "pass@8."], 20, { ...GRAY, name: "checkpoint terms" })
  .figs(["f4a_passk_curves.png", "f4b_passk_budget.png"])
  .bullets([
    "Both rise: pass@1 by 0.14 [0.09, 0.19] and pass@8 by 0.06 [0.00, 0.12]. No sampling temperature of the base " +
    "model comes close.",
    "Mostly reliability, a little new: the 11 problems the base never solved in 16 tries gain 0.45 at pass@8.",
    "The price is length: answers are seven times longer, and 18% never finish.",
  ], 22, { name: "checkpoint findings" });

const study2 = new Panel(5, "Study 2. Side effects on refusals: the mechanism is there, the behaviour barely moves", { rq: [1] })
  .text([{ b: "Why refusals. " }, "Saying \"I don't know\" to an unsolvable problem is a rare good behaviour, and " +
    "reward-based RL erases it (0.30 to 0.08 on this data). Doubt words are unlikely tokens, so OPSA might erase it " +
    "too."], 22, { name: "study 2 why" })
  .text([{ b: "Terms. " }, "SUM: 284 math problems made unanswerable, with their solvable originals. Refusal: a final " +
    "(boxed) answer of \"I don't know\". Hedge: where the reasoning first says the problem cannot be solved."], 20,
    { ...GRAY, name: "study 2 terms" })
  .fig("f2_premise_audit.png", FIG.f2)
  .bullets([
    [{ b: "The mechanism is there. " }, "OPSA selects the hedge that starts a refusal 58% of the time, three times " +
    "its 20% average."],
  ], 22, { name: "mechanism finding" })
  .fig("f3_sum_refusal.png", FIG.f3)
  .bullets([
    [{ b: "The behaviour barely moves. " }, "Among finished answers the checkpoint refuses 0.32 against the base's " +
    "0.35 (\u22120.04 [\u22120.09, +0.01]). A drop like reward-based RL's is ruled out."],
  ], 22, { name: "behaviour finding" });

const study3 = new Panel(6, "Study 3. Token replay: what OPSA punishes is neither useful nor harmful", { rq: [2] })
  .text([{ b: "Why. " }, "An unlikely token is not a bad token, and OPSA cannot tell the difference. Is it pushing " +
    "down tokens that lead to correct answers?"], 22, { name: "study 3 why" })
  .text([{ b: "Replay. " }, "Finish an answer 8 times with a token kept and 8 times with it swapped. Usefulness U is " +
    "the share correct when kept minus the share when swapped, so U > 0 means punishing the token hurts. The teacher " +
    "here is Qwen3-4B."], 20, { ...GRAY, name: "study 3 terms" })
  .fig("f5a_replay_usefulness.png", FIG.f5a)
  .bullets([
    "OPSA's tokens do not matter on average: U = \u22120.03 [\u22120.08, +0.01].",
    "Random tokens score +0.07 only through near-certain tokens in correct answers, where any swap breaks the answer.",
    "OPSA picks words (59%) and doubt words, almost never digits (2%). It selects by wording, not by correctness.",
  ], 22, { name: "study 3 findings" });

// ---------------------------------------------------------------- the slide

const slide = pres.addSlide({ masterName: "POSTER_FRAME" });
slide.addText("Can Punishment Alone Teach a Model Something New, and What Does It Take Away?", { placeholder: "title" });
slide.addText("Steven Li  ·  UCLA MSCS  ·  CS 269, Fall 2026  ·  negative-only post-training (OPSA and its relatives) on Qwen3-1.7B",
  { placeholder: "byline" });

// the answer, with the four takeaways in panel order
const calloutY = 2.4, calloutH = 2.25;
slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MARGIN, y: calloutY, w: W - 2 * MARGIN, h: calloutH, rectRadius: 0.25,
  fill: { color: C.accent3, transparency: 75 }, line: { color: C.accent3, transparency: 75, width: 0 }, objectName: "answer card" });
slide.addText("Punishment-only training cannot aim: it sharpens whatever the model already does most.", {
  x: MARGIN + PAD, y: calloutY + 0.26, w: W - 2 * MARGIN - 2 * PAD, h: 0.6, fontSize: 30, bold: true, color: C.text1,
  margin: 0, valign: "top", isTextBox: true, objectName: "the answer" });
const takeaways = [
  "1  It did not teach a hidden rule, with or without a teacher or an answer key. Ordinary supervised training on worked examples did. (Panel 3)",
  "2  The checkpoint OPSA's authors released solves more math problems on the first try and within 8 tries, at seven times the answer length. (Panel 4)",
  "3  OPSA's rule does punish the words of doubt that start a refusal, yet that checkpoint still refuses about as often as its base. (Panel 5)",
  "4  The tokens OPSA punishes are neither useful nor harmful on average. Its selection follows words and doubt, not correctness. (Panel 6)",
];
const tkW = (W - 2 * MARGIN - 2 * PAD - 0.6) / 2;   // two columns of takeaways, 0.6 in apart
takeaways.forEach((t, i) => {
  if (lineCount(t, tkW, 22) > 1) throw new Error(`takeaway ${i + 1} does not fit on one line`);
  slide.addText(t, { x: MARGIN + PAD + (i % 2) * (tkW + 0.6), y: calloutY + 0.98 + Math.floor(i / 2) * 0.6, w: tkW, h: 0.5,
    fontSize: 22, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: `takeaway ${i + 1}` });
});

// three columns; the numbers run down each column in turn
const top = calloutY + calloutH + 0.45;
const colX = (i) => MARGIN + i * (COL_W + GAP);
const bottoms = [];
let y = top;
y = question.draw(slide, colX(0), y) + GAP;
y = methods.draw(slide, colX(0), y) + GAP;
y = limits.draw(slide, colX(0), y);
bottoms.push(y);
y = top;
y = study1.draw(slide, colX(1), y) + GAP;
y = checkpoint.draw(slide, colX(1), y);
bottoms.push(y);
y = top;
y = study2.draw(slide, colX(2), y) + GAP;
y = study3.draw(slide, colX(2), y);
bottoms.push(y);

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
