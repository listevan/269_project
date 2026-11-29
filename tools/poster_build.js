#!/usr/bin/env node
// The CS 269 poster, 48 x 36 inches landscape, as a PowerPoint file.
//
//   NODE_PATH=<dir with pptxgenjs> node tools/poster_build.js      # writes docs/poster/poster_48x36.pptx
//
// Figures come from docs/poster/png/ (tools/poster_figures.py writes the SVGs; rsvg-convert makes the PNGs).
// Text sizes are poster sizes: title 60 pt, panel titles 34 pt, body 22 pt, setup lines and tables 19 to 20 pt.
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
function rowHeights(rows, colW, pt) {
  const lineH = (pt * LINE) / 72, heights = [], spans = [], below = colW.map(() => 0);
  rows.forEach((r, i) => {
    let j = 0, lines = 1;
    for (const c of r.cells.map(cellOf)) {
      while (below[j] > 0) j += 1;                           // a cell from a row above still covers this column
      const n = lineCount(c.text, colW[j] - 2 * CELL_PAD, pt, i === 0 || !!c.bold);
      if (c.rowspan) { below[j] = c.rowspan; spans.push({ start: i, rows: c.rowspan, need: n * lineH + 2.2 * CELL_PAD }); }
      else lines = Math.max(lines, n);
      j += 1;
    }
    heights.push(r.h ?? lines * lineH + 2.2 * CELL_PAD);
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
  table(rows, colW, pt, name) {
    this.ops.push({ kind: "table", rows, colW, pt, name, heights: rowHeights(rows, colW, pt), opts: {} });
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
            fill: { color: cell.fill ?? (i === 0 ? C.background2 : C.background1) }, margin: CELL_PAD,
            ...(cell.rowspan ? { rowspan: cell.rowspan } : {}) } })));
        slide.addTable(rows, { x: x + PAD, y: cy, w: INNER, colW: op.colW, rowH: op.heights,
          border: { type: "solid", color: THEME.colors.lt2, pt: 1.5 }, autoPage: false, objectName: op.name ?? "table" });
      }
      cy += oh + (op.opts.after ?? SP);
    }
    return y + h;
  }
}

// ---------------------------------------------------------------- content

const GRAY = { color: C.text2 };

const question = new Panel(1, "The question")
  .text("Post-training, the fine-tuning applied to a pretrained model, normally rewards the behaviours we want. A few " +
    "recent methods get their improvements from punishment alone. On-Policy Self-Adaptation (OPSA) samples a model's own " +
    "answers and pushes down the probability of the least likely tokens in them, with no teacher, reward or reference " +
    "answer. Punishing an unlikely token hands its probability to the choices the model already favors (schematic " +
    "below), so these methods should mainly reinforce existing habits. Yet the behaviours post-training aims at are the " +
    "rare ones: following an unfamiliar rule, dropping a confident wrong answer, admitting that a problem cannot be " +
    "solved.", 22, { name: "question intro" })
  .question(1, [{ b: "Can punishment-only training without a teacher make an initially rare correct answer more common, " +
    "and which rare good behaviours does it suppress along the way?" }, " Panels 3, 4 and 5."], 22)
  .question(2, [{ b: "What do token selection, a teacher's information, positive feedback and exposure to the right " +
    "answer each add?" }, " Panels 3 and 6."], 22)
  .fig("f0_mechanism.png", 12.5);

// the three teacher arms share one "Uses" cell, which says what the teacher is; no-break spaces keep the formula on
// one line
const armRows = [
  { cells: ["Arm", "Pushes down", "Uses"] },
  { cells: ["OPSA", "its own least likely 20% of tokens; the penalty (0.5 to 1.0) is larger where the model is less certain",
    "nothing"] },
  { cells: ["Random", "the same number of tokens drawn at random, same penalty", "nothing; tests whether the selection matters"] },
  { cells: ["Answer key", "the least likely tokens of responses whose final answer is wrong; same number and penalty as OPSA",
    "the answer key: every response is graded, and correct ones are left alone"] },
  { cells: ["Teacher-selected", "the 20% the informed teacher likes least, OPSA's penalty", { rowspan: 3, text:
    "a teacher: the same Qwen3-1.7B, frozen, with the rule's definition in its prompt " +
    "(\"a # b = 2a + b\"). It writes nothing and only scores each token of the student's " +
    "response. \"Likes less\": a lower probability than the student gave." }] },
  { cells: ["Teacher, negative only", "every token the teacher likes less than the student"] },
  { cells: ["Teacher, both signs", "rewards and penalties: on-policy distillation; shows what positive feedback adds"] },
  { cells: ["SFT (supervised fine-tuning)", "nothing: ordinary training toward worked demonstrations",
    "demonstrations (definition, computation, answer); shows the task is learnable"] },
];
const methods = new Panel(2, "Methods: seven training arms, one model")
  .text("An arm is one training recipe. All seven start from the same Qwen3-1.7B, called the student, and train it on " +
    "the hidden-rule task of panel 3 for 60 steps of 128 prompts. The first six are on-policy: the student writes " +
    "answers, and the arm changes the probability of tokens in those answers.", 20, { name: "arms intro" })
  .table(armRows, [3.1, 6.2, INNER - 9.3], 19, "arms table")
  .text([{ b: "Reading the numbers. " }, "The base model is Qwen3-1.7B before any training. Answers are sampled " +
    "(temperature 1.0), so every rate is a share of sampled answers. Square brackets hold a 95% bootstrap interval. The " +
    "noise floor is the change seen when the base model is simply sampled a second time, so a change that small is " +
    "sampling noise. Training updates LoRA adapters (small added weight matrices) and leaves the original weights " +
    "frozen. OPSA's token choice follows its released code: the lowest 20% of log-probabilities in each pool of 16 " +
    "responses."], 20, { ...GRAY, name: "reading the numbers" });

const limits = new Panel(null, "Limits and next")
  .bullets([
    "One model size (1.7B), one seed per arm, one learning rate, 60 training steps. \"Rare answers did not move\" is a " +
    "statement about that budget.",
    "The teacher is the same small model with the rule in its prompt, and its signal tracks response length " +
    "(correlation 0.76).",
    "Token replay is sized for large effects only: 64 tokens per rule, 8 + 8 endings each.",
    "On the unanswerable problems the released checkpoint was sampled once per problem with a 16,384-token limit, the " +
    "base model eight times with 4,096. 16% of the checkpoint's responses were still unfinished.",
    "Next: force the correct rule into some sampled answers and see whether on-policy feedback keeps it. Run Study 1's " +
    "trained models through Study 2. Repeat OPSA and the both-sign teacher with a second seed.",
  ], 20, { name: "limits" });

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
  return { text: row.d_correct, bold: lo > 0 || hi < 0, fill: lo > 0 ? "DDF3E8" : hi < 0 ? "FBE3DA" : undefined };
}
const bandRows = [
  { cells: ["Change in the correct share\n(tinted: interval excludes zero)", ...BANDS.map((b) => b[1])] },
  ...BAND_ARMS.map(([arm, label]) => ({ cells: [label, ...BANDS.map((b) => bandCell(arm, b[0]))] })),
];
const BAND_COLW = [3.6, (INNER - 3.6) / 3, (INNER - 3.6) / 3, (INNER - 3.6) / 3];

const study1 = new Panel(3, "Study 1. A hidden rule: punishment alone never grew a rare correct answer", { rq: [1, 2] })
  .text([{ b: "Why. " }, "Post-training is meant to add behaviours a model rarely shows. A made-up rule is a clean " +
    "test: the correct answer starts out rare, and we can measure how rare."], 22, { name: "study 1 why" })
  .text([{ b: "Task. " }, "Twelve made-up operators with a secret definition each, such as a # b = 2a + b. The prompt " +
    "only asks \"Compute 7 # 4\", so the model must guess the rule. ",
    { b: "Base rate. " }, "How often the untrained model already answers an operator correctly. The operators form " +
    "three groups: rare (base rate under 5%, 7 operators), uncommon (5 to 20%, 2) and common (27 to 44%, 3). Rare " +
    "operators are the test of learning something new."], 20, { ...GRAY, name: "study 1 setup" })
  .fig("f1_hidden_rule.png", 10.8)
  .table(bandRows, BAND_COLW, 19, "study 1 by band")
  .bullets([
    { rq: 1, text: "Punishment alone taught nothing new: on rare operators OPSA and random punishment stay inside the " +
      "noise floor, and on common ones they lose 21 and 10 points." },
    { rq: 2, text: "Selection is what sharpens: per-token uncertainty (entropy) falls from 0.245 to 0.097 under OPSA " +
      "and stays at 0.24 under random punishment. A teacher or an answer key adds nothing on rare operators (the " +
      "tinted +0.02 is a coincidence: that arm answers a + b + 1 for every symbol)." },
    { rq: 2, text: "Rewards cannot reinforce a rule that is never sampled: the both-sign teacher settles on a + b in " +
      "111 of 128 final answers. SFT, whose targets contain the answer, gains 28 points on rare operators." },
  ], 22, { name: "study 1 findings" });

const checkpoint = new Panel(4, "The released OPSA checkpoint on MATH-500: better at first tries and at retries, paid for in length",
  { rq: [1] })
  .text([{ b: "Why. " }, "Study 1 is a short run on a toy task. OPSA's authors released a checkpoint, a Qwen3-1.7B " +
    "trained with OPSA at full scale. Does it solve new problems, or only give its usual answers more reliably?"], 22,
    { name: "checkpoint why" })
  .text([{ b: "Measures. " }, "pass@1 is first-try accuracy, pass@8 allows 8 tries. Pure sharpening raises pass@1 only. " +
    "The Sharpening Tax is how much less a model gains from retries than its base. 100 MATH-500 problems, 8 samples " +
    "each."], 20, { ...GRAY, name: "checkpoint measures" })
  .figs(["f4a_passk_curves.png", "f4b_passk_budget.png"])
  .bullets([
    "Both improve: pass@1 from 0.68 to 0.82 (+0.14 [+0.09, +0.19]) and pass@8 from 0.87 to 0.93 (+0.06 [+0.00, +0.12]). " +
    "The Sharpening Tax is not positive (-0.05 [-0.17, +0.07]), and no sampling temperature comes close.",
    "Most of the gain is reliability: problems the base solved sometimes gain 0.21 at pass@1 and nothing at pass@8. A " +
    "little is new: the 11 problems it never solved in 16 tries gain 0.45 at pass@8.",
    "The price is length: answers average 7,541 tokens against 1,026, and 18% do not finish within 16,384 tokens. " +
    "Failures change from confident wrong answers to answers that never end.",
  ], 22, { name: "checkpoint findings" });

const study2 = new Panel(5, "Study 2. Side effects on refusals: the mechanism is there, the behaviour barely moves", { rq: [1] })
  .text([{ b: "Why refusals. " }, "Answering \"I don't know\" to a problem that cannot be solved is a rare good " +
    "behaviour, and reward-based RL is known to erase it: refusals fell from 0.30 to 0.08 on this data. Words of doubt " +
    "are unlikely tokens, which is what OPSA pushes down, so punishment alone might erase it too."], 22,
    { name: "study 2 why" })
  .text([{ b: "Data and terms. " }, "SUM: 284 math problems edited to be unanswerable, with their solvable originals. " +
    "The model writes its final answer in a box, and a refusal is a boxed \"I don't know\". A hedge is the phrase in " +
    "the reasoning where the model first says the problem cannot be solved."], 20, { ...GRAY, name: "study 2 terms" })
  .fig("f2_premise_audit.png", 11.0)
  .bullets([
    [{ b: "The mechanism is there. " }, "OPSA's rule selects the hedge that starts a refusal 58% of the time, three " +
    "times the 20% it selects overall. The boxed refusal itself is rarely selected (2%): by then the model is sure."],
  ], 22, { name: "mechanism finding" })
  .fig("f3_sum_refusal.png", 12.0)
  .bullets([
    [{ b: "The behaviour barely moves. " }, "Among responses that finish, the released checkpoint refuses 0.32 of the " +
    "time against the base's 0.35 (-0.04 [-0.09, +0.01]). The raw drop of 0.08 is responses that never finish. A drop " +
    "the size of reward-based RL's is ruled out. The checkpoint does hedge in loops: 31 hedge phrases per refusing " +
    "response against the base's 3.9."],
  ], 22, { name: "behaviour finding" });

const study3 = new Panel(6, "Study 3. Token replay: what OPSA punishes is neither useful nor harmful", { rq: [2] })
  .text([{ b: "Why. " }, "An unlikely token is not necessarily a bad one, and OPSA cannot tell the difference. If the " +
    "tokens a rule punishes are ones that lead to correct answers, the rule pushes down good behaviour."], 22,
    { name: "study 3 why" })
  .text([{ b: "Replay. " }, "Finish an answer 8 times with a punished token kept and 8 times with it swapped for " +
    "another sampled token. Usefulness U is the share of correct endings when kept minus the share when swapped, so " +
    "U > 0 means punishing the token hurts. 64 tokens per rule. The teacher here is the larger Qwen3-4B."], 20,
    { ...GRAY, name: "study 3 replay" })
  .fig("f5a_replay_usefulness.png", 12.5)
  .bullets([
    "OPSA's tokens do not matter on average: U = -0.03 [-0.08, +0.01]. A quarter of them come out useful, which is " +
    "what sampling noise alone gives when no token matters (30% [20%, 39%]).",
    "Random tokens look useful (+0.07) only through near-certain tokens in correct answers, where a swap breaks the " +
    "answer. OPSA picks mostly words (59%), rarely digits (2%), and doubt words 4 times too often.",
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
