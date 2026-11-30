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
  draw(slide, x, y, minH = 0) {       // minH stretches the card so neighbours can share an edge
    const h = Math.max(this.measure(), minH), id = this.number ?? this.title;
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
    "On-Policy Self-Adaptation (OPSA) [1] only punishes. The model answers questions and the least likely tokens in " +
    "its own responses are pushed down, with no teacher, reward or answer key. Its authors report a rise from 13% " +
    "to 49% on the AIME24 math benchmark for a 1.7B-parameter model.", 22, { name: "question intro" })
  .text("Punishing a token hands its probability to what the model already favors (below). That should reinforce " +
    "habits, not add new ones, so we ask two questions.", 22, { name: "question bridge" })
  .question(1, [{ b: "Can punishment alone make a rare correct answer more common, and which rare good behaviors " +
    "does it suppress? " }, "Post-training is known to charge a \"sharpening tax\" [2], where the first try gets " +
    "better while answers the model reached only on some tries are lost. The rare behaviors we test are following " +
    "a hidden rule (Study 1) and admitting that a problem is unanswerable (Study 2)."], 22)
  .question(2, [{ b: "What do token selection, an answer key, a teacher, rewards and worked examples each add? " },
    "Token selection is the choice of which tokens to punish. An answer key marks wrong responses, a teacher is a " +
    "copy of the model told the hidden rule, rewards also push tokens up, and worked examples show the right " +
    "answer. Each is one arm of Study 1 (panel 2)."], 22)
  .fig("f0_mechanism.png", FIG.f0);

// the three teacher arms share one "Uses" cell, which says what the teacher is
const armRows = [
  { cells: ["Arm", "Punishes", "Uses"] },
  { cells: ["OPSA", "its own least likely 20% of tokens", "nothing"] },
  { cells: ["Random", "the same number of tokens, picked at random", "nothing (tests the selection)"] },
  { cells: ["Answer key", "OPSA's selection, but only inside responses whose final answer is wrong",
    "an answer key that grades each response right or wrong. It never shows the right answer"] },
  { cells: ["Teacher-selected", "the 20% the teacher likes least", { rowspan: 3, text:
    "A teacher, the same model frozen with the rule in its prompt (\"a # b = 2a + b\"). It only scores the " +
    "student's tokens. It likes a token less when it gives it a lower probability than the student did, and " +
    "least where that gap is widest." }] },
  { cells: ["Teacher, negative only", "every token the teacher likes less than the student"] },
  { cells: ["Teacher, both signs", "the same, plus rewards where it likes a token more"] },
  { cells: ["SFT", "nothing (plain supervised fine-tuning)", "worked examples (shows the task is learnable)"] },
];
const methods = new Panel(2, "Methods. Seven training arms, one model")
  .text("Seven ways to train the same small language model, Qwen3-1.7B (the student), on Study 1's hidden-rule " +
    "task. They answer RQ2, since each changes OPSA in one or two ways. All but SFT change the probability of " +
    "tokens in the student's own responses.", 22,
    { name: "arms intro" })
  .table(armRows, [3.3, 5.6, INNER - 8.9], 22, "arms table", 0.08)
  .text([{ b: "Reading the numbers. " }, "The base model is Qwen3-1.7B before training. A percentage is a share of " +
    "sampled responses unless tokens are named, and [a, b] is a 95% interval. The noise floor is the change when the " +
    "base model is only sampled again. ", { b: "Training. " }, "We train LoRA adapters of rank 16 with AdamW at " +
    "learning rate 2e-5 and gradient clipping at 1.0, for 60 steps of 128 prompts and one seed. Each prompt gets one " +
    "response sampled at temperature 1 with at most 512 tokens, and each 20% is selected within pools of 16 " +
    "responses. Scoring uses 24 new number pairs per rule with 16 samples each."], 20,
    { ...GRAY, name: "reading the numbers and training" });

const limits = new Panel(null, "Limits and next")
  .bullets([
    "One model size, one seed per arm and 60 steps, so \"rare answers did not move\" holds for that budget.",
    "Study 1's teacher is the same small model, and its scores rise with response length (correlation 0.76).",
    "Study 3 swaps one token in the base model. It cannot see what builds up over training, and only large " +
    "effects show (64 tokens per selection, 8 + 8 endings each).",
    "Study 2's checkpoint was trained by OPSA's authors on their own data, so we do not know which tokens that " +
    "training punished. It is sampled once per problem, and 16% of its responses hit the token limit.",
    "Next, add responses that state the right rule to the training batch and see if the teacher arms then keep " +
    "it. Then a second seed.",
  ], 22, { name: "limits", gap: 0.16 });

// Study 1, what each arm did to the responses: reports/2026-11-24_hidden_rule.md (outcome shares, response lengths,
// final rollouts) and reports/2026-11-29_teacher_selected_tokens.md for the teacher's tokens. The numbers are in
// the dot plot beside it (f1), so the table carries no number columns.
const ARM_DID = [
  ["Noise floor", "The base model sampled again."],
  ["OPSA", "More responses give no final answer (9% to 22%). It also punishes a larger share of a correct " +
    "response's tokens than of a wrong one's (22% against 20%)."],
  ["Random", "Loses mainly by not answering. No final answer rises from 9% to 30%."],
  ["Answer key", "Responses shrink to one line stating the student's most common guess (24 tokens, from 144). That " +
    "helps only where the guess is right."],
  ["Teacher-selected", "The teacher punishes the student's talk about not knowing the rule (\"the symbol represents " +
    "a specific binary operation\"), rarely its numbers. The student then states an invented rule with confidence " +
    "(a + b + 1 for every symbol)."],
  ["Teacher, negative only", "The same confident, invented rules. Wrong answers other than the base model's usual " +
    "one rise from 48% to 89%."],
  ["Teacher, both signs", "Stops guessing a rule per symbol and treats almost every symbol as plain addition, " +
    "a + b (111 of 128 responses). That is right for a + b and, with a minus, " +
    "a − b, and wrong for the rest."],
  ["SFT", "Partly learns the rules. It is the only arm whose training text contains them."],
];
const armDidRows = [{ cells: ["Arm", "What it did to the responses"] }, ...ARM_DID.map((cells) => ({ cells }))];
const ARM_DID_COLW = [3.2, INNER - 3.2];

const study1 = new Panel(3, "Study 1. Punishment alone never grew a rare correct answer",
  { rq: [1, 2], wide: true })
  .text([{ b: "Why. " }, "A hidden rule tests learning something new, since the right answer starts rare and we " +
    "know how rare."], 22, { name: "study 1 why" })
  .text([{ b: "Task. " }, "Guess a hidden rule from \"Compute 7 # 4\", where a # b = 2a + b. Twelve rules, each " +
    "with its own symbol (operator). The ", { b: "base rate" }, " is how often the base model is already right. " +
    "It is under 5% for the 7 ", { b: "rare" }, " operators (like 2a + b), 5 to 20% for the 2 ", { b: "uncommon" },
    " ones (ab + 1, min(a, b)) and 27 to 44% for the 3 ", { b: "common" }, " ones (a + b, a − b, |a − b|)."],
    20, { ...GRAY, name: "study 1 terms" })
  .fig("f1_hidden_rule.png", FIG.f1)
  .text([{ b: "Why OPSA may hurt common operators. " }, "They hold most correct answers (the base model is right " +
    "37% of the time on them, 1% on rare ones), and OPSA punishes correct responses most. Before training, the " +
    "tenth of responses it punishes most is 14% correct and the tenth it punishes least is 5% correct. A correct " +
    "response here is made of unlikely tokens, so \"unlikely\" is a poor stand-in for \"wrong\"."], 22,
    { name: "study 1 why OPSA hurts common operators" })
  .right()
  .text([{ b: "No final answer" }, " means the response does not end with one number in its answer box."], 20,
    { ...GRAY, name: "study 1 table caption" })
  .table(armDidRows, ARM_DID_COLW, 20, "study 1 what each arm did", 0.07)
  .bullets([
    { rq: 1, text: "Punishment alone taught nothing new. No arm but SFT moves the rare operators by more than " +
      "0.03. Here punishment only moved probability among answers the student already gives, and the rare rules " +
      "are almost never among them." },
    { rq: 2, text: "Nothing short of the rule itself taught it. Selecting unlikely tokens aims the punishment at " +
      "correct responses, an answer key only says what is wrong so the student commits to its most common guess, " +
      "and a teacher passes on its confident style but not the rule it knows. Rewards reinforce what the student " +
      "already writes. Only SFT, whose training text contains the rule, teaches it, and on rare rules the " +
      "update's sign did not matter." },
  ], 22, { name: "study 1 findings" });

// Study 2's same-text numbers and the count of the checkpoint's own responses:
// reports/2026-11-30_doubt_phrase_same_text.md
const study2 = new Panel(4, "Study 2. OPSA targets refusals, but they stay", { rq: [1] })
  .text([{ b: "Why. " }, "Saying \"I don't know\" to an unanswerable problem is good behavior, and reward training " +
    "cuts it (30% to 8% of responses in prior work on this data). Doubt phrases are unlikely tokens, so OPSA might " +
    "too."], 22, { name: "study 2 why" })
  .text([{ b: "Data. " }, "SUM (Synthetic Unanswerable Math) [3] has 284 math problems made unanswerable, each with " +
    "its solvable original. ", { b: "Terms. " }, "A refusal has a final answer box that says \"I don't know\", which " +
    "the prompt offers, or that no answer can be given. A doubt phrase is a listed phrase in the reasoning, such as " +
    "\"cannot be determined\". A finished response stops before the token limit. The checkpoint is the model OPSA's " +
    "authors trained, not ours."], 20, { ...GRAY, name: "study 2 terms" })
  .fig("f2_premise_audit.png", FIG.f2)
  .bullets([
    [{ b: "OPSA aims at the doubt, not the final answer. " }, "On the base model's responses it would punish 58% of " +
    "doubt phrases' first tokens and almost never the final \"I don't know\" (2%), which the model is sure of."],
  ], 22, { name: "mechanism finding" })
  .fig("f3_sum_refusal.png", FIG.f3)
  .bullets([
    [{ b: "Refusals stay. " }, "31.5% of finished responses refuse, against the base model's 35.1% " +
    "(−3.7 points [−8.8, +1.4]). The loss seen with reward training (30% to 8%) does not " +
    "appear."],
    [{ b: "The checkpoint shows no clear drop in the doubt. " }, "On the same 48 base-model responses, the " +
    "checkpoint gives a doubt phrase a probability of 0.52 on average, the base model 0.59 (change " +
    "−0.07 [−0.16, +0.01]). It is more decided, giving a doubt phrase a probability near 0 or " +
    "near 1. Only 14% of them fall between 0.1 and 0.9 (base model 74%)."],
    [{ b: "It writes more doubt phrases because its responses are longer. " }, "Per 1,000 tokens it writes about as " +
    "many as the base model (1.7 against 2.1, first 2,048 tokens of 8 responses). Its responses are 9 times longer " +
    "and 83% repeat a passage (base model 18%), so a refusal holds 31 doubt phrases against 3.6."],
  ], 22, { name: "behavior finding" });

const study3 = new Panel(5, "Study 3. OPSA's tokens do not decide the answer", { rq: [2] })
  .text([{ b: "Why. " }, "An unlikely token need not be a harmful one, and OPSA cannot tell the two apart. We test " +
    "whether it pushes down tokens that lead to correct answers."], 22, { name: "study 3 why" })
  .text([{ b: "Method. " }, "Token replay. The base model answers MATH-500 benchmark problems. Four selections " +
    "(OPSA, random, a teacher, every token of a wrong response) each mark the tokens they would punish, and 64 from " +
    "each are replayed as below. ", { b: "Usefulness U" },
    " is the share of correct endings with the token kept minus the share with it swapped."], 20,
    { ...GRAY, name: "study 3 terms" })
  .fig("f5c_replay_method.png", FIG.f5c)
  .fig("f5a_replay_usefulness.png", FIG.f5a)
  .bullets([
    [{ b: "Keeping or swapping an OPSA token shows no difference. " }, "38% of endings are correct with it kept and " +
    "40% with it swapped (U = −0.03 [−0.08, +0.01]). One token at a time, OPSA's punishments neither " +
    "remove mistakes nor destroy good steps."],
    [{ b: "OPSA marks unsure spots, not bad tokens. " }, "Its least likely 20% reaches up to a probability near " +
    "0.9, so at 50 or more of its 64 replayed tokens any swap would be punished too."],
    [{ b: "The tokens that decide an answer are the ones the model is sure of, and OPSA skips them. " }, "Random's " +
    "+0.07 comes from near-certain tokens. Change the 5 in \"169 − 144 = 25\" and all 8 endings are wrong. " +
    "Digits are 17% of all tokens but 2% of OPSA's punished tokens, so it rarely touches a calculation. Words are " +
    "59% of them (33% of all tokens), and the 40 we replayed do not decide the answer."],
    [{ b: "The checkpoint OPSA's authors trained gains by writing differently. " }, "Its first try is right 82% of " +
    "the time on 100 MATH-500 problems (base model 68%), in responses 7 times longer with 8 times the \"wait\" and " +
    "\"let me check\" per 1,000 tokens. Cut off at the base model's 4,096-token limit it drops to 34%, so the gain " +
    "is bought with length."],
  ], 22, { name: "study 3 findings" });

// ---------------------------------------------------------------- the slide

const slide = pres.addSlide({ masterName: "POSTER_FRAME" });
slide.addText("Can Punishment Alone Teach a Model Something New, and What Does It Take Away?", { placeholder: "title" });
slide.addText("Steven Li  ·  UCLA MSCS  ·  CS 269, Fall 2026  ·  punishment-only post-training (OPSA and its relatives) on Qwen3-1.7B",
  { placeholder: "byline" });

// the answer, alone in its banner
const calloutY = 2.75, calloutH = 1.3;
slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MARGIN, y: calloutY, w: W - 2 * MARGIN, h: calloutH, rectRadius: 0.25,
  fill: { color: C.accent3, transparency: 75 }, line: { color: C.accent3, transparency: 75, width: 0 }, objectName: "answer card" });
slide.addText("Punishment-only training cannot aim. It sharpens whatever the model already does most.", {
  x: MARGIN + PAD, y: calloutY, w: W - 2 * MARGIN - 2 * PAD, h: calloutH, fontSize: 48, bold: true, color: C.text1,
  margin: 0, valign: "middle", isTextBox: true, objectName: "the answer" });

// setup down the left column; Study 1 across the two results columns; Studies 2 and 3 side by side under it
const top = calloutY + calloutH + 0.45;
const colX = (i) => MARGIN + i * (COL_W + GAP);
const bottoms = [];
let y = top;
const row1 = Math.max(question.measure(), study1.measure());       // panel 1 and Study 1 end together
const y2 = top + row1 + GAP;
const yLimits = y2 + methods.measure() + GAP;
const bottom = Math.max(yLimits + limits.measure(), y2 + study2.measure(), y2 + study3.measure());   // one bottom edge
question.draw(slide, colX(0), top, row1);
methods.draw(slide, colX(0), y2);
bottoms.push(limits.draw(slide, colX(0), yLimits, bottom - yLimits));
study1.draw(slide, colX(1), top, row1);
bottoms.push(study2.draw(slide, colX(1), y2, bottom - y2));
bottoms.push(study3.draw(slide, colX(2), y2, bottom - y2));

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
