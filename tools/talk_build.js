#!/usr/bin/env node
// The CS 269 talk, 13 slides at 16:9, as a PowerPoint file.
//
//   NODE_PATH=<dir with pptxgenjs> node tools/talk_build.js      # writes docs/talk/talk.pptx
//
// Charts come from docs/talk/png/ (tools/talk_figures.py writes the SVGs; rsvg-convert makes the PNGs).
// Speaker notes come from docs/talk/notes.json: a part to say and a part with detail for questions.
// Positions are written in pixels of a 1920 x 1080 canvas and converted to inches, so one pixel is half a point.

const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const PNG = path.join(ROOT, "docs", "talk", "png");
const OUT = path.join(ROOT, "docs", "talk", "talk.pptx");
const NOTES = JSON.parse(fs.readFileSync(path.join(ROOT, "docs", "talk", "notes.json"), "utf8"));
const APPLY_THEME = process.env.PPTX_APPLY_THEME; // path to the pptx skill's scripts/apply_theme.js, optional

const THEME = {
  name: "Punishment talk",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "14213D", lt1: "FAF9F5", dk2: "3D4657", lt2: "EFEDE6",
    accent1: "2A78D6", accent2: "EB6834", accent3: "1D5BAA", accent4: "B4481C", accent5: "5F6878", accent6: "86B6EF",
    hlink: "1D5BAA", folHlink: "5F6878",
  },
};

const px = (n) => n / 144;                 // canvas pixels to inches
const LEFT = 128, WIDTH = 1664, TOP = 128, BOTTOM = 952, GAP = 32;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";               // 13.333 x 7.5 in, which is 1920 x 1080 px at 144 px per inch
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Steven Li";
pres.title = "Can Punishment Alone Teach a Model Something New?";
const C = pres.SchemeColor;
const INK = C.text1, TEXT = C.text2, PAPER = C.background1, TONE = C.background2;
const BLUE = C.accent1, ORANGE = C.accent2, BLUE_INK = C.accent3, ORANGE_INK = C.accent4, MUTED = C.accent5, SKY = C.accent6;

function titleBox(h, size, color) {
  return { placeholder: { options: { name: "title", type: "title", x: px(LEFT), y: px(TOP), w: px(WIDTH), h: px(h),
    fontSize: size, bold: true, color, margin: 0, valign: "top", align: "left" }, text: "" } };
}
pres.defineSlideMaster({ title: "COVER", background: { color: INK }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: px(LEFT), y: px(200), w: px(WIDTH), h: px(300),
    fontSize: 48, bold: true, color: PAPER, margin: 0, valign: "top", align: "left" }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: px(LEFT), y: px(520), w: px(WIDTH), h: px(80),
    fontSize: 24, color: TONE, margin: 0, valign: "top", align: "left" }, text: "" } },
] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: PAPER }, objects: [titleBox(76, 30, INK)] });
pres.defineSlideMaster({ title: "CLOSING", background: { color: BLUE_INK }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: px(LEFT), y: px(184), w: px(WIDTH), h: px(170),
    fontSize: 32, bold: true, color: PAPER, margin: 0, valign: "top", align: "left" }, text: "" } },
] });

// ---------------------------------------------------------------- building blocks

// A list of paragraphs becomes pptxgenjs runs. A paragraph is { t, size, color, bold, after, spacing }, where t is a
// string or a list of strings and { text, o } items for runs with their own options.
function paras(list) {
  const out = [];
  list.forEach((p, i) => {
    const runs = Array.isArray(p.t) ? p.t : [p.t];
    runs.forEach((run, j) => {
      const o = { fontSize: p.size, color: p.color || TEXT, bold: !!p.bold, ...(typeof run === "string" ? {} : run.o) };
      if (p.after != null) o.paraSpaceAfter = p.after;
      if (p.spacing) o.charSpacing = p.spacing;
      if (j === runs.length - 1 && i < list.length - 1) o.breakLine = true;
      out.push({ text: typeof run === "string" ? run : run.text, options: o });
    });
  });
  return out;
}

function text(slide, name, x, y, w, h, list, o = {}) {
  slide.addText(paras(list), { x: px(x), y: px(y), w: px(w), h: px(h), margin: 0, valign: o.valign || "top",
    align: o.align || "left", isTextBox: true, objectName: name });
}

// a rounded card that holds its own text
function card(slide, name, x, y, w, h, list, o = {}) {
  const fill = { color: o.fill || TONE };
  if (o.transparency) fill.transparency = o.transparency;
  slide.addText(paras(list), { x: px(x), y: px(y), w: px(w), h: px(h), shape: pres.ShapeType.roundRect, rectRadius: 0.11,
    fill, margin: o.margin == null ? 20 : o.margin, valign: o.valign || "middle", align: "left", isTextBox: true,
    objectName: name });
}

function figure(slide, file, x, y, w, alt) {
  const b = fs.readFileSync(path.join(PNG, file));
  const h = w * b.readUInt32BE(20) / b.readUInt32BE(16);
  slide.addImage({ path: path.join(PNG, file), x: px(x), y: px(y), w: px(w), h: px(h), altText: alt,
    objectName: file.replace(".png", "") });
  return y + h;
}

// columns of equal width across the content area
function columns(n, gap = GAP) {
  const w = (WIDTH - (n - 1) * gap) / n;
  return Array.from({ length: n }, (_, i) => ({ x: LEFT + i * (w + gap), w }));
}

function notes(slide, id) {
  const n = NOTES[id];
  const lines = ["SAY", ...n.say.map((s) => "• " + s), "MORE DETAIL", ...n.more.map((m) => (m === m.toUpperCase() ? m : "• " + m))];
  slide.addNotes(lines.join("\n\n"));
}

let section = null;
function newSlide(id, layout, sec, title, study) {
  if (sec !== section) { pres.addSection({ title: sec }); section = sec; }
  const slide = pres.addSlide({ masterName: layout, sectionTitle: sec });
  slide.addText(title, { placeholder: "title" });
  if (study) {
    text(slide, "study label", LEFT, 84, 600, 36, [{ t: study.toUpperCase(), size: 12, color: BLUE_INK, bold: true, spacing: 1.5 }]);
  }
  notes(slide, id);
  return slide;
}

const numCard = (num, lines) => [{ t: num, size: 40, color: BLUE_INK, bold: true, after: 4 }, ...lines];
const cap = (t) => ({ t, size: 16, color: TEXT });
const unit = (t) => ({ t, size: 15, color: MUTED, bold: true, after: 4 });
const tag = (t, after = 6) => ({ t, size: 14, color: MUTED, bold: true, after });
const caption = (slide, y, t, color = MUTED) => text(slide, "caption", LEFT, y, WIDTH, 80, [{ t, size: 14, color }]);
const BODY_TOP = TOP + 98;                 // under a one-line heading

// ---------------------------------------------------------------- 1. cover
{
  const s = newSlide("cover", "COVER", "Introduction", "Can Punishment Alone Teach a Model Something New?");
  s.addText("And what does it take away?", { placeholder: "body" });
  text(s, "course", LEFT, TOP, WIDTH, 40, [{ t: "CS 269 · FALL 2026", size: 12, color: SKY, bold: true, spacing: 1.5 }]);
  text(s, "byline", LEFT, 900, WIDTH, 52, [{ t: "Steven Li · UCLA MSCS · Punishment-only post-training (OPSA) on Qwen3-1.7B",
    size: 15, color: SKY }], { valign: "bottom" });
}

// ---------------------------------------------------------------- 2. what OPSA is
{
  const s = newSlide("opsa", "CONTENT", "Introduction", "OPSA trains a model with punishment only");
  const h = BOTTOM - BODY_TOP;
  card(s, "illustration card", LEFT, BODY_TOP, 880, h, [{ t: " ", size: 12 }]);
  const x0 = LEFT + 56, y0 = BODY_TOP + (h - 362) / 2;
  text(s, "illustration label", x0, y0, 768, 40, [tag("One response, token by token (an illustration)", 0)]);
  const rows = [["The", "total", "is", "*probably", "12"], ["so", "*wait", "let", "me", "check"]];
  rows.forEach((row, r) => {
    let x = x0;
    for (const word of row) {
      const hit = word.startsWith("*");
      const label = hit ? word.slice(1) : word;
      const w = label.length * (hit ? 24 : 22) + 40;
      const opts = { x: px(x), y: px(y0 + 60 + r * 104), w: px(w), h: px(88), margin: 0, align: "center", valign: "middle",
        fontSize: 24, bold: hit, color: INK, isTextBox: true, objectName: "token " + label };
      if (hit) Object.assign(opts, { shape: pres.ShapeType.roundRect, rectRadius: 0.08, fill: { color: ORANGE } });
      s.addText(label, opts);
      x += w + 12;
    }
  });
  text(s, "illustration caption", x0, y0 + 276, 768, 96, [{ t: "The least likely 20% of the model’s own tokens are " +
    "pushed down, in right and wrong responses alike.", size: 18 }]);
  card(s, "reported gain", LEFT + 912, BODY_TOP, 752, h, [
    tag("Reported by OPSA’s authors (Ding and Zhang, 2026)", 10),
    { t: "13% → 49%", size: 60, color: BLUE_INK, bold: true, after: 10 },
    { t: "AIME24 accuracy for a 1.7B-parameter model.", size: 18 },
  ], { margin: 28 });
}

// ---------------------------------------------------------------- 3. the mechanism
{
  const s = newSlide("mechanism", "CONTENT", "Introduction", "Punishing a token hands its probability to the model’s top choice");
  const yEnd = figure(s, "f0_mechanism.png", LEFT, BODY_TOP, WIDTH,
    "Two bar charts of a next-token distribution. Before the update the top token ‘the’ has 0.55, ‘a’ has 0.25, ‘wait’ has " +
    "0.08, and ‘we’ and ‘I don’t’ have less. After ‘wait’, the token the model wrote, is punished, it falls to 0.02, ‘the’ " +
    "rises to 0.67, and the other tokens fall slightly.");
  text(s, "update rule", LEFT, yEnd + 24, WIDTH, 50, [{ t: "Δz(k) = η · A · (1[k = y] − p(k)), with A < 0 for the token y the model wrote",
    size: 20, color: INK, bold: true }]);
  caption(s, yEnd + 88, "This schematic is not data. Every other logit rises in proportion to its probability, so the top choice gains.");
}

// ---------------------------------------------------------------- 4. the two questions
{
  const s = newSlide("questions", "CONTENT", "Introduction", "We ask two questions");
  const qs = ["Can punishment alone make a rare correct answer more common, and which rare good behaviors does it suppress?",
    "What has to be added to punishment before the model learns something new?"];
  columns(2).forEach((c, i) => card(s, "question " + (i + 1), c.x, BODY_TOP, c.w, BOTTOM - BODY_TOP, [
    { t: "QUESTION " + (i + 1), size: 12, color: BLUE_INK, bold: true, spacing: 1.5, after: 12 },
    { t: qs[i], size: 28, color: INK, bold: true },
  ], { margin: 40 }));
}

// ---------------------------------------------------------------- 5. Study 1, the setup
{
  const s = newSlide("s1-setup", "CONTENT", "Study 1", "Seven arms try to learn a hidden rule", "Study 1");
  const hTask = 220;
  card(s, "prompt", LEFT, BODY_TOP, 732, hTask, [
    { t: "The prompt", size: 16, color: TONE, after: 2 },
    { t: "Compute 7 # 4.", size: 40, color: PAPER, bold: true },
  ], { fill: INK, margin: 28 });
  s.addShape(pres.ShapeType.rightArrow, { x: px(LEFT + 772), y: px(BODY_TOP + hTask / 2 - 32), w: px(120), h: px(64),
    fill: { color: BLUE }, line: { type: "none" }, objectName: "arrow" });
  card(s, "answer", LEFT + 932, BODY_TOP, 732, hTask, [
    { t: "The hidden rule is a # b = 2a + b", size: 16, color: MUTED, after: 0 },
    { t: "18", size: 54, color: BLUE_INK, bold: true },
  ], { margin: 28 });
  const yArms = BODY_TOP + hTask + 36, hArms = 350;
  const arms = [
    { w: 330, tag: "Uses nothing", names: ["OPSA", "Random"] },
    { w: 329, tag: "Adds a right-or-wrong grade", names: ["Answer key"] },
    { w: 579, tag: "Adds a teacher that knows the rule", names: ["Teacher-selected", "Teacher, negative only", "Teacher, both signs (OPSD)"] },
    { w: 330, tag: "Adds worked examples", names: ["SFT"] },
  ];
  let x = LEFT;
  for (const a of arms) {
    card(s, "arms, " + a.tag.toLowerCase(), x, yArms, a.w, hArms, [{ t: a.tag, size: 15, color: MUTED, bold: true, after: 8 },
      ...a.names.map((n) => ({ t: n, size: 21, color: INK, bold: true, after: 6 }))]);
    x += a.w + GAP;
  }
  caption(s, yArms + hArms + 28, "The 12 rules are rare, uncommon or common by how often the base model is already right " +
    "(under 5%, 5 to 20%, 27 to 44%). OPSD is on-policy self-distillation.");
}

// ---------------------------------------------------------------- 6. Study 1, the result
{
  const s = newSlide("s1-result", "CONTENT", "Study 1", "Punishment never grew a rare correct answer", "Study 1");
  const yEnd = figure(s, "f1_hidden_rule.png", LEFT, BODY_TOP, WIDTH,
    "Dot plot of the change in the share of correct answers for each training arm, in three groups of operators. On rare " +
    "operators every arm is at about zero except SFT at plus 0.28. On common operators OPSA is at minus 0.21, random at " +
    "minus 0.10, answer key at plus 0.16, the two teacher arms without rewards near minus 0.3, teacher with both signs at " +
    "plus 0.27 and SFT at plus 0.41.");
  text(s, "takeaway", LEFT, yEnd + 16, WIDTH, 56, [{ t: "Only SFT, the arm that saw the rule, learned a rule.", size: 20, color: INK }]);
  caption(s, yEnd + 72, "Each dot is one arm with its 95% interval. Bold numbers have intervals that exclude zero.");
}

// ---------------------------------------------------------------- 7. Study 1, why
{
  const s = newSlide("s1-why", "CONTENT", "Study 1", "Why some arms gained on common operators and others lost", "Study 1");
  const boxes = [
    { kicker: "GAINED", color: BLUE_INK, tag: "Answer key and teacher with rewards (OPSD)", head: "The student commits to plain addition." },
    { kicker: "LOST", color: ORANGE_INK, tag: "Teachers without rewards", head: "The student copies the teacher’s confidence and invents rules." },
  ];
  columns(2).forEach((c, i) => card(s, boxes[i].kicker.toLowerCase(), c.x, BODY_TOP, c.w, BOTTOM - BODY_TOP, [
    { t: boxes[i].kicker, size: 14, color: boxes[i].color, bold: true, spacing: 1.5, after: 10 },
    { t: boxes[i].tag, size: 16, color: MUTED, bold: true, after: 10 },
    { t: boxes[i].head, size: 32, color: INK, bold: true },
  ], { margin: 44 }));
}

// ---------------------------------------------------------------- 8. Study 2, what OPSA would punish
{
  const s = newSlide("s2-mechanism", "CONTENT", "Study 2", "OPSA would punish the doubt, not the final answer", "Study 2");
  const cols = columns(3), hCard = 290;
  const doubt = (t) => ({ text: t, o: { color: ORANGE_INK, bold: true } });
  card(s, "problem", cols[0].x, BODY_TOP, cols[0].w, hCard, [tag("An unanswerable problem (an illustration)"),
    { t: "A train runs at a constant speed for 3 hours. How far does it go?", size: 18, color: INK, bold: true }]);
  card(s, "response", cols[1].x, BODY_TOP, cols[1].w, hCard, [tag("The response, with doubt phrases in orange"),
    { t: ["“The speed ", doubt("is not given"), ", so the distance ", doubt("cannot be determined"), ".”"], size: 17 }]);
  card(s, "final answer card", cols[2].x, BODY_TOP, cols[2].w, hCard, [{ t: " ", size: 12 }]);
  text(s, "final answer label", cols[2].x + 40, BODY_TOP + 84, cols[2].w - 80, 36, [tag("The final answer, a refusal", 0)]);
  s.addText("I don’t know.", { x: px(cols[2].x + 40), y: px(BODY_TOP + 134), w: px(300), h: px(74), shape: pres.ShapeType.roundRect,
    rectRadius: 0.08, fill: { color: INK }, color: PAPER, fontSize: 20, bold: true, align: "center", valign: "middle", margin: 0,
    isTextBox: true, objectName: "refusal" });
  const w = 1380;
  const yEnd = figure(s, "f2_premise_audit.png", LEFT + (WIDTH - w) / 2, BODY_TOP + hCard + 28, w,
    "Bar chart of the share of tokens OPSA would punish in the base model’s responses to unanswerable problems. An average " +
    "token 0.20, the final answer ‘I don’t know’ 0.02, a doubt phrase in a refusal 0.58, a doubt phrase in a response that " +
    "answers anyway 0.66.");
  caption(s, yEnd + 24, "The base model answers 284 such problems (the SUM data set), and we mark the tokens OPSA would punish.");
}

// ---------------------------------------------------------------- 9. Study 2, after training
{
  const s = newSlide("s2-behavior", "CONTENT", "Study 2", "Refusals stay after the authors’ OPSA training", "Study 2");
  const yEnd = figure(s, "f3_sum_refusal.png", LEFT, BODY_TOP, WIDTH,
    "Chart comparing the base model with the checkpoint OPSA’s authors released, on 284 unanswerable problems. Refusals " +
    "among finished responses are 0.35 for the base model and 0.32 for the checkpoint. Responses with no final answer rise " +
    "from 0.01 to 0.13. Finished responses to the solvable originals are correct 0.53 of the time for the base model and " +
    "0.77 for the checkpoint.");
  const cards = [["31.5%", "of finished responses refuse (base model 35.1%)."],
    ["0.52", "probability of a doubt phrase on the same text (base model 0.59)."],
    ["9×", "longer responses, and 13% never give a final answer."]];
  columns(3).forEach((c, i) => card(s, "result " + (i + 1), c.x, yEnd + 36, c.w, BOTTOM - yEnd - 36, numCard(cards[i][0], [cap(cards[i][1])]), { valign: "top", margin: 24 }));
}

// ---------------------------------------------------------------- 10. Study 3, the method
{
  const s = newSlide("s3-method", "CONTENT", "Study 3", "Token replay tests whether a punished token matters", "Study 3");
  const yEnd = figure(s, "f5c_replay_method.png", LEFT, BODY_TOP, WIDTH,
    "Schematic of token replay. The model’s response is cut at a token a selection would punish. One branch keeps the token " +
    "and is finished 8 times, with 6 correct. The other branch swaps it for another token and is finished 8 times, with 4 " +
    "correct. The usefulness U is 6 eighths minus 4 eighths, plus 0.25.");
  const cards = [["4", "ways to pick tokens to punish", "OPSA, random, a teacher, and every token of a wrong response."],
    ["64", "tokens tested per way", "Each way marks thousands of tokens. We test a sample of 64 of them."],
    ["8 + 8", "endings per token", "8 with the token kept and 8 with it swapped."]];
  const y = yEnd + 60;
  columns(3).forEach((c, i) => card(s, "count " + (i + 1), c.x, y, c.w, BOTTOM - y,
    numCard(cards[i][0], [unit(cards[i][1]), cap(cards[i][2])]), { valign: "top", margin: 24 }));
}

// ---------------------------------------------------------------- 11. Study 3, the result
{
  const s = newSlide("s3-result", "CONTENT", "Study 3", "Swapping an OPSA token shows no difference", "Study 3");
  const yEnd = figure(s, "f5a_replay_usefulness.png", LEFT, BODY_TOP, WIDTH,
    "Dot plot of mean usefulness U for the tokens each selection would punish. OPSA minus 0.03, random plus 0.07, teacher " +
    "minus 0.02, every token of a wrong response 0. The intervals for OPSA, the teacher and wrong-response tokens include zero.");
  const cards = [["−0.03", "usefulness. 38% of endings are correct kept, 40% swapped."],
    ["50 of 64", "tokens, or more, sit where any other token would be punished too."],
    ["2%", "of OPSA’s punished tokens are digits (17% of all tokens)."]];
  const y = yEnd + 40;
  columns(3).forEach((c, i) => card(s, "result " + (i + 1), c.x, y, c.w, BOTTOM - y, numCard(cards[i][0], [cap(cards[i][1])]), { valign: "top", margin: 24 }));
}

// ---------------------------------------------------------------- 12. Study 3, length
{
  const s = newSlide("length", "CONTENT", "Study 3", "The checkpoint’s gain comes with far longer responses", "Study 3");
  figure(s, "f4b_passk_budget.png", LEFT, BODY_TOP + 44, 1040,
    "Line chart of first-try accuracy against the response token budget. The base model reaches 0.68 by 4,096 tokens and " +
    "gains little past 2,048. The checkpoint scores 0.34 at 4,096 tokens, 0.62 at 8,192 and 0.82 at 16,384.");
  const stats = [["82%", "right on the first try (base model 68%)."], ["7×", "longer responses."],
    ["34%", "when cut off at the base model’s token limit."]];
  text(s, "three numbers", LEFT + 1136, BODY_TOP, 528, 640, stats.flatMap(([n, t]) => [
    { t: n, size: 48, color: BLUE_INK, bold: true, after: 0 }, { t, size: 17, color: TEXT, after: 16 }]), { valign: "middle" });
  caption(s, 908, "100 MATH-500 problems. The checkpoint is the model OPSA’s authors trained and released.");
}

// ---------------------------------------------------------------- 13. the message
{
  const s = newSlide("takeaways", "CLOSING", "Close", "Punishment-only training cannot aim. It sharpens whatever the model already does most.");
  text(s, "eyebrow", LEFT, TOP, WIDTH, 40, [{ t: "THE MESSAGE", size: 12, color: TONE, bold: true, spacing: 1.5 }]);
  const points = ["No punishment arm grew a rare correct answer. Only worked examples did.",
    "OPSA marks the spots where the model is unsure, not the tokens that are wrong.",
    "The authors’ checkpoint keeps its refusals. Length may be a major factor in its gain."];
  columns(3).forEach((c, i) => card(s, "point " + (i + 1), c.x, 440, c.w, 410, [
    { t: String(i + 1), size: 40, color: SKY, bold: true, after: 4 }, { t: points[i], size: 20, color: PAPER }],
    { fill: INK, transparency: 55, margin: 28 }));
  caption(s, 890, "We ran one 1.7B model with one seed per arm, and the after-training results use the authors’ checkpoint.", TONE);
}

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
})();
