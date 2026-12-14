// Build report/report.docx from report/content.js and the tables in report/tables/*.json.
//   node report/build_report.js
// Then open report.docx in Word (edit freely) and save as PDF.
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType,
  AlignmentType, HeadingLevel, BorderStyle, LevelFormat, ShadingType, VerticalAlign, PageNumber, Footer, LineRuleType,
} = require("docx");
// exact line heights (twips), so the layout does not depend on the font's own line spacing
// (맑은 고딕 has a much taller line than other fonts and would push the report over 10 pages)
const EX = (twips) => ({ line: twips, lineRule: LineRuleType.EXACT });

const HERE = __dirname;
const RES = path.join(HERE, "..", "results");
const FONT_K = "맑은 고딕", FONT_L = "Arial";
const PAGE_W = 11906, MARGIN = 1080;                 // A4, 0.75 in
const TEXT_W = PAGE_W - 2 * MARGIN;                  // 9746 DXA
const BODY = 21, SMALL = 17, TINY = 15;              // half-points: 10.5 / 8.5 / 7.5 pt

// ---------- inline markup: **bold**, `code` ----------
function runs(text, opt = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let last = 0, m;
  const size = opt.size || BODY;
  const push = (t, extra) => { if (t) out.push(new TextRun({ text: t, size, font: { ascii: FONT_L, hAnsi: FONT_L, eastAsia: FONT_K }, ...opt.run, ...extra })); };
  while ((m = re.exec(text))) {
    push(text.slice(last, m.index));
    const s = m[0];
    if (s.startsWith("**")) push(s.slice(2, -2), { bold: true });
    else push(s.slice(1, -1), { font: { ascii: "Consolas", hAnsi: "Consolas", eastAsia: FONT_K }, size: size - 2 });
    last = m.index + s.length;
  }
  push(text.slice(last));
  return out;
}

const P = (text, o = {}) => new Paragraph({ children: runs(text, o), spacing: { after: o.after ?? 80, ...EX(o.line ?? 300) },
  alignment: o.align || AlignmentType.JUSTIFIED, keepNext: o.keepNext });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: runs(t, { size: 28, run: { bold: true } }) });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: runs(t, { size: 23, run: { bold: true } }) });
const BUL = (t) => new Paragraph({ numbering: { reference: "bul", level: 0 }, children: runs(t), spacing: { after: 30, ...EX(300) }, alignment: AlignmentType.JUSTIFIED });
const CAP = (t) => new Paragraph({ children: runs(t, { size: SMALL }), alignment: AlignmentType.CENTER, spacing: { before: 40, after: 140, ...EX(250) } });
// labelled paragraph: 예측 / 결과 / 해석
const L = (label, text) => P(`**${label}.** ${text}`);

// ---------- images ----------
function imgSize(buf, type) {
  if (type === "png") return [buf.readUInt32BE(16), buf.readUInt32BE(20)];
  let i = 2;
  while (i < buf.length) {
    const marker = buf[i + 1], len = buf.readUInt16BE(i + 2);
    if (marker >= 0xc0 && marker <= 0xc3) return [buf.readUInt16BE(i + 7), buf.readUInt16BE(i + 5)];
    i += 2 + len;
  }
  throw new Error("jpeg size");
}
function imageRun(rel, widthFrac) {
  const file = path.join(RES, rel);
  const buf = fs.readFileSync(file);
  const type = file.endsWith(".png") ? "png" : "jpg";
  const [w, h] = imgSize(buf, type);
  const wpx = Math.round((TEXT_W / 1440) * 96 * widthFrac);
  return new ImageRun({ type, data: buf, transformation: { width: wpx, height: Math.round(wpx * h / w) },
    altText: { title: rel, description: rel, name: rel } });
}
// one figure: one image, or several side by side ([rel, widthFrac] ...)
const FIG = (items, caption) => [
  new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 80, after: 0 },
    children: items.flatMap(([rel, w], k) => (k ? [new TextRun({ text: "  " }), imageRun(rel, w)] : [imageRun(rel, w)])) }),
  CAP(caption),
];

// ---------- tables ----------
const border = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
function cell(text, width, o = {}) {
  return new TableCell({
    width: { size: width, type: WidthType.DXA }, columnSpan: o.span || 1, verticalAlign: VerticalAlign.CENTER,
    margins: { top: 30, bottom: 30, left: 70, right: 70 },
    shading: o.head ? { fill: "EEF2F7", type: ShadingType.CLEAR, color: "auto" } : undefined,
    borders: { top: o.top ? border : none, bottom: o.bottom ? border : none, left: none, right: none },
    children: [new Paragraph({ alignment: o.align || AlignmentType.CENTER, spacing: { after: 0, ...EX(Math.round((o.size || TINY) * 10 + 60)) },
      children: runs(String(text), { size: o.size || TINY, run: o.head ? { bold: true } : {} }) })],
  });
}
// t = {head, rows, rules}; widths: relative column widths; firstLeft: left-align first column
function TABLE(t, widths, caption, o = {}) {
  const total = Math.round(TEXT_W * (o.frac || 1));
  const sum = widths.reduce((a, b) => a + b, 0);
  const cw = widths.map((w) => Math.floor((total * w) / sum));
  cw[cw.length - 1] += total - cw.reduce((a, b) => a + b, 0);
  const size = o.size || TINY;
  const rows = [];
  t.head.forEach((hr, hi) => {
    let c = 0;
    rows.push(new TableRow({ tableHeader: true, cantSplit: true, children: hr.map(([txt, span]) => {
      const w = cw.slice(c, c + span).reduce((a, b) => a + b, 0); c += span;
      return cell(txt, w, { span, head: true, top: hi === 0, bottom: hi === t.head.length - 1, size });
    }) }));
  });
  t.rows.forEach((r, ri) => {
    const lastRow = ri === t.rows.length - 1 || (t.rules || []).includes(ri + 1);
    rows.push(new TableRow({ cantSplit: true, children: r.map((txt, ci) => cell(txt, cw[ci], {
      bottom: lastRow, size, align: ci === 0 && o.firstLeft ? AlignmentType.LEFT : (o.alignAll || AlignmentType.CENTER) })) }));
  });
  return [
    new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: cw, alignment: AlignmentType.CENTER, rows }),
    CAP(caption),
  ];
}
const TJ = (name) => JSON.parse(fs.readFileSync(path.join(HERE, "tables", name + ".json"), "utf8"));
// a table written in content.js: header list + rows
const TT = (head, rows) => ({ head: [head.map((h) => [h, 1])], rows, rules: [] });

// ---------- build ----------
const content = require("./content.js")({ P, H1, H2, BUL, CAP, L, FIG, TABLE, TJ, TT, runs, AlignmentType });
const doc = new Document({
  creator: "노태훈", title: "컴퓨터 비전 텀 프로젝트 보고서",
  styles: {
    default: { document: { run: { font: { ascii: FONT_L, hAnsi: FONT_L, eastAsia: FONT_K }, size: BODY } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 28, bold: true, font: { ascii: FONT_L, hAnsi: FONT_L, eastAsia: FONT_K }, color: "1F3864" },
        paragraph: { spacing: { before: 260, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 23, bold: true, font: { ascii: FONT_L, hAnsi: FONT_L, eastAsia: FONT_K }, color: "1F3864" },
        paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 400, hanging: 240 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: PAGE_W, height: 16838 }, margin: { top: MARGIN, bottom: MARGIN, left: MARGIN, right: MARGIN } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], size: SMALL })] })] }) },
    children: content,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(path.join(HERE, "report.docx"), b); console.log("report.docx written"); });
