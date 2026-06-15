#!/usr/bin/env node

const fs = require("fs");
const path = require("path");

let docx;
try {
  docx = require("docx");
} catch (error) {
  console.error("未找到 docx 包，请先执行 npm install -g docx 或在可解析到 docx 的环境中运行。");
  process.exit(1);
}

const {
  AlignmentType,
  Document,
  ImageRun,
  Packer,
  PageBreak,
  Paragraph,
  TextRun,
} = docx;

function buildSummaryParagraphs(payload) {
  if (!payload.include_summary) {
    return [];
  }

  const summary = payload.summary || {};
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 200, after: 120 },
      children: [
        new TextRun({
          text: `处理方式：${payload.mode_label || "仅框选"}`,
          size: 24,
        }),
      ],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { after: 120 },
      children: [
        new TextRun({
          text: `图片数量：${summary.image_count || 0}`,
          size: 22,
        }),
      ],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { after: 120 },
      children: [
        new TextRun({
          text: `框选区域总数：${summary.service_count || 0}；金额脱敏总数：${summary.money_count || 0}`,
          size: 22,
        }),
      ],
    }),
  ];
}

function buildCoverPage(payload) {
  const paragraphs = [
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 1200, after: 300 },
      children: [
        new TextRun({
          text: payload.title || "图片处理结果",
          bold: true,
          size: 40,
        }),
      ],
    }),
  ];

  if (payload.subtitle) {
    paragraphs.push(
      new Paragraph({
        alignment: AlignmentType.CENTER,
        spacing: { after: 240 },
        children: [
          new TextRun({
            text: payload.subtitle,
            size: 24,
            color: "666666",
          }),
        ],
      })
    );
  }

  paragraphs.push(...buildSummaryParagraphs(payload));
  return paragraphs;
}

function buildPageParagraphs(page, index, totalPages) {
  const imageBuffer = fs.readFileSync(page.image_path);
  const imageType = (page.image_type || path.extname(page.image_path).slice(1) || "jpg").toLowerCase();
  const description = `${page.original_name}，处理方式：${page.mode_label}`;

  const paragraphs = [];
  if (index > 0) {
    paragraphs.push(new Paragraph({ children: [new PageBreak()] }));
  }

  paragraphs.push(
    new Paragraph({
      alignment: AlignmentType.LEFT,
      spacing: { after: 200 },
      children: [
        new TextRun({
          text: page.page_title,
          font: "宋体",
          size: 24,
          bold: false,
        }),
      ],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { after: 180 },
      children: [
        new ImageRun({
          type: imageType,
          data: imageBuffer,
          transformation: {
            width: page.image_width,
            height: page.image_height,
          },
          altText: {
            title: page.page_title,
            description,
            name: page.original_name,
          },
        }),
      ],
    })
  );

  return paragraphs;
}

async function main() {
  const payloadPath = process.argv[2];
  if (!payloadPath) {
    console.error("用法: node docx_writer.js <payload.json>");
    process.exit(1);
  }

  const payload = JSON.parse(fs.readFileSync(payloadPath, "utf8"));
  const pages = payload.pages || [];
  const children = [...buildCoverPage(payload)];

  pages.forEach((page, index) => {
    children.push(...buildPageParagraphs(page, index, pages.length));
  });

  const doc = new Document({
    styles: {
      default: {
        document: {
          run: {
            font: "宋体",
            size: 24,
          },
        },
      },
    },
    sections: [
      {
        properties: {
          page: {
            size: {
              width: 12240,
              height: 15840,
            },
            margin: {
              top: 1440,
              right: 1440,
              bottom: 1440,
              left: 1440,
            },
          },
        },
        children,
      },
    ],
  });

  const buffer = await Packer.toBuffer(doc);
  fs.writeFileSync(payload.output_docx, buffer);
  console.log(`[picture_doc] 已写出 Word: ${payload.output_docx}`);
}

main().catch((error) => {
  console.error(error && error.stack ? error.stack : String(error));
  process.exit(1);
});

