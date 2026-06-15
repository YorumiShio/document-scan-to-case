---
name: picture_doc
description: 当用户需要把图片处理与 Word 生成串成一条固定流程时使用此 skill。它适用于单张图片或目录批量图片：先复用 picture skill 对图片执行“先框选固定内容，再按客户确认可选金额脱敏”的处理，再把处理后的图片按固定模板汇总生成 .docx 文档。适合输出“仅框选版”或“框选+金额脱敏版” Word。
license: Proprietary. LICENSE.txt has complete terms
---

# 图片处理转 Word 指南 (Picture Doc Guide)

## 概述

`picture_doc` 是一个**长期固定业务流程 skill**，用于把现有图片处理能力与 Word 生成能力串联成完整流水线。

**默认处理顺序：**
1. 先框选固定内容
2. 再默认进行金额脱敏（可通过 `--no-blur-money` 关闭）
3. 将处理后的图片按固定模板输出为 `.docx`

**支持两种输出模式：**
- **框选+脱敏版**（默认）：框选固定内容后，再进行金额脱敏
- **仅框选版**：只框选固定内容，不做金额脱敏（使用 `--no-blur-money`）

**批处理行为：**
- **分批处理**：图片按每批最多 2 张处理，避免内存占用过高
- **递归收集**：支持递归收集按 PDF 分目录存放的图片
- **顺序稳定**：按完整路径排序，保证同一份 PDF 的页面顺序稳定

**输入形式：**
- 单张图片文件
- 图片目录（批量处理）

**输出形式：**
- 一个固定版式的 `.docx` Word 文档

**底层复用：**
- 图片处理：复用 `picture/scripts/picture_processor.py` 中的 `process_document(...)`
- Word 生成：使用 Python `python-docx` 生成 `.docx`

---

## 流程说明

### 固定流水线

对每张输入图片，统一执行：

```text
输入图片
  -> 框选固定内容
  -> （可选）金额脱敏
  -> 收集处理结果
  -> 写入 Word
```

### Word 版式

首版采用稳定的固定模板：

1. 首页：文档标题、可选副标题、处理摘要
2. 正文：每张处理后的图片独立一页
3. 标题规则：
   - 若一个 Word 中包含多份 PDF，则每份 PDF 只在其第 1 页生成一次标题
   - 标题使用 Word 的“标题 4”样式，因此可以出现在自动目录中
   - 标题内容：优先识别该页顶部字体最大的标题内容；识别失败时回退为文件名
   - 标题编号按 PDF 份数编号，例如 `①`、`②`、`③`
4. 页面内容：标题页显示标题后再插入图片，其余页仅插入图片本体
5. 页与页之间自动分页

---

## 命令行用法

```bash
python picture_doc/scripts/picture_doc.py <input> <output.docx> [options]
```

### 参数

- `input`：输入图片文件、图片目录，或按 PDF 分目录存放的拆页图片目录（支持递归收集）
- `output`：输出 `.docx` 路径
- `--no-blur-money`：关闭金额脱敏，仅框选
- `--title`：文档标题
- `--subtitle`：副标题/批次说明
- `--pattern`：目录模式，默认 `*.jpg *.jpeg *.png`
- `--langs`：OCR 语言列表，默认 `ch_sim en`
- `--image-width`：插图宽度，默认 520（内部会换算为 Word 页面宽度）
- `--no-summary`：不在首页写处理摘要
- `--verbose`：输出详细日志

---

## 使用示例

### 示例一：生成默认版（框选+脱敏）

```bash
python picture_doc/scripts/picture_doc.py \
  "D:/data/input_images" \
  "D:/data/processed.docx" \
  --title "合同图片处理结果" \
  --subtitle "框选+金额脱敏版"
```

### 示例二：生成仅框选版

```bash
python picture_doc/scripts/picture_doc.py \
  "D:/data/input_images" \
  "D:/data/only_boxed.docx" \
  --no-blur-money \
  --title "合同图片处理结果" \
  --subtitle "仅框选版"
```

### 示例三：处理单张图片

```bash
python picture_doc/scripts/picture_doc.py \
  "D:/data/page_001.jpg" \
  "D:/data/page_001_report.docx" \
  --title "单页处理结果"
```

---

## Python 接口

```python
build_picture_doc(
    input_paths,
    output_docx,
    blur_money=True,
    title=None,
    subtitle=None,
    image_width=520,
    include_summary=True,
    langs=None,
    verbose=False,
)
```

### 行为说明

- 批量遍历图片输入，按每批最多 2 张处理
- 逐张调用 `process_document(image_path, output_path, box_service=True, blur_money_flag=True)`
- 支持递归收集按 PDF 分目录存放的图片
- 若输入图片来自多份 PDF 的拆页结果，则按图片所在目录识别 PDF 归属，并按完整路径排序，保证同一份 PDF 的页面顺序稳定
- 每份 PDF 只在其第 1 页写入一次标题，标题样式为 Word”标题 4”，可进入目录
- 标题编号按 PDF 份数编号，不按图片页编号
- 收集每张图的：
  - 原始文件名
  - 输出图片路径
  - 页序号
  - 所属 PDF
  - 处理方式
  - `service_count`
  - `money_count`
- 最后统一生成 `.docx`

---

## 依赖

### Python

需具备 `picture` skill 所需依赖，例如：

```bash
pip install easyocr opencv-python numpy python-docx
```

### Python

Word 生成依赖 `python-docx`：

```bash
pip install python-docx
```

---

## 注意事项

- **默认脱敏**：默认生成"框选+脱敏版"，如需仅框选使用 `--no-blur-money`
- **递归收集**：支持递归收集按 PDF 分目录存放的图片，按完整路径排序
- **分批处理**：图片按每批最多 2 张处理，避免内存占用过高
- 若输入为目录，图片顺序按完整路径排序写入 Word；当目录下包含多份 PDF 的拆页子目录时，会先按子目录分组再按页码顺序处理
- 文档为新生成文档，不修改已有 `.docx`
- 本 skill 适合固定流程，不建议把业务排版继续塞回底层 `picture` skill
