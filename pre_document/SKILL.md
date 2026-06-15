---
name: pre_document
description: Use this skill when the user wants to find pages in PDFs that contain specific text and convert those pages to images. It supports both single-PDF processing and an Excel-driven batch mode that reads a designated column, recursively locates matching PDFs under a search root, and renders matched pages as image files for downstream processing.
license: Proprietary. LICENSE.txt has complete terms
---

# 文档预处理指南 (Pre-Document Guide)

## 概述

智能识别合同 PDF 中的关键页面，并将匹配页渲染为图片文件（jpg / png）。支持两种输入模式：

- **单文件模式**：直接传入一个 PDF 文件处理。
- **Excel 批处理模式**：从 Excel 指定列读取 PDF 名称，递归搜索目录内的 PDF 后批量处理。

**识别的页面类型：**
| 类型 | 判断逻辑 | 排除规则 |
|------|---------|---------|
| 首页 | 同时含"甲方"和"乙方"，且有实质内容（自动排除封面），允许跨2页 | — |
| 服务业务 | 必须含"服务内容"触发词（作为章节标题或独立词）+ 至少1个服务关键词，支持延续页（最多2页） | 触发词必须独立出现，不能是句子中的一部分（如"按服务内容收费"不算） |
| 金额 | 包含金额关键词或带货币语境的金额数字 | 排除违约金、赔偿、发票要求等非服务金额的页面 |
| 有效期 | 包含合同有效期关键词 + 具体年月日日期 | 排除仅在条款中顺带提及"服务期限"等词但无具体日期的页面 |
| 签字盖章 | 包含签字/盖章关键词 + 正式签章格式标记 + 甲乙方结构 | 排除仅在条款中提及"合同专用章"但无实际签章区块的页面 |

**支持两种 PDF 类型：**
| 类型 | 文字提取方式 | 速度 |
|------|------------|------|
| 文字版 PDF（可复制文本） | pdfplumber 原生提取 | 快 |
| 扫描版 PDF（图像扫描件） | EasyOCR 识别（`use_ocr=True`） | 较慢 |

**输出目录结构：**
```
{output_base_dir}/
└── {PDF文件名}/
    ├── page_001_首页_服务业务_金额.jpg
    ├── page_003_首页_服务业务_金额.jpg
    ├── page_004_首页_金额_有效期.jpg
    └── page_008_签字盖章.jpg
```

**批处理行为：**
- **串行逐 PDF 处理**：Excel 批处理模式按匹配顺序逐个 PDF 处理，不会一次性加载所有 PDF
- **分批渲染**：每个 PDF 的图片渲染按每批最多 2 张执行，避免内存占用过高
- **独立输出目录**：每个 PDF 的筛选页图片存放在独立的子目录中

---

## 安装依赖

```bash
pip install pdfplumber pdf2image
# 扫描版 PDF 还需：
pip install easyocr
# Excel 批处理模式还需：
pip install pandas openpyxl
# pdf2image 还需要 poppler（Windows 请下载并配置 PATH）
```

---

## 核心函数

```python
import os
import re
import difflib
import numpy as np
import pdfplumber
from pdf2image import convert_from_path


# ─── 识别规则配置 ───────────────────────────────────

# 服务内容触发词（必须含有此词才检查服务关键词）
SERVICE_TRIGGER_WORD = "服务内容"

# 服务业务关键词（支持模糊匹配）
SERVICE_KEYWORDS = [
    "实时评估", "电子评估报告", "楼盘评级", "线上评估",
    "自动回价", "人工回价", "加盖电子签章", "押品评估",
    "自动估值", "房价预期", "API", "SDK",
]

# 金额相关关键词
AMOUNT_KEYWORDS = [
    "合同金额", "含税", "不含税", "人民币", "RMB", "万元",
]

# 合同有效期关键词
VALIDITY_KEYWORDS = [
    "合同有效期", "服务期限", "服务期间", "合同期限", "有效期", "合同期", "合作期限",
]

# 签字盖章关键词
SIGNATURE_KEYWORDS = [
    "签字", "盖章", "授权代表", "经办人", "签章", "签名", "签署",
]

# 首页实质内容标记（区分封面和首页）
FIRST_PAGE_DETAIL_MARKERS = [
    "以下简称", "名称", "地址", "联系", "委托", "受托", "乙方为",
]

# 金额排除关键词（违约金、赔偿等非服务金额的页面不算金额页）
AMOUNT_EXCLUSION_KEYWORDS = [
    "违约金", "违约责任", "赔偿损失", "滞纳金",
    "发票要求", "发票不合格",
]

# 完整签章结构标记（签字盖章页需含正式签章格式，非仅在正文中提及）
COMPLETE_SIGNATURE_MARKERS = [
    "签章页", "签署页", "（盖章）", "(盖章)", "合同专用章",
]


# ─── 模糊匹配 ────────────────────────────────────────

def _fuzzy_match(text: str, keyword: str, threshold: float = 0.65) -> bool:
    """
    滑动窗口 + SequenceMatcher 模糊匹配：
    处理"多几个字"或"少两个字"的情况，如：
      "线上自动评估" 能匹配 "线上评估"
      "电子报告"     能匹配 "电子评估报告"
    """
    if keyword in text:
        return True
    klen = len(keyword)
    for win_size in range(max(3, klen - 1), klen + 4):
        for i in range(len(text) - win_size + 1):
            window = text[i:i + win_size]
            if difflib.SequenceMatcher(None, keyword, window).ratio() >= threshold:
                return True
    return False


# ─── 页面类型判断 ────────────────────────────────────

def _is_cover_page(text: str) -> bool:
    """封面特征：文字极少，或有甲乙方但缺少地址/简称等实质内容。"""
    if len(text.strip()) < 150:
        return True
    if "甲方" in text and "乙方" in text:
        return not any(kw in text for kw in FIRST_PAGE_DETAIL_MARKERS)
    return False


def _is_first_page(text: str) -> bool:
    """首页：同时含甲方和乙方 + 有实质内容 + 不是封面。"""
    if "甲方" not in text or "乙方" not in text:
        return False
    if _is_cover_page(text):
        return False
    return any(kw in text for kw in FIRST_PAGE_DETAIL_MARKERS)


def _is_service_page(text: str, prev_labels: list = None, continuation_count: int = 0) -> tuple:
    """
    服务业务页判断：
    1. 必须含有"服务内容"触发词（作为章节标题或独立词），然后检查服务关键词
    2. 或者前一页是服务业务页，且当前页有服务关键词（延续页，最多2页）

    Returns:
        (is_service_page, is_continuation)
    """
    # 方式1：有触发词（作为章节标题或独立词，不是句子中的一部分）
    if SERVICE_TRIGGER_WORD in text:
        idx = text.find(SERVICE_TRIGGER_WORD)
        before = text[max(0, idx-5):idx] if idx > 0 else ""
        after = text[idx+4:idx+10] if idx+4 < len(text) else ""

        # 独立出现的标志：前面是章节标记、冒号等，或后面紧跟冒号
        is_independent = any([
            "一" in before or "二" in before or "三" in before,  # 章节标记
            "、" in before or "：" in before or ":" in before,  # 标题标记
            "第" in before,  # 第X条
            "：" in after or ":" in after,  # 后面跟冒号
            idx < 10,  # 在页面开头
        ])

        if is_independent:
            hit_count = sum(1 for kw in SERVICE_KEYWORDS if _fuzzy_match(text, kw))
            if hit_count >= 1:
                return (True, False)

    # 方式2：前一页是服务页，当前页有服务关键词（延续页，最多2页）
    if prev_labels and "服务业务" in prev_labels and continuation_count < 2:
        hit_count = sum(1 for kw in SERVICE_KEYWORDS if _fuzzy_match(text, kw))
        if hit_count >= 1:
            return (True, True)

    return (False, False)


def _is_amount_page(text: str) -> bool:
    """
    金额页：精确关键词 + 金额数字正则双重检测。
    含违约金、赔偿等非服务金额的页面自动排除。
    """
    if any(kw in text for kw in AMOUNT_EXCLUSION_KEYWORDS):
        return False
    if any(kw in text for kw in AMOUNT_KEYWORDS):
        return True
    amount_re = re.compile(
        r'(?:RMB|人民币|￥|¥)\s*[\d,]{3,}(?:\.\d+)?'
        r'|[\d,]+(?:\.\d+)?\s*(?:万元|元)'
        r'|[零壹贰叁肆伍陆柒捌玖拾佰仟万亿]+元'
    )
    return bool(amount_re.search(text))


def _is_validity_page(text: str) -> bool:
    """
    合同有效期页：需同时含有效期关键词和具体年月日日期。
    排除仅在条款中顺带提及"服务期限"等词但无具体日期的页面。
    """
    if not any(kw in text for kw in VALIDITY_KEYWORDS):
        return False
    date_re = re.compile(
        r'\d{2,4}[\s_]*年[\s_]*\d{1,2}[\s_]*月[\s_]*\d{1,2}[\s_]*日'
        r'|20\d{2}[\s_]*[./\-][\s_]*\d{1,2}[\s_]*[./\-][\s_]*\d{1,2}'
    )
    return bool(date_re.search(text))


def _is_signature_page(text: str) -> bool:
    """
    签字盖章页：需同时满足：
    1. 含签字盖章关键词
    2. 含正式签章格式标记（如"（盖章）""签章页"等）
    3. 含签章区块结构（甲方和乙方同时出现）
    """
    if not any(kw in text for kw in SIGNATURE_KEYWORDS):
        return False
    if not any(kw in text for kw in COMPLETE_SIGNATURE_MARKERS):
        return False
    # 检查是否有签章区块结构（甲方和乙方同时出现）
    has_jia = "甲方" in text
    has_yi = "乙方" in text
    return has_jia and has_yi


def _classify_page(text: str, prev_labels: list = None, service_continuation_count: int = 0) -> tuple:
    """
    判断页面类型，返回命中的所有类型标签列表和服务延续计数。
    一页可能同时命中多个类型（如金额和有效期在同一页）。

    Args:
        text: 页面文本
        prev_labels: 前一页的标签列表（用于判断服务内容延续页）
        service_continuation_count: 当前服务内容延续页计数

    Returns:
        (labels, new_service_continuation_count)
    """
    labels = []
    new_count = 0

    if _is_first_page(text):
        labels.append("首页")

    # 服务业务页判断
    is_service, is_continuation = _is_service_page(text, prev_labels, service_continuation_count)
    if is_service:
        labels.append("服务业务")
        if is_continuation:
            new_count = service_continuation_count + 1
        else:
            new_count = 0  # 重新开始计数

    if _is_amount_page(text):
        labels.append("金额")
    if _is_validity_page(text):
        labels.append("有效期")
    if _is_signature_page(text):
        labels.append("签字盖章")

    return labels, new_count


# ─── 主函数 ──────────────────────────────────────────

def process_contract_pdf(
    pdf_path: str,
    output_base_dir: str = ".",
    dpi: int = 200,
    fmt: str = "jpg",
    use_ocr: bool = True,
    langs: list = None,
) -> dict:
    """
    识别合同 PDF 中的关键页面，将匹配页转为图片，
    保存到以 PDF 文件名命名的子目录中。

    Args:
        pdf_path:        输入 PDF 文件路径
        output_base_dir: 输出根目录（默认当前目录）
        dpi:             渲染分辨率（默认 200）
        fmt:             输出图片格式，"jpg" 或 "png"（默认 "jpg"）
        use_ocr:         是否使用 EasyOCR（默认 True，同时支持文字版和扫描版 PDF）
        langs:           OCR 语言列表，默认 ['ch_sim', 'en']

    Returns:
        dict: {
            "pdf_path": str,           # 输入 PDF 路径
            "output_dir": str,         # 输出目录
            "raw_output_dir": str,     # 原始图片目录（当前与 output_dir 相同）
            "page_results": {          # 页面识别结果
                page_num: {
                    "labels": [...],
                    "image_path": "..."
                }
            }
        }
    """
    if langs is None:
        langs = ['ch_sim', 'en']

    stem = os.path.splitext(os.path.basename(pdf_path))[0]
    output_dir = os.path.join(output_base_dir, stem)
    os.makedirs(output_dir, exist_ok=True)

    # 第一步：逐页提取文字并分类
    page_results = {}
    first_page_found = False
    first_page_num = None
    prev_labels = None
    service_continuation_count = 0
    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            if use_ocr:
                pil_imgs = convert_from_path(
                    pdf_path, dpi=dpi, first_page=page_num, last_page=page_num
                )
                import easyocr, numpy as np
                reader = easyocr.Reader(langs, gpu=True)
                ocr_results = reader.readtext(np.array(pil_imgs[0]))
                text = " ".join(t for _, t, _ in ocr_results)
            else:
                text = page.extract_text() or ""

            labels, service_continuation_count = _classify_page(text, prev_labels, service_continuation_count)
            if "首页" in labels:
                if first_page_found:
                    if page_num == first_page_num + 1:
                        pass  # 允许首页跨 2 页
                    else:
                        labels.remove("首页")
                else:
                    first_page_found = True
                    first_page_num = page_num
            if labels:
                page_results[page_num] = {"labels": labels, "image_path": None}
            prev_labels = labels if labels else None

    # 第二步：只渲染匹配页，保存为图片
    for page_num, info in page_results.items():
        pil_imgs = convert_from_path(
            pdf_path, dpi=dpi, first_page=page_num, last_page=page_num
        )
        label_str = "_".join(info["labels"])
        filename = f"page_{page_num:03d}_{label_str}.{fmt}"
        out_path = os.path.join(output_dir, filename)
        pil_imgs[0].save(out_path)
        info["image_path"] = out_path

    return page_results
```

---

## 使用示例

```python
from pre_document import process_contract_pdf

# 基本用法（文字版 PDF）
results = process_contract_pdf("contract.pdf", output_base_dir="./output")
for page_num, info in results.items():
    print(f"第 {page_num:3d} 页：{info['labels']}  →  {info['image_path']}")

# 扫描版 PDF（启用 OCR）
results = process_contract_pdf(
    "scanned_contract.pdf",
    output_base_dir="./output",
    use_ocr=True
)

# 高分辨率 PNG 输出
results = process_contract_pdf(
    "contract.pdf",
    output_base_dir="./output",
    dpi=300,
    fmt="png"
)
```

---

## 命令行使用

### 单文件模式

```bash
# 基本用法（默认启用 OCR，支持扫描版和文字版）
python pre_document.py contract.pdf

# 指定输出目录
python pre_document.py contract.pdf --output ./output

# 仅文字版 PDF（禁用 OCR，速度更快）
python pre_document.py contract.pdf --no-ocr

# 高分辨率 PNG 输出
python pre_document.py contract.pdf --dpi 300 --fmt png
```

### Excel 批处理模式

```bash
# 从 Excel 指定列读取 PDF 名称，递归搜索目录后批量处理
python pre_document.py \
  --excel ./contracts.xlsx \
  --pdf-column 合同文件名 \
  --search-root ./pdf_root \
  --output ./output

# 指定工作表
python pre_document.py \
  --excel ./contracts.xlsx \
  --pdf-column 合同文件名 \
  --search-root ./pdf_root \
  --sheet-name Sheet1 \
  --output ./output

# 查看所有参数
python pre_document.py --help
```

### Excel 批处理匹配规则

- 从 `--pdf-column` 指定列读取 PDF 名称，自动忽略空值。
- Excel 中重复出现的名称会先按归一化结果自动去重，再进入搜索流程。
- `--search-root` 下会进行**递归搜索**，扫描所有 PDF 文件。
- 若单元格值是 `xxx.pdf`，按完整文件名匹配；若是 `xxx`，按 stem 匹配。
- 匹配过程大小写不敏感。
- 若同名 PDF 命中多个文件，会先按完整路径排序，再取第一个继续处理，并输出 warning。
- 若 Excel 中某项未命中任何 PDF，只输出 warning 并跳过，不中断整批任务。

**单文件模式示例输出：**
```
[pre_document] 'contract'  共 8 页，开始识别...
  + 第   1 页  [首页 | 服务业务 | 金额]
  + 第   3 页  [首页 | 服务业务 | 金额]
  + 第   4 页  [首页 | 金额 | 有效期]
  + 第   8 页  [签字盖章]

[pre_document] 渲染 4 页 → ./contract
  已保存: page_001_首页_服务业务_金额.jpg
  已保存: page_003_首页_服务业务_金额.jpg
  已保存: page_004_首页_金额_有效期.jpg
  已保存: page_008_签字盖章.jpg
[pre_document] 完成，共导出 4 页
```

**Excel 批处理示例输出：**
```
[pre_document] Excel 目标总数: 6，去重后: 5，匹配成功: 4，未匹配: 1
[pre_document] 搜索目录: D:/pdf_root，递归发现 PDF: 28
[warning] 名称 'contract.pdf' 匹配到 2 个 PDF，已选用排序后的第一个: D:/pdf_root/a/contract.pdf
[warning] 未找到 PDF: missing_contract

[pre_document] (1/4) 处理文件: D:/pdf_root/a/contract.pdf
...

[pre_document] 批处理完成：成功处理 4 个 PDF，未匹配 1 个
```

---

## 与 picture skill 联动

```python
from pre_document import process_contract_pdf
from picture_processor import blur_money

# 第一步：从 PDF 提取含金额的页面
results = process_contract_pdf("contract.pdf", output_base_dir="./pages")

# 第二步：对金额页进行金额脱敏
for page_num, info in results.items():
    if "金额" in info["labels"]:
        out = info["image_path"].replace(".jpg", "_desensitized.jpg")
        blur_money(info["image_path"], out)
        print(f"第 {page_num} 页金额脱敏完成 → {out}")
```

---

## 参数说明速查

### 核心函数参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `pdf_path` | — | 输入 PDF 文件路径 |
| `output_base_dir` | `"."` | 输出根目录（自动创建以 PDF 名命名的子目录） |
| `dpi` | `200` | 渲染分辨率（建议 150-300） |
| `fmt` | `"jpg"` | 输出格式：`"jpg"` 或 `"png"` |
| `use_ocr` | `True` | 默认开启 EasyOCR，同时支持文字版和扫描版 PDF |
| `langs` | `['ch_sim', 'en']` | OCR 语言列表 |

### CLI 参数

| 参数 | 是否必填 | 说明 |
|------|----------|------|
| `pdf` | 单文件模式必填 | 单个 PDF 文件路径 |
| `--excel` | 批处理模式必填 | Excel 文件路径 |
| `--pdf-column` | 批处理模式必填 | Excel 中存放 PDF 名称的列名 |
| `--search-root` | 批处理模式必填 | 递归搜索 PDF 的根目录 |
| `--sheet-name` | 可选 | Excel 工作表名，默认读取第一个工作表 |
| `--output`, `-o` | 可选 | 输出根目录，默认当前目录 |
| `--dpi` | 可选 | 渲染分辨率，默认 `200` |
| `--fmt` | 可选 | 输出格式：`jpg` / `png` |
| `--no-ocr` | 可选 | 禁用 OCR，仅适合文字版 PDF |
| `--langs` | 可选 | OCR 语言列表，默认 `ch_sim en` |

---

## 识别规则说明

### 首页识别
- 必须同时含有"甲方"和"乙方"
- 必须含有实质内容标记（以下简称、名称、地址、联系、委托、受托、乙方为）
- **自动排除封面**：纯封面页文字极少（<150字）或含甲乙方但无实质内容
- **允许首页跨2页**：如果第N页是首页，第N+1页也可以标记为首页（首页内容较多时）

### 服务业务页识别（触发词 + 延续页）

**核心策略：**
1. **触发词机制**：必须含有"服务内容"这个词，且必须作为章节标题或独立词出现（不能是句子中的一部分）
2. **独立出现判断**：检查"服务内容"前后字符，满足以下任一条件视为独立：
   - 前面有章节标记（一、二、三、第X条）
   - 前面有标题标记（、：:）
   - 后面紧跟冒号（：:）
   - 在页面开头（前10个字符内）
3. **服务关键词验证**：触发词独立出现后，至少需要1个服务关键词（支持模糊匹配）
4. **延续页支持**：如果前一页是服务业务页，当前页有服务关键词，也算服务页（最多延续2页，避免连锁反应）

**支持的服务关键词（模糊匹配）：**
- 实时评估、电子评估报告、楼盘评级、线上评估
- 自动回价、人工回价、加盖电子签章、押品评估
- 自动估值、房价预期、API、SDK

**示例：**
- ✓ "一、服务内容：乙方提供自动估值服务" → 触发（章节标记 + 冒号）
- ✓ "服务内容包括：楼盘评级、线上评估" → 触发（冒号 + 多个关键词）
- ✗ "乙方有权按服务内容收取费用" → 不触发（句子中的一部分）
- ✓ 第3页有"服务内容"触发，第4页有API/SDK → 第4页作为延续页保留

### 金额页识别
- 精确关键词：合同金额、含税、不含税、人民币、RMB、万元
- 数字正则（要求货币语境）：货币符号+数字（如 ￥10,000）、数字+元/万元、中文大写金额
- **自动排除**：含违约金、违约责任、赔偿损失、滞纳金、发票要求、发票不合格等页面

### 有效期页识别
- 必须含有效期关键词（合同有效期、服务期限、服务期间、合同期限、有效期、合同期、合作期限）
- **必须含有具体日期**（如"2025年12月1日"），兼容 OCR 噪声（数字与年月日之间的空格或下划线）
- 仅在条款中顺带提及"服务期限"但无实际日期的页面自动排除

### 签字盖章页识别
- 必须含签字/盖章基础关键词（签字、盖章、授权代表、经办人、签章、签名、签署）
- **必须含正式签章格式标记**：`签章页`、`签署页`、`（盖章）`、`(盖章)`、`合同专用章`
- **必须含签章区块结构**：甲方和乙方同时出现（如"甲方（盖章）"和"乙方（盖章）"）
- 仅在条款中描述"签字并加盖公章后即为生效"等语句但无实际签章区块的页面自动排除

### 注意事项

- **默认启用 OCR 和 GPU**：`use_ocr=True`，EasyOCR 默认尝试使用 GPU（CUDA），无 GPU 时自动回退 CPU。若确认为纯文字版 PDF 且追求速度，可设 `use_ocr=False`（命令行加 `--no-ocr`）。
- **首次运行 OCR**：EasyOCR 会自动下载模型文件（约 100-300MB），存储在 `~/.EasyOCR/model/` 目录，之后离线可用。
- **dpi 建议**：普通阅读用 150，后续需要 OCR 处理建议 200-300，过高会导致文件偏大。
- **一页多类型**：一页可能同时命中多个类型，文件名会包含所有标签，如 `page_004_首页_金额_有效期.jpg`。
- **批处理搜索规则**：Excel 批处理模式会在 `--search-root` 下递归搜索 PDF，并对 Excel 中重复名称自动去重。
- **同名文件冲突**：若目录中存在多个同名 PDF，会按完整路径排序后选第一个继续处理，并输出 warning。
- **未命中项处理**：Excel 中未找到对应 PDF 的名称只会告警，不会中断整批任务。
- **Excel 依赖**：批处理模式需要 `pandas`；处理 `.xlsx` 时通常还需要 `openpyxl`。
- **pdf2image 依赖 poppler**：Windows 需手动下载 poppler 并配置 PATH。
