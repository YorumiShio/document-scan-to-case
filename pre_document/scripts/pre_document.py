# -*- coding: utf-8 -*-
from __future__ import annotations

"""
文档预处理工具 (Pre-Document Processor)
智能识别合同 PDF 中的关键页面并转为图片。

识别类型：首页（甲乙方）、服务业务页、金额页、合同有效期页、签字盖章页

依赖安装:
    pip install pdfplumber pdf2image
    # 扫描版 PDF 还需: pip install easyocr
    # Excel 批处理模式还需: pip install pandas openpyxl
"""

import difflib
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pdfplumber
from pdf2image import convert_from_path

SUPPORTED_EXCEL_SUFFIXES = {".xlsx", ".xls", ".xlsm", ".xlsb"}


# ─────────────────────────────────────────────
# 识别规则配置
# ─────────────────────────────────────────────

# 服务内容触发词（必须含有此词才检查服务关键词）
SERVICE_TRIGGER_WORD = "服务内容"
SERVICE_TRIGGER_VARIANTS = ["服务内容", "采购内容"]

# 服务内容锚点标记（用于精确识别服务内容章节起始页）
SERVICE_ANCHOR_MARKERS = [
    "专项服务",
    "数据服务内容",
]

# 服务业务关键词（支持模糊匹配）
SERVICE_KEYWORDS = [
    "实时评估", "电子评估报告", "楼盘评级", "线上评估",
    "自动回价", "人工回价", "加盖电子签章", "押品评估",
    "自动估值", "房价预期", "API", "SDK",
]

# 服务业务排除关键词（命中这些通常说明已进入响应时间、知识产权、违约责任等章节，不应继续当作服务业务页）
SERVICE_EXCLUSION_KEYWORDS = [
    "系统服务响应时间", "服务响应时间", "响应时间", "工作时间", "服务时间",
    "质量承诺", "知识产权", "违约责任", "保密义务", "争议条款", "其他",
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


# ─────────────────────────────────────────────
# 内部工具
# ─────────────────────────────────────────────

_reader_cache: dict = {}

# OCR 预处理模式：off | light | strong
OCR_PREPROCESS_MODE = 'light'


def print_warning(message: str) -> None:
    print(f"[warning] {message}", file=sys.stderr)


def _prepare_image_for_ocr(image: np.ndarray, mode: str = 'light') -> np.ndarray:
    """
    为 OCR 做图像预处理，增强对比度以提高识别准确率。

    Args:
        image: 输入图像（BGR 格式）
        mode: 预处理模式
            - 'off': 不做任何预处理
            - 'light': 轻量增强（CLAHE + 对比度调整）
            - 'strong': 强力增强（CLAHE + 自适应二值化 + 形态学处理）

    Returns:
        预处理后的图像（BGR 格式，坐标系不变）
    """
    if mode == 'off':
        return image

    # 转为灰度图
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 降噪
    gray = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)

    # CLAHE（对比度受限自适应直方图均衡化）- 核心增强步骤
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    if mode == 'strong':
        # 强力模式：自适应二值化
        binary = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, blockSize=11, C=2
        )
        # 形态学闭运算，连接断裂的笔画
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        enhanced = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    else:
        # 轻量模式：对比度和亮度调整
        enhanced = cv2.convertScaleAbs(enhanced, alpha=1.3, beta=10)

    # 转回 BGR 格式（EasyOCR 需要 3 通道）
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def _get_reader(langs: list):
    try:
        import easyocr
    except ImportError:
        raise ImportError("use_ocr=True 需要安装 easyocr：pip install easyocr")
    key = tuple(sorted(langs))
    if key not in _reader_cache:
        print(f"[EasyOCR] 首次加载模型，语言: {list(langs)}（约需 10-30 秒）...")
        _reader_cache[key] = easyocr.Reader(list(langs), gpu=True)
    return _reader_cache[key]


def _extract_page_text(page, page_num: int, pdf_path: str,
                       use_ocr: bool, dpi: int, langs: list) -> str:
    """提取单页文字：文字版用 pdfplumber，扫描版用 EasyOCR。"""
    if use_ocr:
        pil_imgs = convert_from_path(
            pdf_path, dpi=dpi, first_page=page_num, last_page=page_num
        )
        # 应用图像预处理增强识别准确率
        image = np.array(pil_imgs[0])
        prepared = _prepare_image_for_ocr(image, mode=OCR_PREPROCESS_MODE)
        reader = _get_reader(langs)
        ocr_results = reader.readtext(prepared)
        return " ".join(t for _, t, _ in ocr_results)
    return page.extract_text() or ""


def _fuzzy_match(text: str, keyword: str, threshold: float = 0.65) -> bool:
    """
    模糊匹配：检查文本中是否存在与关键词相似的片段。
    通过滑动窗口 + SequenceMatcher 处理多几个字或少几个字的情况。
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


def _contains_any(text: str, keywords: list) -> bool:
    """精确包含检查：文本中含有列表中任意一个关键词。"""
    return any(kw in text for kw in keywords)


def _chunked(items: list, chunk_size: int):
    """将列表按指定大小切分成批次迭代器。"""
    for i in range(0, len(items), chunk_size):
        yield items[i:i + chunk_size]


def _normalize_excel_columns(df):
    result = df.copy()
    result.columns = [str(column).strip() for column in result.columns]
    return result


def _resolve_existing_file(path: str | os.PathLike[str], label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError(f"{label}不存在: {resolved}")
    return resolved


def _resolve_existing_dir(path: str | os.PathLike[str], label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists() or not resolved.is_dir():
        raise FileNotFoundError(f"{label}不存在: {resolved}")
    return resolved


def _resolve_pdf_file(path: str | os.PathLike[str]) -> Path:
    resolved = _resolve_existing_file(path, "PDF 文件")
    if resolved.suffix.casefold() != ".pdf":
        raise ValueError(f"输入文件不是 PDF: {resolved}")
    return resolved


def normalize_pdf_name(name: str) -> dict | None:
    """
    归一化 Excel 中的 PDF 名称。

    返回:
        {
            "display_name": 原始文件名（去前后空白后），
            "match_key": 匹配索引使用的 key，
            "dedupe_key": 去重使用的 key（忽略 .pdf 后缀差异），
            "match_mode": "filename" 或 "stem",
        }
    """
    if name is None:
        return None

    cleaned = str(name).strip()
    if not cleaned:
        return None

    base_name = cleaned.replace("\\", "/").rsplit("/", 1)[-1]
    if not base_name:
        return None

    has_pdf_suffix = base_name.casefold().endswith(".pdf")
    if has_pdf_suffix:
        dedupe_key = base_name[:-4].casefold()
        match_key = base_name.casefold()
        match_mode = "filename"
    else:
        dedupe_key = base_name.casefold()
        match_key = base_name.casefold()
        match_mode = "stem"

    return {
        "display_name": base_name,
        "match_key": match_key,
        "dedupe_key": dedupe_key,
        "match_mode": match_mode,
    }


def read_target_pdf_names(
    excel_path: str | os.PathLike[str],
    column_name: str,
    sheet_name: str | None = None,
) -> tuple[list[dict], int]:
    """读取 Excel 指定列中的 PDF 名称，并按归一化结果去重。"""
    resolved_excel_path = _resolve_existing_file(excel_path, "Excel 文件")
    if resolved_excel_path.suffix.casefold() not in SUPPORTED_EXCEL_SUFFIXES:
        raise ValueError(
            f"不支持的 Excel 文件类型: {resolved_excel_path.suffix}，"
            f"支持: {', '.join(sorted(SUPPORTED_EXCEL_SUFFIXES))}"
        )

    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "Excel 批处理模式需要安装 pandas；读取 .xlsx 通常还需要 openpyxl："
            "pip install pandas openpyxl"
        ) from exc

    read_kwargs = {"dtype": str}
    if sheet_name is not None:
        read_kwargs["sheet_name"] = sheet_name

    try:
        df = pd.read_excel(resolved_excel_path, **read_kwargs).fillna("")
    except ImportError as exc:
        raise ImportError(
            "读取 Excel 需要相应引擎；如果是 .xlsx，请安装 openpyxl：pip install openpyxl"
        ) from exc

    df = _normalize_excel_columns(df)
    normalized_column_name = str(column_name).strip()
    if normalized_column_name not in df.columns:
        available = ", ".join(str(column) for column in df.columns)
        raise ValueError(f"Excel 中未找到列: {normalized_column_name}。可用列: {available}")

    total_non_empty = 0
    unique_targets: list[dict] = []
    seen: set[str] = set()
    for raw_name in df[normalized_column_name]:
        # 拆分包含多个编号的单元格（支持顿号、逗号、分号等分隔符）
        split_names = re.split(r'[、,，;；]', str(raw_name))

        for split_name in split_names:
            normalized = normalize_pdf_name(split_name)
            if normalized is None:
                continue
            total_non_empty += 1
            if normalized["dedupe_key"] in seen:
                continue
            seen.add(normalized["dedupe_key"])
            unique_targets.append(normalized)

    return unique_targets, total_non_empty


def index_pdfs(search_root: str | os.PathLike[str]) -> dict:
    """递归扫描根目录下所有 PDF，并建立文件名/stem 索引。"""
    resolved_search_root = _resolve_existing_dir(search_root, "搜索目录")

    all_pdfs = sorted(
        {
            path.resolve()
            for path in resolved_search_root.rglob("*")
            if path.is_file() and path.suffix.casefold() == ".pdf"
        },
        key=lambda path: str(path).lower(),
    )

    file_name_index: dict[str, list[Path]] = {}
    stem_index: dict[str, list[Path]] = {}
    for pdf_path in all_pdfs:
        file_name_index.setdefault(pdf_path.name.casefold(), []).append(pdf_path)
        stem_index.setdefault(pdf_path.stem.casefold(), []).append(pdf_path)

    return {
        "search_root": resolved_search_root,
        "all_pdfs": all_pdfs,
        "file_name": file_name_index,
        "stem": stem_index,
    }


def match_pdf_names_to_paths(names: list[dict], pdf_index: dict) -> tuple[list[dict], list[str]]:
    """将 Excel 中的 PDF 名称映射到搜索目录中的真实 PDF 路径。"""
    matches: list[dict] = []
    unmatched: list[str] = []

    for item in names:
        index_name = "file_name" if item["match_mode"] == "filename" else "stem"
        candidates = pdf_index[index_name].get(item["match_key"], [])
        if not candidates:
            unmatched.append(item["display_name"])
            continue

        chosen = candidates[0]
        if len(candidates) > 1:
            print_warning(
                f"名称 '{item['display_name']}' 匹配到 {len(candidates)} 个 PDF，"
                f"已选用排序后的第一个: {chosen}"
            )

        matches.append(
            {
                "requested_name": item["display_name"],
                "pdf_path": chosen,
                "match_count": len(candidates),
            }
        )

    return matches, unmatched


# ─────────────────────────────────────────────
# 各类型页面判断
# ─────────────────────────────────────────────

def _is_cover_page(text: str) -> bool:
    """
    判断是否为封面。
    封面特征：文字极少，或虽含甲乙方但缺少地址/简称等实质内容。
    """
    if len(text.strip()) < 150:
        return True
    if "甲方" in text and "乙方" in text:
        return not _contains_any(text, FIRST_PAGE_DETAIL_MARKERS)
    return False


def _is_first_page(text: str) -> bool:
    """
    判断是否为首页（甲乙双方信息页）。
    条件：同时含甲方和乙方 + 有实质内容 + 不是封面。

    允许首页包含服务内容的开始部分（很多合同首页就包含服务内容章节）。
    """
    if "甲方" not in text or "乙方" not in text:
        return False
    if _is_cover_page(text):
        return False

    # 检查是否有首页实质内容标记
    has_detail_markers = _contains_any(text, FIRST_PAGE_DETAIL_MARKERS)
    if not has_detail_markers:
        return False

    # 如果有首页实质内容标记，即使包含服务内容也算首页
    # 这是因为很多合同的首页就包含了服务内容的开始部分
    return True


def _is_service_page(text: str, prev_labels: list = None, continuation_count: int = 0) -> tuple:
    normalized_text = re.sub(r'\s+', '', text or '')
    if not normalized_text:
        return (False, False)

    # 检查 1.x 编号（服务内容章节开始）
    service_numberings_1x = re.findall(r'(?<!\d)1\.\d+(?:\.\d+)*(?!\d)', normalized_text)

    # 检查 2.x、3.x 等编号（服务内容延续页）
    service_numberings_2x_plus = re.findall(r'(?<!\d)[2-9]\.\d+(?:\.\d+)*(?!\d)', normalized_text)

    trigger_word_found = None
    for trigger in SERVICE_TRIGGER_VARIANTS:
        if trigger in normalized_text:
            trigger_word_found = trigger
            break

    anchor_marker_found = None
    for marker in SERVICE_ANCHOR_MARKERS:
        if marker in normalized_text:
            anchor_marker_found = marker
            break

    has_exclusion_keyword = any(exclusion in normalized_text for exclusion in SERVICE_EXCLUSION_KEYWORDS)

    # 方式1：有触发词 + 锚点标记 + 1.x 编号
    if trigger_word_found and anchor_marker_found and len(service_numberings_1x) >= 1:
        return (True, False)

    # 方式2：前一页是服务业务页，当前页有 1.x 编号
    if prev_labels and '服务业务' in prev_labels and service_numberings_1x:
        return (True, True)

    # 方式3：前一页是首页且含服务内容，当前页有 2.x/3.x 等编号（服务内容延续页）
    if prev_labels and '首页' in prev_labels and service_numberings_2x_plus:
        # 检查是否有服务关键词，避免误判
        has_service_keyword = any(kw in text for kw in SERVICE_KEYWORDS)
        if has_service_keyword and not has_exclusion_keyword:
            return (True, True)

    # 方式4：前一页是服务业务页，当前页有 2.x/3.x 等编号
    # 续页也必须继续出现明确的服务关键词，避免把响应时间、知识产权、违约责任等普通条款误判为服务业务页
    if prev_labels and '服务业务' in prev_labels and service_numberings_2x_plus:
        has_service_keyword = any(kw in text for kw in SERVICE_KEYWORDS)
        if has_service_keyword and not has_exclusion_keyword:
            return (True, True)

    return (False, False)


def _is_amount_page(text: str) -> bool:
    """
    判断是否为金额页。
    精确关键词 + 金额数字正则双重检测。
    含违约金、赔偿等非服务金额的页面自动排除。
    """
    if _contains_any(text, AMOUNT_EXCLUSION_KEYWORDS):
        return False
    if _contains_any(text, AMOUNT_KEYWORDS):
        return True
    amount_re = re.compile(
        r'(?:RMB|人民币|￥|¥)\s*[\d,]{3,}(?:\.\d+)?'
        r'|[\d,]+(?:\.\d+)?\s*(?:万元|元)'
        r'|[零壹贰叁肆伍陆柒捌玖拾佰仟万亿]+元'
    )
    return bool(amount_re.search(text))


def _is_validity_page(text: str) -> bool:
    """
    判断是否为合同有效期页。
    需同时含有效期关键词和具体日期（年月日格式），
    排除仅在条款正文中顺带提及"服务期限"等词的页面。
    """
    if not _contains_any(text, VALIDITY_KEYWORDS):
        return False
    date_re = re.compile(r'\d{2,4}[\s_]*年[\s_]*\d{1,2}[\s_]*月[\s_]*\d{1,2}[\s_]*日|20\d{2}[\s_]*[./\-][\s_]*\d{1,2}[\s_]*[./\-][\s_]*\d{1,2}')
    return bool(date_re.search(text))


def _is_signature_page(text: str) -> bool:
    """
    判断是否为签字盖章页。
    需同时满足：
    1. 含签字盖章关键词
    2. 含正式签章格式标记（如"（盖章）""签章页"等）
    3. 含签章区块结构（如"甲方"、"乙方"同时出现）
    """
    if not _contains_any(text, SIGNATURE_KEYWORDS):
        return False
    if not _contains_any(text, COMPLETE_SIGNATURE_MARKERS):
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


# ─────────────────────────────────────────────
# 主功能
# ─────────────────────────────────────────────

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

    识别的页面类型：
        首页     — 含甲方/乙方且有实质内容（自动排除封面）
        服务业务 — 含服务功能关键词（支持模糊匹配）
        金额     — 含金额相关内容
        有效期   — 含合同有效期内容
        签字盖章 — 含签字/盖章相关内容

    输出目录结构：
        {output_base_dir}/{PDF文件名}/page_{页码:03d}_{类型}.{fmt}

    Args:
        pdf_path:        输入 PDF 文件路径
        output_base_dir: 输出根目录（默认当前目录）
        dpi:             渲染分辨率（默认 200）
        fmt:             输出图片格式，"jpg" 或 "png"（默认 "jpg"）
        use_ocr:         是否使用 EasyOCR（默认 True，支持扫描版 PDF）
        langs:           OCR 语言列表，默认 ['ch_sim', 'en']

    Returns:
        dict: {page_num: {"labels": [...], "image_path": "..."}}
    """
    resolved_pdf_path = _resolve_pdf_file(pdf_path)

    if langs is None:
        langs = ['ch_sim', 'en']

    stem = resolved_pdf_path.stem
    pdf_output_dir = os.path.join(output_base_dir, stem)
    raw_output_dir = os.path.join(pdf_output_dir, "raw")
    processed_output_dir = os.path.join(pdf_output_dir, "processed")
    os.makedirs(raw_output_dir, exist_ok=True)

    # ── 第一步：逐页提取文字并分类 ──────────────────────
    page_results = {}
    first_page_found = False
    first_page_num = None
    prev_labels = None
    service_continuation_count = 0
    with pdfplumber.open(resolved_pdf_path) as pdf:
        total = len(pdf.pages)
        print(f"[pre_document] '{stem}'  共 {total} 页，开始识别...")
        for page_num, page in enumerate(pdf.pages, start=1):
            text = _extract_page_text(
                page, page_num, str(resolved_pdf_path), use_ocr, dpi, langs
            )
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
                print(f"  + 第 {page_num:3d} 页  [{' | '.join(labels)}]")
            prev_labels = labels if labels else None

    if not page_results:
        print(f"[pre_document] 未识别到符合条件的页面")
        return {
            "pdf_path": str(resolved_pdf_path),
            "pdf_output_dir": pdf_output_dir,
            "output_dir": raw_output_dir,
            "raw_output_dir": raw_output_dir,
            "processed_output_dir": processed_output_dir,
            "page_results": {},
        }

    # ── 第二步：只渲染匹配页，保存为图片 ────────────────
    matched_items = list(page_results.items())
    print(f"\n[pre_document] 渲染 {len(matched_items)} 页 → {raw_output_dir}")
    for batch_index, batch in enumerate(_chunked(matched_items, 2), start=1):
        batch_page_numbers = [page_num for page_num, _ in batch]
        print(
            f"[pre_document] 渲染批次 {batch_index}: "
            f"页码 {', '.join(str(page_num) for page_num in batch_page_numbers)}"
        )
        for page_num, info in batch:
            pil_imgs = convert_from_path(
                str(resolved_pdf_path), dpi=dpi, first_page=page_num, last_page=page_num
            )
            label_str = "_".join(info["labels"])
            filename = f"page_{page_num:03d}_{label_str}.{fmt}"
            out_path = os.path.join(raw_output_dir, filename)
            pil_imgs[0].save(out_path)
            info["image_path"] = out_path
            print(f"  已保存: {filename}")

    print(f"[pre_document] 完成，共导出 {len(page_results)} 页")
    return {
        "pdf_path": str(resolved_pdf_path),
        "pdf_output_dir": pdf_output_dir,
        "output_dir": raw_output_dir,
        "raw_output_dir": raw_output_dir,
        "processed_output_dir": processed_output_dir,
        "page_results": page_results,
    }


def process_contract_pdf_batch(
    excel_path: str,
    pdf_column: str,
    search_root: str,
    output_base_dir: str = ".",
    dpi: int = 200,
    fmt: str = "jpg",
    use_ocr: bool = True,
    langs: list = None,
    sheet_name: str | None = None,
) -> dict:
    """Excel 批处理入口：读取目标名称、匹配 PDF、复用单文件处理逻辑逐个处理。"""
    if langs is None:
        langs = ['ch_sim', 'en']

    targets, total_non_empty = read_target_pdf_names(excel_path, pdf_column, sheet_name=sheet_name)
    if not targets:
        print_warning(f"列 '{pdf_column}' 中没有可处理的 PDF 名称")
        return {
            "target_total": total_non_empty,
            "deduplicated_total": 0,
            "matched_count": 0,
            "unmatched": [],
            "processed": [],
        }

    pdf_index = index_pdfs(search_root)
    matches, unmatched = match_pdf_names_to_paths(targets, pdf_index)

    print(
        f"[pre_document] Excel 目标总数: {total_non_empty}，"
        f"去重后: {len(targets)}，匹配成功: {len(matches)}，未匹配: {len(unmatched)}"
    )
    print(
        f"[pre_document] 搜索目录: {pdf_index['search_root']}，"
        f"递归发现 PDF: {len(pdf_index['all_pdfs'])}"
    )

    for unmatched_name in unmatched:
        print_warning(f"未找到 PDF: {unmatched_name}")

    processed: list[dict] = []
    for index, match in enumerate(matches, start=1):
        pdf_path = match["pdf_path"]
        print(f"\n[pre_document] ({index}/{len(matches)}) 处理文件: {pdf_path}")
        processed_result = process_contract_pdf(
            str(pdf_path),
            output_base_dir=output_base_dir,
            dpi=dpi,
            fmt=fmt,
            use_ocr=use_ocr,
            langs=langs,
        )
        processed.append(
            {
                "requested_name": match["requested_name"],
                "pdf_path": str(pdf_path),
                "pdf_output_dir": processed_result["pdf_output_dir"],
                "output_dir": processed_result["output_dir"],
                "raw_output_dir": processed_result["raw_output_dir"],
                "processed_output_dir": processed_result["processed_output_dir"],
                "page_results": processed_result["page_results"],
            }
        )

    print(
        f"\n[pre_document] 批处理完成："
        f"成功处理 {len(processed)} 个 PDF，未匹配 {len(unmatched)} 个"
    )
    return {
        "target_total": total_non_empty,
        "deduplicated_total": len(targets),
        "matched_count": len(matches),
        "unmatched": unmatched,
        "processed": processed,
    }


# ─────────────────────────────────────────────
# 命令行入口
# ─────────────────────────────────────────────

def parse_args() -> object:
    import argparse

    parser = argparse.ArgumentParser(description="合同 PDF 关键页面提取工具")
    parser.add_argument("pdf", nargs="?", help="输入 PDF 文件路径（单文件模式）")
    parser.add_argument("--excel", help="Excel 文件路径（批处理模式）")
    parser.add_argument("--pdf-column", help="Excel 中存放 PDF 名称的列名（批处理模式）")
    parser.add_argument("--search-root", help="递归搜索 PDF 的根目录（批处理模式）")
    parser.add_argument("--sheet-name", help="Excel 工作表名，默认读取第一个工作表")
    parser.add_argument("--output", "-o", default=".", help="输出根目录（默认当前目录）")
    parser.add_argument("--dpi", type=int, default=200, help="渲染分辨率（默认 200）")
    parser.add_argument("--fmt", choices=["jpg", "png"], default="jpg", help="输出格式（默认 jpg）")
    parser.add_argument("--no-ocr", action="store_true", help="禁用 EasyOCR（仅处理文字版 PDF，速度更快）")
    parser.add_argument("--langs", nargs="+", default=["ch_sim", "en"], help="OCR 语言")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    has_any_batch_arg = any([args.excel, args.pdf_column, args.search_root, args.sheet_name])
    has_full_batch_args = all([args.excel, args.pdf_column, args.search_root])

    try:
        if args.pdf:
            if has_any_batch_arg:
                raise ValueError("单文件模式与 Excel 批处理模式不能同时使用，请二选一")

            result = process_contract_pdf(
                args.pdf,
                args.output,
                dpi=args.dpi,
                fmt=args.fmt,
                use_ocr=not args.no_ocr,
                langs=args.langs,
            )
            print("\n识别结果汇总：")
            print(f"  输出目录：{result['raw_output_dir']}")
            for page_num, info in result["page_results"].items():
                print(f"  第 {page_num:3d} 页：{info['labels']}  →  {info['image_path']}")
            return 0

        if has_full_batch_args:
            process_contract_pdf_batch(
                excel_path=args.excel,
                pdf_column=args.pdf_column,
                search_root=args.search_root,
                output_base_dir=args.output,
                dpi=args.dpi,
                fmt=args.fmt,
                use_ocr=not args.no_ocr,
                langs=args.langs,
                sheet_name=args.sheet_name,
            )
            return 0

        if has_any_batch_arg:
            missing = [
                name
                for name, value in [
                    ("--excel", args.excel),
                    ("--pdf-column", args.pdf_column),
                    ("--search-root", args.search_root),
                ]
                if not value
            ]
            raise ValueError(f"Excel 批处理模式缺少必要参数: {', '.join(missing)}")

        raise ValueError("请提供 PDF 文件路径，或提供 --excel --pdf-column --search-root 进入批处理模式")
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
