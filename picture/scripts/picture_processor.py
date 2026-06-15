"""
图片处理工具 (Picture Processor)
提供文字识别、红色线框标注、服务内容框选、金额脱敏与组合处理功能。

OCR 使用 EasyOCR，纯 Python 实现，无需安装 Tesseract 外部工具。
首次运行时会自动下载神经网络模型（约 100-300MB），之后离线可用。

依赖安装:
    pip install easyocr opencv-python numpy
"""

import re
import unicodedata
import cv2
import numpy as np
import easyocr

try:
    import torch
except Exception:  # pragma: no cover - torch should normally be available with EasyOCR
    torch = None


def _imwrite(path: str, image: np.ndarray) -> bool:
    """cv2.imwrite 的中文路径安全版本。

    Windows 上 cv2.imwrite 无法正确处理含中文字符的路径，
    使用 cv2.imencode + Path.write_bytes 绕过此限制。
    """
    import os
    ext = os.path.splitext(path)[1] or '.jpg'
    success, buf = cv2.imencode(ext, image)
    if not success:
        return False
    with open(path, 'wb') as f:
        f.write(buf.tobytes())
    return True


# ─────────────────────────────────────────────
# 金额识别常量
# ─────────────────────────────────────────────

# 中文大写金额字符集
_MONEY_SET = set('零壹贰叁肆伍陆柒捌玖拾百佰仟万亿元角分整五')

# 2个及以上连续大写金额字符
_CN_MONEY_RE = re.compile(r'[零壹贰叁肆伍陆柒捌玖拾百佰仟万亿元角分整五]{2,}')

# 人民币之后的大写金额内容（到 ) ） ； ; 或行尾为止）
_RENMINBI_RE = re.compile(r'人民币(.+?)(?=[)）；;]|$)')

_CURRENCY_PREFIX_PATTERN = r'(?:RMB|¥|￥)'
_MONEY_UNIT_PATTERN = r'(?:万)?元(?:/笔|/次|/月|/年|/天|/份)?'
_MONEY_CONTEXT_SUFFIX_PATTERN = r'(?:万)?元(?:(?:/|1)?(?:笔|次|月|年|天|份))?'
_MONEY_CONTEXT_PATTERN = rf'(?:{_CURRENCY_PREFIX_PATTERN}|{_MONEY_CONTEXT_SUFFIX_PATTERN})'

# 阿拉伯数字金额：只识别带 RMB/￥/¥ 前缀或元单位的完整金额串，避免误伤账号等长数字
# 支持标准逗号分组（,ddd）和异常逗号分组（如 2150,000）
_ARABIC_RE = re.compile(
    rf'(?<![\d.])(?:(?:{_CURRENCY_PREFIX_PATTERN})\s*\d+(?:,\d{{2,3}})*(?:\.\d+)?\s*(?:{_MONEY_UNIT_PATTERN})?|\d+(?:,\d{{2,3}})*(?:\.\d+)?\s*{_MONEY_UNIT_PATTERN})(?![\d.])'
)

# 带金额单位或货币符号的金额串，用于优先补齐短金额与完整货币表达
_SHORT_AMOUNT_WITH_UNIT_RE = re.compile(
    rf'(?<![\d.])(?:{_CURRENCY_PREFIX_PATTERN})?\s*\d+(?:,\d{{2,3}})*(?:\.\d+)?\s*{_MONEY_UNIT_PATTERN}(?![\d.])|(?<![\d.])(?:{_CURRENCY_PREFIX_PATTERN})\s*\d+(?:,\d{{2,3}})*(?:\.\d+)?(?![\d.])'
)

# OCR 丢失货币符号/单位时的长小数金额兜底（如 15610.00）
_LONG_DECIMAL_AMOUNT_RE = re.compile(r'(?<![\d.])\d{4,}(?:\.\d{1,2})(?![\d.])')

# 带金额上下文的短小数金额兜底（如 35.00 元/份，OCR 单位有噪声时）
_SHORT_DECIMAL_AMOUNT_RE = re.compile(r'(?<![\d.])\d{1,3}(?:\.\d{1,2})(?![\d.])')

# 电话号码（手机号/固话），用于避免误判为金额
_PHONE_RE = re.compile(r'(?<!\d)(?:1[3-9]\d{9}|(?:0\d{2,3}-?)?\d{7,8})(?!\d)')

# 年份（4位，避免误伤日期）
_YEAR_RE = re.compile(r'^(19|20)\d{2}$')


# ─────────────────────────────────────────────
# 内部工具函数
# ─────────────────────────────────────────────

# 全局 Reader 缓存，避免每次调用重复加载模型（耗时约 10-30 秒）
_reader_cache: dict = {}

# 轻量可配置策略，默认保持当前调用方式兼容
PROCESSOR_CONFIG = {
    'ocr_preprocess_mode': 'light',      # off | light | strong
    'service_box_granularity': 'section',  # keyword | line | block | section（整章节）
    'table_box_mode': 'table',           # cell | row | table
    'coop_period_date_only': True,
    'allow_coop_period_fallback': True,
    'merge_money_spans': True,
    'require_money_context': False,
    'skip_bank_account_context': True,
    'merge_service_boxes': False,
}


def _get_reader(langs: list, gpu: bool | None = None) -> easyocr.Reader:
    """获取或创建 EasyOCR Reader（单例，按语言组合和 GPU 模式缓存）"""
    if gpu is None:
        gpu = bool(torch and torch.cuda.is_available())
    key = (tuple(sorted(langs)), bool(gpu))
    if key not in _reader_cache:
        device_label = "GPU" if gpu else "CPU"
        print(f"[EasyOCR] 首次加载模型，语言: {list(langs)}，模式: {device_label}（约需 10-30 秒，之后自动缓存）...")
        _reader_cache[key] = easyocr.Reader(list(langs), gpu=gpu)
    return _reader_cache[key]


def _load_image(image_path: str) -> np.ndarray:
    """读取图片，支持中文路径"""
    # 使用 numpy 读取以支持中文路径
    with open(image_path, 'rb') as f:
        image_data = np.frombuffer(f.read(), dtype=np.uint8)
    image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"无法读取图片: {image_path}")
    return image


def _prepare_image_for_ocr(image: np.ndarray, mode: str | None = None) -> np.ndarray:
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
    mode = mode or PROCESSOR_CONFIG['ocr_preprocess_mode']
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


def _readtext_with_strategy(reader: easyocr.Reader, image: np.ndarray):
    """按当前 OCR 策略执行识别。"""
    prepared = _prepare_image_for_ocr(image)
    return reader.readtext(prepared)


def _odd(n: int) -> int:
    """确保返回奇数（高斯核大小要求）"""
    return n if n % 2 == 1 else n + 1


def _clamp(x1: int, y1: int, x2: int, y2: int, w_img: int, h_img: int) -> tuple:
    """将坐标限制在图片边界内"""
    return max(0, x1), max(0, y1), min(w_img, x2), min(h_img, y2)


def _bbox_to_xywh(bbox: list) -> tuple:
    """
    将 EasyOCR 返回的 4 角点坐标转为 (x, y, w, h)。
    EasyOCR bbox 格式: [[x1,y1],[x2,y1],[x2,y2],[x1,y2]]
    """
    xs = [int(pt[0]) for pt in bbox]
    ys = [int(pt[1]) for pt in bbox]
    x, y = min(xs), min(ys)
    w, h = max(xs) - x, max(ys) - y
    return x, y, w, h


def _blur_subspan(image: np.ndarray, bx: int, by: int, bw: int, bh: int,
                  text: str, start: int, end: int, k: int,
                  w_img: int, h_img: int) -> None:
    """对文字块内 [start:end] 字符范围对应的像素子区域应用高斯模糊。"""
    if not text or end <= start or bw <= 0 or bh <= 0:
        return

    raw_start, raw_end = start, end
    while raw_start > 0 and text[raw_start - 1].isspace():
        raw_start -= 1
    while raw_end < len(text) and text[raw_end].isspace():
        raw_end += 1

    while raw_start > 0 and text[max(0, raw_start - 3):raw_start] in {'RMB', 'rmb'}:
        raw_start -= 3
    while raw_start > 0 and text[raw_start - 1] in {'¥', '￥'}:
        raw_start -= 1

    while raw_end < len(text) and text[raw_end:raw_end + 1] in {'万', '元'}:
        raw_end += 1
    while raw_end < len(text) and text[raw_end:raw_end + 2] in {'/笔', '/次', '/月', '/年', '/天', '/份'}:
        raw_end += 2

    expanded_text = re.sub(r"\s+", "", text[raw_start:raw_end])
    padding_ratio = 0.02
    if re.search(rf'(?:{_CURRENCY_PREFIX_PATTERN}|{_MONEY_UNIT_PATTERN})', expanded_text):
        padding_ratio = 0.035
    if ',' in expanded_text or '.' in expanded_text:
        padding_ratio = max(padding_ratio, 0.04)
    padding = max(4, min(28, int(round(bw * padding_ratio))))

    projected = _project_text_span_to_box(text, (bx, by, bx + bw, by + bh), raw_start, raw_end, padding=padding)
    x1, y1, x2, y2 = _clamp(*projected, w_img, h_img)
    if x2 > x1 and y2 > y1:
        image[y1:y2, x1:x2] = cv2.GaussianBlur(image[y1:y2, x1:x2], (k, k), 0)


def _money_match_is_valid(match_text: str) -> bool:
    """判断金额正则命中是否为有效金额，避免把普通年份、账号、日期误判为金额。"""
    normalized = re.sub(r"[\s_]+", "", match_text)
    if not normalized:
        return False

    # 支持标准逗号分组和异常逗号分组（如 2150,000）
    number_match = re.search(r'\d+(?:,\d{2,3})*(?:\.\d+)?', normalized)
    if not number_match:
        return False

    numeric_part = number_match.group().replace(',', '')
    has_currency_prefix = bool(re.match(rf'^{_CURRENCY_PREFIX_PATTERN}', normalized))
    has_unit_suffix = bool(re.search(rf'{_MONEY_UNIT_PATTERN}$', normalized))

    if _YEAR_RE.match(numeric_part) and not (has_currency_prefix or has_unit_suffix):
        return False

    if re.fullmatch(r'\d{4,}', numeric_part) and not (has_currency_prefix or has_unit_suffix):
        return False

    if has_currency_prefix or has_unit_suffix:
        return True

    return False


def _build_money_match_view(text: str) -> tuple[str, list[int]]:
    """构造金额匹配专用视图：忽略空白与下划线，并保留归一化索引到原文索引的映射。"""
    normalized_chars: list[str] = []
    index_map: list[int] = []
    for idx, ch in enumerate(text):
        if ch.isspace() or ch == '_':
            continue
        normalized_chars.append(ch)
        index_map.append(idx)
    return ''.join(normalized_chars), index_map


def _map_money_match_span(index_map: list[int], start: int, end: int) -> tuple[int, int] | None:
    """将归一化视图中的金额 span 映射回原始文本 span。"""
    if start < 0 or end <= start or end > len(index_map):
        return None
    raw_start = index_map[start]
    raw_end = index_map[end - 1] + 1
    return raw_start, raw_end


def _char_visual_weight(ch: str) -> float:
    """估算字符在 OCR 文本框中的相对视觉宽度。"""
    if not ch or ch.isspace():
        return 0.45
    if unicodedata.east_asian_width(ch) in {'F', 'W'}:
        return 1.9
    if ch in {'¥', '￥', '$'}:
        return 1.2
    if ch.isdigit():
        return 1.0
    if ch in {'.', ',', ':', ';', '/', '-', '_'}:
        return 0.65
    if ch.isalpha():
        return 0.95
    return 1.0


def _project_text_span_to_box(text: str, box: tuple, start: int, end: int,
                              padding: int = 0) -> tuple:
    """基于字符视觉权重，将文本子串范围投影为像素边界框。"""
    x1, y1, x2, y2 = box
    if end <= start or x2 <= x1:
        return box

    weights = [_char_visual_weight(ch) for ch in text]
    total = sum(weights)
    if total <= 0:
        total = max(len(text), 1)
        weights = [1.0] * len(text)

    prefix = [0.0]
    for weight in weights:
        prefix.append(prefix[-1] + weight)

    left_ratio = prefix[max(0, min(start, len(text)))] / total
    right_ratio = prefix[max(0, min(end, len(text)))] / total
    box_width = x2 - x1
    left = int(round(x1 + box_width * left_ratio)) - padding
    right = int(round(x1 + box_width * right_ratio)) + padding
    return (left, y1, right, y2)


def _get_money_char_span(text: str):
    """返回文字中第一个到最后一个中文大写金额字符的下标范围 (first, last+1)，无则返回 None。"""
    indices = [i for i, c in enumerate(text) if c in _MONEY_SET]
    if not indices:
        return None
    return indices[0], indices[-1] + 1


def _spans_overlap(span1: tuple[int, int], span2: tuple[int, int]) -> bool:
    """判断两个字符区间是否重叠或相接。"""
    return span1[0] <= span2[1] and span2[0] <= span1[1]


def _merge_overlapping_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """合并重叠/包含的字符区间，避免重复模糊同一金额。"""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda item: (item[0], item[1]))
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if _spans_overlap((last_start, last_end), (start, end)):
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def _has_money_context(text: str, start: int, end: int) -> bool:
    """判断金额 span 附近是否存在金额上下文。"""
    left_context = re.sub(r"[\s_]+", "", text[max(0, start - 6):start])
    right_context = re.sub(r"[\s_]+", "", text[end:min(len(text), end + 8)])
    return bool(
        re.search(rf'{_CURRENCY_PREFIX_PATTERN}$', left_context)
        or re.match(rf'^{_MONEY_CONTEXT_SUFFIX_PATTERN}', right_context)
    )


def _build_text_item(text: str, box: tuple, confidence: float = 0.0) -> dict:
    """按统一结构构造 OCR 文本项。"""
    return {
        'text': (text or '').strip(),
        'confidence': confidence,
        'box': box,
        'y': box[1],
    }


def _merge_money_related_items(items: list[dict], x_gap: int = 220, y_tolerance: int = 56) -> list[dict]:
    """按金额上下文拼接相邻 OCR 项，补足前缀、数字与单位被拆开的情况。"""
    if not items:
        return []

    sorted_items = sorted(items, key=lambda item: (((item['box'][1] + item['box'][3]) / 2), item['box'][0]))
    merged_items: list[dict] = []

    for index, item in enumerate(sorted_items):
        text = item.get('text', '')
        if not text:
            continue
        box = item['box']
        x1, y1, x2, y2 = box
        center_y = (y1 + y2) / 2
        pieces = [item]
        used_indices = {index}

        normalized = re.sub(r"\s+", "", text)
        starts_money = bool(re.match(rf'^(?:{_CURRENCY_PREFIX_PATTERN})', normalized))
        ends_currency = bool(re.search(rf'(?:{_CURRENCY_PREFIX_PATTERN})$', normalized))
        has_digits = bool(re.search(r'\d', normalized))
        ends_with_number = bool(re.search(r'[\d,.]+$', normalized))
        ends_with_connector = bool(re.search(r'[\d,.]+(?:万元?|元)?$', normalized))

        for other_index, other in enumerate(sorted_items):
            if other_index in used_indices:
                continue
            other_text = other.get('text', '')
            if not other_text:
                continue
            ox1, oy1, ox2, oy2 = other['box']
            other_center_y = (oy1 + oy2) / 2
            if abs(other_center_y - center_y) > y_tolerance:
                continue
            if ox1 < x1:
                continue
            gap = ox1 - x2
            if gap > x_gap:
                continue

            other_norm = re.sub(r"\s+", "", other_text)
            other_has_digits = bool(re.search(r'\d', other_norm))
            other_starts_with_number = bool(re.match(r'^[\d,.]+', other_norm))
            other_is_unit = bool(re.fullmatch(rf'(?:{_MONEY_UNIT_PATTERN})', other_norm))
            other_starts_with_unit = bool(re.match(rf'^(?:{_MONEY_UNIT_PATTERN})', other_norm))

            should_merge = False
            if (starts_money or ends_currency) and (other_has_digits or other_is_unit or other_starts_with_unit):
                should_merge = True
            elif has_digits and (other_is_unit or other_starts_with_unit):
                should_merge = True
            elif ends_with_number and other_starts_with_number:
                should_merge = True
            elif ends_with_connector and (other_has_digits or other_is_unit or other_starts_with_unit):
                should_merge = True

            if not should_merge:
                continue

            pieces.append(other)
            used_indices.add(other_index)
            x1 = min(x1, ox1)
            y1 = min(y1, oy1)
            x2 = max(x2, ox2)
            y2 = max(y2, oy2)
            normalized = re.sub(r"\s+", "", ' '.join(piece['text'] for piece in pieces))
            has_digits = bool(re.search(r'\d', normalized))
            ends_with_number = bool(re.search(r'[\d,.]+$', normalized))
            ends_with_connector = bool(re.search(r'[\d,.]+(?:万元?|元)?$', normalized))
            starts_money = bool(re.match(rf'^(?:{_CURRENCY_PREFIX_PATTERN})', normalized))
            ends_currency = bool(re.search(rf'(?:{_CURRENCY_PREFIX_PATTERN})$', normalized))

        if len(pieces) > 1:
            merged_box = _merge_boxes([piece['box'] for piece in pieces])
            merged_text = ' '.join(piece['text'] for piece in pieces if piece.get('text')).strip()
            confidence = max((piece.get('confidence', 0.0) for piece in pieces), default=0.0)
            merged_items.append(_build_text_item(merged_text, merged_box, confidence))

    return merged_items


def _collect_money_spans(text: str) -> list[tuple[int, int]]:
    """收集单个 OCR 文本框中的所有金额候选 span。"""
    spans: list[tuple[int, int]] = []
    phone_spans = list(_PHONE_RE.finditer(text))
    match_view_text, match_view_index_map = _build_money_match_view(text)

    def overlaps_phone(start: int, end: int) -> bool:
        return any(start < phone.end() and end > phone.start() for phone in phone_spans)

    def append_normalized_match(start: int, end: int) -> None:
        mapped = _map_money_match_span(match_view_index_map, start, end)
        if not mapped:
            return
        raw_start, raw_end = mapped
        if overlaps_phone(raw_start, raw_end):
            return
        spans.append((raw_start, raw_end))

    for pattern in (_ARABIC_RE, _SHORT_AMOUNT_WITH_UNIT_RE):
        for match in pattern.finditer(match_view_text):
            if not _money_match_is_valid(match.group()):
                continue
            append_normalized_match(match.start(), match.end())

    explicit_prefix_number = re.compile(rf'(?:(?:{_CURRENCY_PREFIX_PATTERN})\s*\d+(?:,\d{{2,3}})*(?:\.\d+)?)')
    for match in explicit_prefix_number.finditer(match_view_text):
        append_normalized_match(match.start(), match.end())

    amount_followed_by_cn = re.compile(rf'(?:(?:{_CURRENCY_PREFIX_PATTERN})?\s*\d+(?:,\d{{2,3}})*(?:\.\d+)?\s*(?:{_MONEY_UNIT_PATTERN})?)\s*(?=人民币|[零壹贰叁肆伍陆柒捌玖拾百佰仟万亿元角分整])')
    for match in amount_followed_by_cn.finditer(match_view_text):
        append_normalized_match(match.start(), match.end())

    for match in _LONG_DECIMAL_AMOUNT_RE.finditer(match_view_text):
        if not _has_money_context(match_view_text, match.start(), match.end()):
            continue
        append_normalized_match(match.start(), match.end())

    for match in _SHORT_DECIMAL_AMOUNT_RE.finditer(match_view_text):
        if not _has_money_context(match_view_text, match.start(), match.end()):
            continue
        append_normalized_match(match.start(), match.end())

    renminbi_view = re.compile(r'人民币[^)）；;]*')
    for match in renminbi_view.finditer(match_view_text):
        append_normalized_match(match.start(), match.end())

    for match in _CN_MONEY_RE.finditer(text):
        spans.append((match.start(), match.end()))

    span = _get_money_char_span(text)
    if span:
        start, end = span
        meaningful = [c for c in text if c.strip()]
        money_cnt = sum(1 for c in meaningful if c in _MONEY_SET)
        ratio = money_cnt / max(len(meaningful), 1)
        if (len(text) <= 5 and ratio >= 0.4) or ratio >= 0.6:
            spans.append(span)

    # ⑤ OCR识别错误兜底：包含数字+元字的混合文本（如 "(��1561000Ԫ)��" 识别错误但包含数字和元）
    # 适用于OCR把金额识别错误但仍保留了数字和"元"字的情况
    has_digits = bool(re.search(r'\d{3,}', text))  # 至少3位连续数字
    has_yuan = '元' in text or 'Ԫ' in text  # 包含"元"字（可能是乱码的元）
    has_decimal = bool(re.search(r'\d+\.\d+', text))  # 包含小数点格式

    if (has_digits and has_yuan) or (has_decimal and has_yuan):
        # 如果文本包含数字和"元"字，且不是电话号码，则整个文本块都脱敏
        if not overlaps_phone(0, len(text)):
            # 检查是否已经被其他规则覆盖
            already_covered = any(s <= 0 and e >= len(text) for s, e in spans)
            if not already_covered:
                spans.append((0, len(text)))

    if PROCESSOR_CONFIG['merge_money_spans']:
        return _merge_overlapping_spans(spans)
    return spans


def _overlaps_any(text: str, start: int, end: int, patterns: list[re.Pattern[str]]) -> bool:
    """判断指定字符区间是否与任一模式命中区间重叠。"""
    for pattern in patterns:
        for match in pattern.finditer(text):
            if start < match.end() and end > match.start():
                return True
    return False


def _match_text_regions(ocr_results: list, target_text: str, w_img: int, h_img: int) -> list[dict]:
    """从 OCR 结果中筛选匹配指定文字的区域。"""
    target = (target_text or "").strip()
    if not target:
        return []

    target_lower = target.lower()
    results = []
    for (bbox, text, confidence) in ocr_results:
        word = text.strip()
        if not word:
            continue

        word_lower = word.lower()
        if target_lower in word_lower or word_lower in target_lower:
            x, y, w, h = _bbox_to_xywh(bbox)
            x1, y1, x2, y2 = _clamp(x, y, x + w, y + h, w_img, h_img)
            results.append({
                "text": word,
                "confidence": round(confidence, 4),
                "x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1,
                "box": (x1, y1, x2, y2),
            })

    return results


# ─────────────────────────────────────────────
# 功能一：文字与区域识别
# ─────────────────────────────────────────────

def find_text_regions(image_path: str, target_text: str,
                      langs: list = None) -> list:
    """
    在图片中识别指定文字，返回所有匹配区域的边界框。

    Args:
        image_path:  图片路径
        target_text: 要查找的文字（支持部分匹配）
        langs:       OCR 语言列表，默认 ['ch_sim', 'en']（中英混合）

    Returns:
        list of dict，每项包含:
            text        — 识别到的文字
            confidence  — 识别置信度 (0.0-1.0)
            x, y, w, h  — 边界框（精确匹配识别区域）
            box         — 边界框 (x1, y1, x2, y2) 格式
    """
    if langs is None:
        langs = ['ch_sim', 'en']

    image = _load_image(image_path)
    h_img, w_img = image.shape[:2]

    reader = _get_reader(langs)
    # 直接传递图片数据而不是路径，避免中文路径问题
    ocr_results = _readtext_with_strategy(reader, image)

    return _match_text_regions(ocr_results, target_text, w_img, h_img)


def find_region(image_path: str, region: tuple) -> dict:
    """
    根据用户指定的坐标区域，返回限制在图片边界内的处理区域（无需 OCR）。

    Args:
        image_path: 图片路径
        region:     区域，格式为 (x, y, w, h)

    Returns:
        dict: {"original": (x, y, w, h), "box": (x1, y1, x2, y2)}
    """
    image = _load_image(image_path)
    h_img, w_img = image.shape[:2]

    x, y, w, h = region
    x1, y1, x2, y2 = _clamp(x, y, x + w, y + h, w_img, h_img)
    return {"original": (x, y, w, h), "box": (x1, y1, x2, y2)}


# ─────────────────────────────────────────────
# 服务内容关键词和章节标题
# ─────────────────────────────────────────────

SERVICE_KEYWORDS = [
    "实时评估", "电子评估报告", "楼盘评级", "线上评估",
    "自动回价", "人工回价", "加盖电子签章", "押品评估",
    "自动估值", "房价预期", "API", "SDK",
    "数据服务内容", "数据服务方式", "押品重估服务", "市场监测及区域评级服务"
]

COOP_PERIOD_KEYWORDS = [
    "合作期限", "合作有效期", "合作时间", "合作期",
    "合同有效期", "合同期限", "有效期"
]

COOP_FALLBACK_KEYWORDS = [
    "合作"
]

EXPLICIT_SERVICE_ANCHORS = [
    "服务内容"
]

FALLBACK_SERVICE_ANCHORS = [
    "合作内容", "付费条款", "服务条款"
]

SERVICE_EXCLUDE_PATTERNS = [
    "系统服务响应时间", "系统响应时间", "服务响应时间",
    "响应时间", "工作时间", "服务时间",
    "性能承诺", "稳定性", "可用性", "可用率", "成功率"
]


SERVICE_KEYWORD_ALIASES = {
    "实时评估": ["实时评估", "实时估值"],
    "电子评估报告": ["电子评估报告", "评估报告"],
    "楼盘评级": ["楼盘评级"],
    "线上评估": ["线上评估"],
    "自动回价": ["自动回价", "自动估值", "自动询价", "自动询值", "自动询估"],
    "人工回价": ["人工回价", "人工估值", "人工询价", "人工询值", "人工询估"],
    "加盖电子签章": ["加盖电子签章", "电子签章"],
    "押品评估": ["押品评估"],
    "自动估值": ["自动估值", "自动回价", "自动询价", "自动询值", "自动询估"],
    "房价预期": ["房价预期"],
    "API": ["api"],
    "SDK": ["sdk"],
    "数据服务内容": ["数据服务内容"],
    "数据服务方式": ["数据服务方式"],
    "押品重估服务": ["押品重估服务"],
    "市场监测及区域评级服务": ["市场监测及区域评级服务", "市场监测及区域评级"]
}


def _normalize_search_text(text: str) -> str:
    """归一化 OCR 文本，提升锚点和关键词匹配容错。"""
    text = (text or "").lower()
    return re.sub(r'[^\w\u4e00-\u9fff]+', '', text)


def _keyword_variants(keyword: str) -> list[str]:
    """返回服务关键词的容错匹配候选。"""
    return SERVICE_KEYWORD_ALIASES.get(keyword, [keyword])


def _contains_any_anchor(text: str, anchors: list[str]) -> bool:
    """判断文本是否包含任一锚点词。"""
    text_norm = _normalize_search_text(text)
    return any(_normalize_search_text(anchor) in text_norm for anchor in anchors)


def _is_service_section_title(text: str) -> bool:
    """判断是否是明确的服务内容标题锚点。"""
    return _contains_any_anchor(text, EXPLICIT_SERVICE_ANCHORS)


def _is_numbered_subtitle(text: str) -> bool:
    """判断是否是带编号的副标题（如 1.xxx 2.xxx 等）"""
    import re
    text_clean = text.strip()

    # 排除纯数字内容（如 "90"、"90-144"、"90 平米"等）
    if re.match(r'^\d{2,}[\s\-/]', text_clean):
        return False

    # 只匹配 "数字.中文" 格式（如 "1.二手住宅"、"2.楼盘小区"、"1.2.1数据服务"）
    # 限制：第一个数字不超过2位，避免匹配"1688号"这种
    # 不匹配纯编号（如 "1.1"、"1.2"）
    pattern = r'^(\d{1,2}(\.\d+)*)[\.。\s]*[\u4e00-\u9fa5]'
    return bool(re.match(pattern, text_clean))


def _extract_numbered_prefix(text: str) -> str | None:
    """提取编号前缀，如 1.1、2.1.3。"""
    text_clean = text.strip()
    match = re.match(r'^(\d{1,2}(?:\.\d+)*)', text_clean)
    if not match:
        return None
    return match.group(1)


def _is_service_numbered_item(text: str) -> bool:
    """判断是否像服务内容下的编号条目（优先匹配 1.x）。"""
    prefix = _extract_numbered_prefix(text)
    if not prefix:
        return False
    return prefix == '1' or prefix.startswith('1.')


def _is_service_content(text: str, keywords: list = None) -> bool:
    """判断文字是否包含服务内容关键词"""
    return _normalize_service_keyword(text, keywords or SERVICE_KEYWORDS) is not None


def _extract_keyword_box(text: str, box: tuple, keywords: list) -> tuple:
    """
    从长文本中提取关键词的边界框位置。
    如果文字很长，只返回关键词部分的边界框。
    """
    x1, y1, x2, y2 = box
    text_len = len(text)

    # 如果文字很短（<=10个字符），直接返回整个框
    if text_len <= 10:
        return box

    text_norm = _normalize_search_text(text)

    # 查找匹配的关键词
    for keyword in keywords:
        for variant in _keyword_variants(keyword):
            variant_norm = _normalize_search_text(variant)
            if not variant_norm or variant_norm not in text_norm:
                continue

            raw_idx = text_norm.find(variant_norm)
            if raw_idx < 0:
                continue

            projected = _project_text_span_to_box(text, box, raw_idx, min(raw_idx + len(variant_norm), len(text)), padding=5)
            px1, py1, px2, py2 = projected
            return (max(x1, px1), py1, min(x2, px2), py2)

    # 如果没找到关键词（理论上不应该发生），返回原框
    return box


def _extract_coop_period_box(text: str, box: tuple) -> tuple:
    """提取合作期限中的起止日期范围，日期前后的下划线也一并框入。"""
    text_clean = re.sub(r"\s+", "", text)
    if not text_clean:
        return box

    # 归一化：去除标点和下划线，保留索引映射
    normalized_chars: list[str] = []
    normalized_index_map: list[int] = []
    for idx, ch in enumerate(text_clean):
        if ch in '，,;；。._':
            continue
        normalized_chars.append(ch)
        normalized_index_map.append(idx)
    normalized_text = ''.join(normalized_chars)

    # 日期范围模式：支持连接词两侧有下划线或噪声的情况
    date_range_pattern = re.compile(
        r'(\d{4}年\d{1,2}月\d{1,2}日(?:至|到|-|—|~|～)\d{4}年\d{1,2}月\d{1,2}日)'
    )
    single_date_pattern = re.compile(r'(\d{4}年\d{1,2}月\d{1,2}日)')

    # 检查是否包含完整日期范围
    range_match = date_range_pattern.search(normalized_text)
    if range_match:
        # 如果文本主要由日期组成（如合并后的纯日期文本），直接返回整个 box
        # 这样可以避免字符索引映射在合并文本上的不准确性
        date_text = range_match.group(1)
        if len(date_text) / len(normalized_text) > 0.6:  # 日期占比超过60%
            return box

        # 否则使用字符索引映射提取子区域
        def project_normalized_span(start: int, end: int) -> tuple | None:
            if start < 0 or end <= start or end > len(normalized_index_map):
                return None
            raw_start = normalized_index_map[start]
            raw_end = normalized_index_map[end - 1] + 1

            # 扩展到相邻的下划线
            while raw_start > 0 and text_clean[raw_start - 1] == '_':
                raw_start -= 1
            while raw_end < len(text_clean) and text_clean[raw_end] == '_':
                raw_end += 1

            projected = _project_text_span_to_box(text_clean, box, raw_start, raw_end, padding=3)
            x1, y1, x2, y2 = box
            px1, py1, px2, py2 = projected
            return (max(x1, px1), py1, min(x2, px2), py2)

        projected = project_normalized_span(range_match.start(1), range_match.end(1))
        if projected:
            return projected

    # 检查是否包含多个单独日期
    date_matches = list(single_date_pattern.finditer(normalized_text))
    if len(date_matches) >= 2:
        # 如果有多个日期且占比高，直接返回整个 box
        total_date_len = sum(len(m.group(1)) for m in date_matches)
        if total_date_len / len(normalized_text) > 0.6:
            return box

    return box


def _coop_text_has_date(text: str) -> bool:
    """判断文本中是否含明确日期。"""
    text_clean = re.sub(r"\s+", "", text or "")
    if not text_clean:
        return False
    normalized_text = re.sub(r'[_，,;；。\.]+', '', text_clean)
    if re.search(r'\d{4}年\d{1,2}月\d{1,2}日(?:至|到|-|—|~|～)\d{4}年\d{1,2}月\d{1,2}日', normalized_text):
        return True
    return len(re.findall(r'\d{4}年\d{1,2}月\d{1,2}日', normalized_text)) >= 1


def _find_adjacent_coop_date_item(item: dict, candidate_items: list[dict]) -> dict | None:
    """查找合作期限标题附近承载具体日期的 OCR 行。"""
    box = item['box']
    x1, y1, x2, y2 = box
    line_height = max(24, y2 - y1)
    best_item = None
    best_score = None

    for other in candidate_items:
        if other is item:
            continue
        other_box = other['box']
        ox1, oy1, ox2, oy2 = other_box
        if oy1 < y1 - line_height * 2:
            continue
        if oy1 > y2 + line_height * 5:
            continue
        horizontal_overlap = min(x2, ox2) - max(x1, ox1)
        horizontal_gap = max(0, max(x1, ox1) - min(x2, ox2))
        if horizontal_overlap < -160 and horizontal_gap > line_height * 6:
            continue
        if not _coop_text_has_date(other['text']):
            continue
        vertical_penalty = 0 if oy1 <= y2 else abs(oy1 - y2)
        upper_penalty = max(0, y1 - oy2) * 2
        score = vertical_penalty + upper_penalty + max(0, horizontal_gap - line_height * 2)
        if best_score is None or score < best_score:
            best_item = other
            best_score = score

    return best_item


def _extract_coop_period_candidate_box(item: dict, candidate_items: list[dict],
                                       tables: list, w_img: int, h_img: int) -> tuple | None:
    """按合作期限规则提取最终框：优先日期，其次整段。"""
    text = item['text']
    box = item['box']
    table_box = _box_in_table(box, tables)
    has_coop_keyword = any(period_keyword in text for period_keyword in COOP_PERIOD_KEYWORDS)
    has_fallback_keyword = any(keyword in text for keyword in COOP_FALLBACK_KEYWORDS)
    has_date = _coop_text_has_date(text)

    if table_box:
        return _build_table_candidate_box({**item, 'keyword': '合作期限'}, candidate_items, table_box, w_img, h_img)

    if has_coop_keyword and has_date:
        return _extract_coop_period_box(text, box)

    adjacent_date_item = _find_adjacent_coop_date_item(item, candidate_items) if has_coop_keyword else None
    if has_coop_keyword and adjacent_date_item:
        return _extract_coop_period_box(adjacent_date_item['text'], adjacent_date_item['box'])

    if has_coop_keyword and not has_date:
        return _extract_keyword_box(text, box, COOP_PERIOD_KEYWORDS)

    if not has_coop_keyword and has_fallback_keyword and has_date:
        return _extract_coop_period_box(text, box)

    return None


def _build_table_candidate_box(keyword_item: dict, candidate_items: list[dict],
                               table_box: tuple, w_img: int, h_img: int) -> tuple:
    """根据表格粒度模式返回单元格/行/整表框。"""
    mode = PROCESSOR_CONFIG['table_box_mode']
    if mode == 'table':
        return _clamp(*table_box, w_img, h_img)

    same_table_items = [item for item in candidate_items if _box_in_table(item['box'], [table_box])]
    if mode == 'cell':
        return _extract_keyword_box(keyword_item['text'], keyword_item['box'], [keyword_item['keyword']])

    row_items = []
    kx1, ky1, kx2, ky2 = keyword_item['box']
    center_y = (ky1 + ky2) / 2
    row_threshold = max(22, int((ky2 - ky1) * 1.4))
    for item in same_table_items:
        ix1, iy1, ix2, iy2 = item['box']
        item_center_y = (iy1 + iy2) / 2
        if abs(item_center_y - center_y) <= row_threshold:
            row_items.append(item['box'])

    merged = _merge_boxes(row_items or [keyword_item['box']])
    x1, y1, x2, y2 = _clamp(*merged, w_img, h_img)
    return (x1, y1, x2, y2)


def _build_service_candidate_box(keyword_item: dict, candidate_items: list[dict],
                                 tables: list, w_img: int, h_img: int) -> tuple:
    """基于关键词项生成最终框，支持表格/行块/关键词粒度。"""
    granularity = PROCESSOR_CONFIG['service_box_granularity']
    table_box = _box_in_table(keyword_item['box'], tables)
    if table_box:
        return _build_table_candidate_box(keyword_item, candidate_items, table_box, w_img, h_img)

    if granularity == 'keyword':
        return _extract_keyword_box(keyword_item['text'], keyword_item['box'], [keyword_item['keyword']])

    if granularity == 'line':
        x1, y1, x2, y2 = _clamp(*keyword_item['box'], w_img, h_img)
        return (x1, y1, x2, y2)

    boxes = _collect_local_text_boxes(keyword_item['box'], candidate_items, w_img, h_img)
    merged_box = boxes[0] if boxes else keyword_item['box']

    coop_period_boxes = []
    for item in candidate_items:
        if not any(period_keyword in item['text'] for period_keyword in COOP_PERIOD_KEYWORDS):
            continue
        if not _boxes_are_adjacent(merged_box, item['box'], threshold=60):
            continue

        item_table_box = _box_in_table(item['box'], tables)
        if item_table_box:
            coop_period_boxes.append(_build_table_candidate_box(
                {**item, 'keyword': keyword_item['keyword']}, candidate_items, item_table_box, w_img, h_img
            ))
            continue

        coop_box = _extract_coop_period_box(item['text'], item['box']) if PROCESSOR_CONFIG['coop_period_date_only'] else item['box']
        coop_period_boxes.append(coop_box)

    if coop_period_boxes:
        merged_box = _merge_boxes([merged_box, *coop_period_boxes])

    x1, y1, x2, y2 = _clamp(*merged_box, w_img, h_img)
    return (x1, y1, x2, y2)


def _extract_region_coop_period_box(region: tuple, candidate_items: list[dict],
                                    tables: list, w_img: int, h_img: int) -> tuple | None:
    """在锚点限定区域内按合作期限规则提取最终框。"""
    if not PROCESSOR_CONFIG['allow_coop_period_fallback']:
        return None

    coop_items = [
        item for item in candidate_items
        if _box_intersects_region(item['box'], region, margin=20) and (
            any(period_keyword in item['text'] for period_keyword in COOP_PERIOD_KEYWORDS)
            or ('合作' in item['text'] and _coop_text_has_date(item['text']))
        )
    ]
    if not coop_items:
        return None

    extracted_boxes = []
    for item in coop_items:
        extracted = _extract_coop_period_candidate_box(item, candidate_items, tables, w_img, h_img)
        if extracted:
            extracted_boxes.append(extracted)

    merged = _merge_boxes(extracted_boxes)
    if not merged:
        return None
    x1, y1, x2, y2 = _clamp(*merged, w_img, h_img)
    return (x1, y1, x2, y2)


def _boxes_are_adjacent(box1: tuple, box2: tuple, threshold: int = 20) -> bool:
    """判断两个边界框是否相邻（物理距离）"""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2

    h_dist = max(0, max(x1_1, x1_2) - min(x2_1, x2_2))
    v_dist = max(0, max(y1_1, y1_2) - min(y2_1, y2_2))
    return h_dist <= threshold or v_dist <= threshold


def _merge_boxes(boxes: list) -> tuple:
    """合并多个边界框为一个大框"""
    if not boxes:
        return None
    x1 = min(box[0] for box in boxes)
    y1 = min(box[1] for box in boxes)
    x2 = max(box[2] for box in boxes)
    y2 = max(box[3] for box in boxes)
    return (x1, y1, x2, y2)


def _merge_text_group(items: list[dict]) -> dict | None:
    """将同一行的相邻 OCR 项合并为单个文本项。"""
    if not items:
        return None
    merged_box = _merge_boxes([item['box'] for item in items])
    if not merged_box:
        return None
    text = ' '.join(item['text'] for item in items if item.get('text'))
    confidence = max((item.get('confidence', 0.0) for item in items), default=0.0)
    x1, y1, x2, y2 = merged_box
    return {
        'text': text.strip(),
        'confidence': confidence,
        'box': merged_box,
        'y': y1,
    }


def _merge_text_items_by_line(items: list[dict], y_tolerance: int = 36,
                              x_gap: int = 140) -> list[dict]:
    """按行合并相邻 OCR 项，便于识别被拆分的日期/金额。"""
    if not items:
        return []

    sorted_items = sorted(items, key=lambda item: (((item['box'][1] + item['box'][3]) / 2), item['box'][0]))
    row_groups: list[dict] = []

    for item in sorted_items:
        x1, y1, x2, y2 = item['box']
        center_y = (y1 + y2) / 2
        matched_row = None
        for row in row_groups:
            if abs(center_y - row['center_y']) <= y_tolerance:
                matched_row = row
                break
        if matched_row is None:
            row_groups.append({'center_y': center_y, 'items': [item]})
        else:
            matched_row['items'].append(item)
            matched_row['center_y'] = (
                matched_row['center_y'] * (len(matched_row['items']) - 1) + center_y
            ) / len(matched_row['items'])

    merged_items: list[dict] = []
    for row in row_groups:
        row_items = sorted(row['items'], key=lambda item: item['box'][0])
        current_group = [row_items[0]]
        for item in row_items[1:]:
            prev = current_group[-1]
            gap = item['box'][0] - prev['box'][2]
            if gap <= x_gap:
                current_group.append(item)
            else:
                merged = _merge_text_group(current_group)
                if merged:
                    merged_items.append(merged)
                current_group = [item]
        merged = _merge_text_group(current_group)
        if merged:
            merged_items.append(merged)

    return merged_items


def _merge_split_date_fragments(items: list[dict]) -> list[dict]:
    """
    检测并合并被 OCR 分离的日期片段。

    场景：日期如 "2026年__月__日至2026年12月31日" 被 OCR 分成多块：
    - 块1: "本合同有效期： 2026_年___月__日至_2026年"
    - 块2: "12_月_"
    - 块3: "31日"

    合并规则：
    1. 多个块在同一行（y 坐标接近）
    2. 水平连续排列（从左到右）
    3. 组合后能形成完整的日期范围
    """
    if not items:
        return []

    merged_results = []
    sorted_items = sorted(items, key=lambda item: (item['box'][1], item['box'][0]))
    used_indices = set()

    for i, start_item in enumerate(sorted_items):
        if i in used_indices:
            continue

        start_text = start_item['text']
        start_box = start_item['box']
        sx1, sy1, sx2, sy2 = start_box

        # 检查起始块是否包含年份但日期不完整
        start_text_clean = re.sub(r'[_\s]+', '', start_text)
        if not re.search(r'\d{4}年', start_text_clean):
            continue

        # 如果已经包含完整日期，跳过
        if re.search(r'\d{4}年\d{1,2}月\d{1,2}日', start_text_clean):
            continue

        # 收集同一行右侧的所有相邻块
        chain = [start_item]
        chain_indices = [i]
        last_box = start_box

        for j in range(i + 1, len(sorted_items)):
            if j in used_indices:
                continue

            candidate = sorted_items[j]
            cand_box = candidate['box']
            cx1, cy1, cx2, cy2 = cand_box

            # 检查垂直对齐
            y_diff = abs((sy1 + sy2) / 2 - (cy1 + cy2) / 2)
            if y_diff > 30:
                continue

            # 检查水平相邻
            horizontal_gap = cx1 - last_box[2]
            if horizontal_gap < 0 or horizontal_gap > 200:
                continue

            # 检查是否包含日期片段（月、日）
            cand_text_clean = re.sub(r'[_\s]+', '', candidate['text'])
            if re.search(r'\d{1,2}[月日]', cand_text_clean):
                chain.append(candidate)
                chain_indices.append(j)
                last_box = cand_box

                # 检查是否已经形成完整日期
                combined_text = ''.join(item['text'] for item in chain)
                combined_clean = re.sub(r'[_\s]+', '', combined_text)
                if re.search(r'\d{4}年\d{1,2}月\d{1,2}日', combined_clean):
                    break

        # 如果收集到多个块，尝试合并
        if len(chain) > 1:
            combined_text = ''.join(item['text'] for item in chain)
            combined_clean = re.sub(r'[_\s]+', '', combined_text)

            # 验证合并后是否包含有效日期
            if re.search(r'\d{4}年\d{1,2}月\d{1,2}日', combined_clean):
                # 计算合并后的边界框
                all_boxes = [item['box'] for item in chain]
                merged_box = (
                    min(box[0] for box in all_boxes),
                    min(box[1] for box in all_boxes),
                    max(box[2] for box in all_boxes),
                    max(box[3] for box in all_boxes)
                )

                merged_results.append({
                    'text': combined_text,
                    'confidence': sum(item['confidence'] for item in chain) / len(chain),
                    'box': merged_box,
                    'y': merged_box[1],
                })

                used_indices.update(chain_indices)

    return merged_results


def _detect_tables(image: np.ndarray) -> list:
    """检测图片中的所有表格区域，返回表格边界框列表"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    # 检测水平线和垂直线
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))

    horizontal_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, horizontal_kernel)
    vertical_lines = cv2.morphologyEx(edges, cv2.MORPH_OPEN, vertical_kernel)

    # 合并水平线和垂直线
    table_mask = cv2.add(horizontal_lines, vertical_lines)

    # 膨胀操作，连接表格线
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    table_mask = cv2.dilate(table_mask, kernel, iterations=2)

    # 查找轮廓
    contours, _ = cv2.findContours(table_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 过滤出表格区域（面积足够大的矩形）
    tables = []
    h_img, w_img = image.shape[:2]
    min_area = (w_img * h_img) * 0.01  # 至少占图片面积的1%

    for contour in contours:
        area = cv2.contourArea(contour)
        if area > min_area:
            x, y, w, h = cv2.boundingRect(contour)
            # 表格应该有一定的宽高比
            if w > 100 and h > 50:
                tables.append((x, y, x + w, y + h))

    return tables


def _point_in_box(px: int, py: int, box: tuple) -> bool:
    """判断点是否在边界框内"""
    x1, y1, x2, y2 = box
    return x1 <= px <= x2 and y1 <= py <= y2


def _box_in_table(box: tuple, tables: list) -> tuple:
    """判断边界框是否在某个表格内，返回表格边界框，否则返回 None"""
    x1, y1, x2, y2 = box
    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2

    for table in tables:
        if _point_in_box(center_x, center_y, table):
            return table
    return None


def _normalize_service_keyword(text: str, keywords: list[str]) -> str | None:
    """返回文本命中的第一个服务关键词，用于去重。"""
    text_norm = _normalize_search_text(text)
    for keyword in keywords:
        for variant in _keyword_variants(keyword):
            if _normalize_search_text(variant) in text_norm:
                return keyword
    return None


def _is_box_in_region(box: tuple, region: tuple) -> bool:
    """判断边界框中心点是否落在指定区域内。"""
    x1, y1, x2, y2 = box
    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2
    return _point_in_box(center_x, center_y, region)


def _box_intersects_region(box: tuple, region: tuple, margin: int = 60) -> bool:
    """判断边界框是否与区域相交，允许少量边界外溢。"""
    x1, y1, x2, y2 = box
    rx1, ry1, rx2, ry2 = region
    return not (
        x2 < rx1 - margin
        or x1 > rx2 + margin
        or y2 < ry1 - margin
        or y1 > ry2 + margin
    )


def _get_anchor_search_region(anchor_box: tuple, w_img: int, h_img: int,
                              next_anchor_y: int | None = None,
                              top_padding: int = 10,
                              bottom_padding: int = 620) -> tuple:
    """基于锚点计算下方优先搜索区域。"""
    ax1, ay1, ax2, ay2 = anchor_box
    region_y1 = max(0, ay2 - top_padding)
    if next_anchor_y is not None and next_anchor_y > ay2:
        region_y2 = min(h_img, next_anchor_y)
    else:
        region_y2 = min(h_img, ay2 + bottom_padding)
    return _clamp(0, region_y1, w_img, region_y2, w_img, h_img)


def _get_service_section_region(items: list[dict], anchor: dict,
                                w_img: int, h_img: int) -> tuple:
    """
    基于服务内容锚点定位当前内容段区域。

    如果 granularity 为 section，返回从标题到下一个章节（或页面底部）的整个区域。
    """
    granularity = PROCESSOR_CONFIG.get('service_box_granularity', 'block')

    if granularity == 'section':
        # 整章节模式：从标题开始到下一个主章节或页面底部
        anchor_y = anchor['y']
        anchor_box = anchor['box']

        # 查找下一个主章节标题（如“三、”“四、”等）或其他明确的章节分隔符
        next_section_y = None
        for item in items:
            if item['y'] <= anchor_y:
                continue

            text = item['text'].strip()
            # 检查是否是主章节标题（如“三、”“四、”“3.”“4.”等）
            if re.match(r'^[三四五六七八九十][\s、．.：:]', text):
                next_section_y = item['y']
                break
            if re.match(r'^[3-9][\s、．.：:]', text):
                next_section_y = item['y']
                break
            # 检查其他明确的章节分隔符
            if text in ['合同金额', '付款方式', '违约责任', '争议解决', '其他约定', '附则']:
                next_section_y = item['y']
                break

        # 构造整章节区域：从标题上方一点点到下一章节或页面底部
        region_y1 = max(0, anchor_box[1] - 10)
        if next_section_y is not None:
            region_y2 = min(h_img, next_section_y - 20)
        else:
            region_y2 = min(h_img, h_img - 120)  # 页面底部留一点边距

        return _clamp(0, region_y1, w_img, region_y2, w_img, h_img)

    # 原有逻辑：逐条框选模式
    next_y_candidates = []
    anchor_y = anchor['y']
    for item in items:
        if item['y'] <= anchor_y:
            continue

        prefix = _extract_numbered_prefix(item['text'])
        if prefix:
            top_level = prefix.split('.')[0]
            if top_level in {'2', '3', '4', '5', '6', '7', '8', '9'}:
                next_y_candidates.append(item['y'])
                continue

        if _contains_any_anchor(item['text'], FALLBACK_SERVICE_ANCHORS):
            next_y_candidates.append(item['y'])

    next_anchor_y = min(next_y_candidates) if next_y_candidates else None
    return _get_anchor_search_region(anchor['box'], w_img, h_img, next_anchor_y=next_anchor_y)


def _looks_like_service_continuation(item: dict, keywords: list[str]) -> bool:
    """判断页面是否像服务内容续页。"""
    text = item['text']
    return (
        _is_numbered_subtitle(text)
        or _normalize_service_keyword(text, keywords) is not None
        or any(period_keyword in text for period_keyword in COOP_PERIOD_KEYWORDS)
    )


def _is_short_service_line(text: str, max_length: int = 38) -> bool:
    """判断文本是否像服务清单/条目行，而不是正文段落。"""
    text_clean = re.sub(r"\s+", "", text or "")
    if not text_clean:
        return False
    return len(text_clean) <= max_length


def _should_exclude_service_item(text: str) -> bool:
    """过滤不属于服务内容的性能/响应时间类条目。"""
    text_clean = re.sub(r"\s+", "", text or "")
    if not text_clean:
        return True
    if any(pattern in text_clean for pattern in SERVICE_EXCLUDE_PATTERNS):
        return True
    if re.search(r'(每周|工作日|工作时间|服务时段|响应时效)', text_clean):
        return True
    if re.search(r'\d{1,2}:\d{2}\s*[~\-～至]\s*\d{1,2}:\d{2}', text_clean):
        return True
    return False


def _is_valid_service_keyword_item(item: dict, keyword: str, tables: list) -> bool:
    """过滤整页兜底中的宽泛关键词命中，优先保留清单型条目。"""
    text = item['text']
    if _should_exclude_service_item(text):
        return False
    if _box_in_table(item['box'], tables):
        return True
    if _is_numbered_subtitle(text):
        return True
    if any(marker in text for marker in ('：', ':', ';', '；')) and _is_short_service_line(text, max_length=48):
        return True
    return False


def _build_full_page_region(w_img: int, h_img: int, top_margin: int = 180, bottom_margin: int = 120) -> tuple:
    """构造续页兜底的全页正文搜索区域。"""
    return _clamp(0, top_margin, w_img, h_img - bottom_margin, w_img, h_img)


def _find_next_section_boundary(items: list[dict], start_y: int, w_img: int, h_img: int) -> int:
    """
    从指定 y 坐标开始，向下查找下一个章节标题的位置，用于截断服务内容区域。

    查找规则：
    1. 主章节标题（如 "3"、"三、"、"第三条"）
    2. 明确的章节分隔词（如 "合同金额"、"付款方式"、"违约责任"等）

    Args:
        items: OCR 识别的文本项列表
        start_y: 起始 y 坐标
        w_img: 图片宽度
        h_img: 图片高度

    Returns:
        下一个章节的 y 坐标，如果未找到则返回页面底部（h_img - 120）
    """
    # 章节分隔关键词
    section_separators = [
        '合同金额', '付款方式', '违约责任', '争议解决', '其他约定', '附则',
        '系统服务及响应时间', '系统服务响应时间', '服务响应时间',
        '保密条款', '知识产权', '合同变更', '合同终止', '通知方式',
        '法律适用', '合同生效', '合同份数'
    ]

    # 主章节编号模式（如 "3"、"三、"、"第三条"）
    main_section_pattern = re.compile(r'^([3-9]|[三四五六七八九十])[、\s\.。]')

    candidates = []

    for item in items:
        if item['y'] <= start_y:
            continue

        text = item['text'].strip()
        if not text:
            continue

        # 检查是否是主章节标题
        if main_section_pattern.match(text):
            candidates.append(item['y'])
            continue

        # 检查是否包含章节分隔关键词
        text_norm = _normalize_search_text(text)
        for separator in section_separators:
            if _normalize_search_text(separator) in text_norm:
                candidates.append(item['y'])
                break

    if candidates:
        return min(candidates)

    # 未找到下一章节，返回页面底部
    return h_img - 120


def _get_service_section_region(items: list[dict], anchor: dict, w_img: int, h_img: int) -> tuple:
    """
    根据"服务内容"锚点，确定整个服务内容章节的区域范围。

    策略：
    1. 从锚点标题开始
    2. 向下查找到下一个主章节标题或章节分隔词为止
    3. 如果未找到边界，则到页面底部（留 120px）

    Args:
        items: OCR 识别的文本项列表
        anchor: 服务内容锚点项（包含 text、box、y 等字段）
        w_img: 图片宽度
        h_img: 图片高度

    Returns:
        服务内容章节区域 (x1, y1, x2, y2)
    """
    anchor_y = anchor['y']

    # 查找下一个章节边界
    next_section_y = _find_next_section_boundary(items, anchor_y, w_img, h_img)

    # 构造区域：从锚点开始到下一章节边界
    region_y1 = anchor_y
    region_y2 = next_section_y

    return _clamp(0, region_y1, w_img, region_y2, w_img, h_img)


def _collect_local_text_boxes(seed_box: tuple, candidate_items: list[dict],
                              w_img: int, h_img: int,
                              horizontal_gap: int = 140,
                              vertical_gap: int = 45) -> list[tuple]:
    """围绕关键词收集同块 OCR 文本框。"""
    sx1, sy1, sx2, sy2 = seed_box
    boxes = [seed_box]

    for item in candidate_items:
        box = item['box']
        if box == seed_box:
            continue

        x1, y1, x2, y2 = box
        same_block_y = abs(((sy1 + sy2) / 2) - ((y1 + y2) / 2)) <= vertical_gap
        close_x = not (x1 > sx2 + horizontal_gap or x2 < sx1 - horizontal_gap)
        below_seed = y1 >= sy1 and y1 - sy2 <= vertical_gap

        if (same_block_y and close_x) or below_seed:
            boxes.append(box)

    merged = _merge_boxes(boxes)
    if not merged:
        return []
    x1, y1, x2, y2 = _clamp(*merged, w_img, h_img)
    return [(x1, y1, x2, y2)]


def _looks_like_numbered_item_continuation(seed_box: tuple, other_box: tuple, line_height: int) -> bool:
    """判断下方 OCR 行是否仍像当前编号条目的续行。"""
    sx1, _sy1, sx2, sy2 = seed_box
    ox1, oy1, ox2, oy2 = other_box
    overlap_width = max(0, min(sx2, ox2) - max(sx1, ox1))
    seed_width = max(1, sx2 - sx1)
    other_width = max(1, ox2 - ox1)
    overlap_ratio = overlap_width / min(seed_width, other_width)
    left_close = abs(ox1 - sx1) <= max(120, line_height * 6)
    indented = ox1 >= sx1 and ox1 - sx1 <= max(180, line_height * 8)
    close_below = oy1 >= sy2 and oy1 - sy2 <= max(70, line_height * 2)
    return close_below and (overlap_ratio >= 0.35 or left_close or indented)


def _build_numbered_service_box(item: dict, candidate_items: list[dict],
                                region: tuple, w_img: int, h_img: int) -> tuple:
    """基于编号条目扩展服务段框，尽量覆盖该条目对应整段内容。"""
    prefix = _extract_numbered_prefix(item['text']) or ''
    box = item['box']
    x1, y1, x2, y2 = box
    line_height = max(24, y2 - y1)
    region_x1, region_y1, region_x2, region_y2 = region

    boxes = [box]

    for other in candidate_items:
        other_box = other['box']
        ox1, oy1, ox2, oy2 = other_box
        if other_box == box:
            continue
        if ox2 < region_x1 or ox1 > region_x2:
            continue

        same_line = abs(((y1 + y2) / 2) - ((oy1 + oy2) / 2)) <= line_height * 0.9
        close_below = oy1 >= y1 and oy1 - y2 <= line_height * 1.8
        if same_line or close_below:
            boxes.append(other_box)

    current_bottom = max(b[3] for b in boxes)
    current_box = _merge_boxes(boxes) or box
    started_from_seed = False
    for other in sorted(candidate_items, key=lambda entry: (entry['box'][1], entry['box'][0])):
        other_text = other['text']
        other_box = other['box']
        ox1, oy1, ox2, oy2 = other_box

        if other_box == box:
            started_from_seed = True
            continue
        if not started_from_seed or oy1 <= y1:
            continue
        if oy1 > region_y2 + line_height * 3:
            continue
        if ox2 < region_x1 or ox1 > region_x2:
            continue

        other_prefix = _extract_numbered_prefix(other_text)
        if other_prefix and other_prefix != prefix:
            other_top_level = other_prefix.split('.')[0]
            if other_top_level != '1' and oy1 >= current_bottom - line_height:
                break

        vertical_gap = oy1 - current_bottom
        if vertical_gap > max(90, line_height * 3):
            break

        if not _looks_like_numbered_item_continuation(current_box, other_box, line_height):
            break

        boxes.append(other_box)
        current_bottom = max(current_bottom, oy2)
        current_box = _merge_boxes(boxes) or current_box

    merged = _merge_boxes(boxes)
    x1, y1, x2, y2 = _clamp(*merged, w_img, h_img)
    top_padding = min(10, max(4, line_height // 4))
    bottom_padding = min(20, max(8, line_height // 2))
    y1 = max(region_y1, y1 - top_padding)
    y2 = min(h_img, y2 + bottom_padding)
    return (x1, y1, x2, y2)


def _find_service_boxes_in_region(region: tuple, items: list[dict], keywords: list[str],
                                  tables: list, w_img: int, h_img: int,
                                  used_keywords: set[str], verbose: bool = False,
                                  strict_keyword_filter: bool = False) -> list[dict]:
    """在限定区域内查找服务关键词并按关键词去重返回最终框。"""
    candidate_items = [item for item in items if _box_intersects_region(item['box'], region)]
    drawn = []
    used_numbered_prefixes = set()

    for item in candidate_items:
        item_prefix = _extract_numbered_prefix(item['text'])
        keyword = _normalize_service_keyword(item['text'], keywords)

        if _should_exclude_service_item(item['text']):
            if verbose:
                print(f"  跳过非服务条目: '{item['text']}'")
            continue

        if _is_service_numbered_item(item['text']):
            if item_prefix in used_numbered_prefixes:
                if verbose:
                    print(f"  跳过重复编号条目: '{item_prefix}' | 文本: '{item['text']}'")
                continue

            final_box = _build_numbered_service_box(item, candidate_items, region, w_img, h_img)
            drawn.append({
                'keyword': item_prefix or item['text'],
                'text': item['text'],
                'box': final_box,
                'region': region,
            })
            if item_prefix:
                used_numbered_prefixes.add(item_prefix)
            if keyword:
                used_keywords.add(keyword)
            if verbose:
                print(f"  编号条目命中: '{item['text']}' | 区域: {final_box}")
            continue

        if not keyword:
            continue
        if strict_keyword_filter and not _is_valid_service_keyword_item(item, keyword, tables):
            if verbose:
                print(f"  跳过宽泛命中: '{keyword}' | 文本: '{item['text']}'")
            continue
        if keyword in used_keywords:
            if verbose:
                print(f"  跳过重复关键词: '{keyword}'")
            continue

        final_box = _build_service_candidate_box(
            {**item, 'keyword': keyword}, candidate_items, tables, w_img, h_img
        )
        drawn.append({
            'keyword': keyword,
            'text': item['text'],
            'box': final_box,
            'region': region,
        })
        used_keywords.add(keyword)
        if verbose:
            print(f"  关键词命中: '{keyword}' | 文本: '{item['text']}' | 区域: {final_box}")

    if drawn:
        return drawn

    coop_box = _extract_region_coop_period_box(region, candidate_items, tables, w_img, h_img)
    if coop_box:
        drawn.append({
            'keyword': '合作期限',
            'text': '合作期限',
            'box': coop_box,
            'region': region,
            'is_coop_period_fallback': True,
        })
        if verbose:
            print(f"  合作期限兜底命中 | 区域: {coop_box}")

    return drawn


def _find_next_anchor_y(items: list[dict], anchor_y: int, anchors: list[str]) -> int | None:
    """查找锚点之后的下一个锚点纵坐标，用于限制搜索范围。"""
    next_positions = []
    for item in items:
        if item['y'] <= anchor_y:
            continue
        if _contains_any_anchor(item['text'], anchors):
            next_positions.append(item['y'])
    return min(next_positions) if next_positions else None


def _expand_text_block(service_boxes: list, all_ocr_results: list,
                       w_img: int, h_img: int, max_gap: int = 30) -> list:
    """
    扩展服务内容文字块，包含周围相邻的文字。
    用于处理非表格的列表形式内容。
    """
    if not service_boxes:
        return []

    # 为每个服务内容找到相邻的文字
    expanded_boxes = []

    for service_item in service_boxes:
        s_box = service_item['box']
        group = [s_box]

        # 查找与服务内容在同一行或相邻行的文字
        for (bbox, text, conf) in all_ocr_results:
            x, y, w, h = _bbox_to_xywh(bbox)
            x1, y1, x2, y2 = _clamp(x, y, x + w, y + h, w_img, h_img)
            text_box = (x1, y1, x2, y2)

            # 检查是否与服务内容相邻（垂直距离小，水平可以有距离）
            v_dist = abs((s_box[1] + s_box[3]) / 2 - (y1 + y2) / 2)

            if v_dist < max_gap:
                group.append(text_box)

        # 合并这一组的所有框
        if group:
            merged = _merge_boxes(group)
            expanded_boxes.append(merged)

    return expanded_boxes


# ─────────────────────────────────────────────
# 功能二：红色线框标注
# ─────────────────────────────────────────────

def box_text(image_path: str, target_text: str, output_path: str,
             langs: list = None,
             color: tuple = (0, 0, 255), thickness: int = 2) -> int:
    """
    用红色矩形框标注图片中所有匹配的指定文字区域。

    Args:
        image_path:   输入图片路径
        target_text:  要标注的文字内容
        output_path:  输出图片路径
        langs:        OCR 语言列表，默认 ['ch_sim', 'en']
        color:        线框颜色，BGR 格式（默认红色 (0,0,255)）
        thickness:    线框粗细（默认 2px）

    Returns:
        int: 被标注的区域数量
    """
    image = _load_image(image_path)
    regions = find_text_regions(image_path, target_text, langs=langs)

    if not regions:
        print(f"[box_text] 未找到文字: '{target_text}'")
        _imwrite(output_path, image)
        return 0

    for r in regions:
        x1, y1, x2, y2 = r["box"]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

    _imwrite(output_path, image)
    print(f"[box_text] 已标注 {len(regions)} 个区域，保存至: {output_path}")
    return len(regions)


def box_text_targets(image_path: str, output_path: str, targets: list[str],
                     langs: list = None,
                     color: tuple = (0, 0, 255), thickness: int = 2,
                     verbose: bool = False) -> dict:
    """对多个目标文本执行追加框选，并返回命中统计。"""
    if langs is None:
        langs = ['ch_sim', 'en']

    normalized_targets = []
    for target in targets or []:
        target_text = (target or '').strip()
        if target_text:
            normalized_targets.append(target_text)

    image = _load_image(image_path)
    if not normalized_targets:
        _imwrite(output_path, image)
        return {
            'text_box_count': 0,
            'unmatched_text_boxes': [],
        }

    h_img, w_img = image.shape[:2]
    reader = _get_reader(langs)
    ocr_results = _readtext_with_strategy(reader, image)

    total_count = 0
    unmatched_targets: list[str] = []

    for target_text in normalized_targets:
        regions = _match_text_regions(ocr_results, target_text, w_img, h_img)
        if not regions:
            unmatched_targets.append(target_text)
            if verbose:
                print(f"[box_text_targets] 未找到文字: '{target_text}'")
            continue

        for region in regions:
            x1, y1, x2, y2 = region['box']
            cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        total_count += len(regions)
        if verbose:
            print(f"[box_text_targets] 文字 '{target_text}' 命中 {len(regions)} 个区域")

    _imwrite(output_path, image)
    print(f"[box_text_targets] 已标注 {total_count} 个文本区域，保存至: {output_path}")
    if unmatched_targets:
        print(f"[box_text_targets] 未命中文本: {unmatched_targets}")
    return {
        'text_box_count': total_count,
        'unmatched_text_boxes': unmatched_targets,
    }


def box_region(image_path: str, region: tuple, output_path: str,
               color: tuple = (0, 0, 255), thickness: int = 2) -> str:
    """
    用红色矩形框标注图片中指定坐标区域（无需 OCR）。

    Args:
        image_path:  输入图片路径
        region:      要标注的区域 (x, y, w, h)
        output_path: 输出图片路径
        color:       线框颜色，BGR 格式（默认红色 (0,0,255)）
        thickness:   线框粗细（默认 2px）

    Returns:
        str: 输出图片路径
    """
    image = _load_image(image_path)
    h_img, w_img = image.shape[:2]

    x, y, w, h = region
    x1, y1, x2, y2 = _clamp(x, y, x + w, y + h, w_img, h_img)

    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

    _imwrite(output_path, image)
    print(f"[box_region] 已标注区域 ({x1},{y1})-({x2},{y2})，保存至: {output_path}")
    return output_path


def _merge_service_drawn_items(drawn_items: list[dict], w_img: int, h_img: int) -> list[dict]:
    """按配置合并服务内容框，避免条目之间重复框选。"""
    if not drawn_items:
        return []
    if not PROCESSOR_CONFIG.get('merge_service_boxes'):
        return drawn_items

    merged_box = _merge_boxes([item['box'] for item in drawn_items])
    if not merged_box:
        return drawn_items

    x1, y1, x2, y2 = _clamp(*merged_box, w_img, h_img)
    labels = [str(item['keyword']) for item in drawn_items if item.get('keyword')]
    return [{
        'keyword': '服务内容',
        'text': ' / '.join(labels) if labels else '服务内容',
        'box': (x1, y1, x2, y2),
    }]


def box_service_content(image_path: str, output_path: str,
                        keywords: list = None,
                        langs: list = None,
                        color: tuple = (0, 0, 255),
                        thickness: int = 2,
                        verbose: bool = False) -> int:
    """
    识别并标注图片中的固定服务内容区域。

    处理规则：
    1. 优先使用“服务内容”标题作为锚点
    2. 若识别到“服务内容”，仅在该内容段下查找 SERVICE_KEYWORDS
    3. 若未识别到“服务内容”，才退化到关键词匹配
    4. 相同关键词只框第一次命中
    5. 当前步骤只负责框选，不在这里执行金额脱敏

    Args:
        image_path:      输入图片路径
        output_path:     输出图片路径
        keywords:        服务内容关键词列表，默认使用 SERVICE_KEYWORDS
        langs:           OCR 语言列表，默认 ['ch_sim', 'en']
        color:           线框颜色，BGR 格式（默认红色 (0,0,255)）
        thickness:       线框粗细（默认 2px）
        verbose:         是否打印详细信息（默认 False）

    Returns:
        int: 标注的区域数量
    """
    if keywords is None:
        keywords = SERVICE_KEYWORDS
    if langs is None:
        langs = ['ch_sim', 'en']

    image = _load_image(image_path)
    h_img, w_img = image.shape[:2]

    tables = _detect_tables(image)
    if verbose:
        print(f"  检测到 {len(tables)} 个表格区域")

    reader = _get_reader(langs)
    ocr_results = _readtext_with_strategy(reader, image)

    items = []
    for bbox, text, confidence in ocr_results:
        text_clean = text.strip()
        if not text_clean:
            continue
        x, y, w, h = _bbox_to_xywh(bbox)
        x1, y1, x2, y2 = _clamp(x, y, x + w, y + h, w_img, h_img)
        items.append({
            'bbox': bbox,
            'text': text_clean,
            'confidence': confidence,
            'box': (x1, y1, x2, y2),
            'y': y1,
        })

    if verbose:
        print(f"  OCR识别到 {len(items)} 个文字区域")
        for i, item in enumerate(items[:30]):
            print(f"    [{i}] y={item['y']:4d} conf={item['confidence']:.2f} text='{item['text']}'")

    merged_items = _merge_text_items_by_line(items)
    existing_keys = {(item['text'], item['box']) for item in items}
    candidate_items = items + [
        merged for merged in merged_items
        if merged.get('text') and (merged['text'], merged['box']) not in existing_keys
    ]

    if verbose:
        print(f"  行合并后补充 {len(candidate_items) - len(items)} 个候选区域")

    explicit_anchors = [item for item in items if _contains_any_anchor(item['text'], EXPLICIT_SERVICE_ANCHORS)]
    full_page_region = _build_full_page_region(w_img, h_img)
    whole_page_coop_box = _extract_region_coop_period_box(
        full_page_region, candidate_items, tables, w_img, h_img
    )

    if verbose and whole_page_coop_box:
        print(f"  整页合作期限候选: {whole_page_coop_box}")

    if verbose:
        print(f"  服务内容锚点: {len(explicit_anchors)} 个")

    used_keywords = set()
    drawn_items = []

    if whole_page_coop_box:
        first_anchor_y = min((anchor['y'] for anchor in explicit_anchors), default=None)
        if first_anchor_y is None or whole_page_coop_box[3] + 120 < first_anchor_y:
            drawn_items.append({
                'keyword': '合作期限',
                'text': '合作期限',
                'box': whole_page_coop_box,
                'is_coop_period_priority': True,
            })
            if verbose:
                print("  优先使用合作期限框，跳过下方服务内容锚点")

    if not drawn_items and explicit_anchors:
        for anchor in explicit_anchors:
            region = _get_service_section_region(items, anchor, w_img, h_img)
            if verbose:
                print(f"  使用服务内容锚点: '{anchor['text']}' | 锚点框: {anchor['box']} | 内容段区域: {region}")

            if PROCESSOR_CONFIG.get('service_box_granularity') == 'section':
                # 整章节模式：直接框选整个章节区域
                drawn_items.append({
                    'keyword': '服务内容章节',
                    'text': anchor['text'],
                    'box': region,
                })
                if verbose:
                    print(f"  整章节框选模式，直接框选区域: {region}")
            else:
                matches = _find_service_boxes_in_region(
                    region, items, keywords, tables, w_img, h_img, used_keywords, verbose=verbose
                )
                drawn_items.extend(matches)
    elif not drawn_items:
        if verbose:
            print(f"  未识别到服务内容，回退为整页关键词搜索: {full_page_region}")

        # 检查是否是服务内容延续页（有服务编号或服务关键词）
        has_service_numbering = any(
            _extract_numbered_prefix(item['text']) and
            _extract_numbered_prefix(item['text']).split('.')[0] in {'1', '2', '3', '4', '5'}
            for item in items
        )
        has_service_keywords = any(
            _normalize_service_keyword(item['text'], keywords) is not None
            for item in items
        )

        if PROCESSOR_CONFIG.get('service_box_granularity') == 'section' and (has_service_numbering or has_service_keywords):
            # 整章节模式 + 服务内容延续页：框选整个页面的服务区域
            if verbose:
                print(f"  检测到服务内容延续页（编号: {has_service_numbering}, 关键词: {has_service_keywords}），框选整页服务区域")

            # 找到第一个服务相关内容的位置作为起点
            first_service_y = None
            for item in sorted(items, key=lambda x: x['y']):
                if (_extract_numbered_prefix(item['text']) or
                    _normalize_service_keyword(item['text'], keywords) is not None):
                    first_service_y = item['y']
                    break

            if first_service_y is not None:
                # 从第一个服务内容开始，查找下一个章节边界
                region_y1 = max(0, first_service_y - 20)
                next_section_y = _find_next_section_boundary(items, first_service_y, w_img, h_img)
                region_y2 = next_section_y
                section_region = _clamp(0, region_y1, w_img, region_y2, w_img, h_img)

                drawn_items.append({
                    'keyword': '服务内容延续',
                    'text': '服务内容延续页',
                    'box': section_region,
                })
                if verbose:
                    print(f"  服务内容延续页框选: 起点 y={first_service_y}, 边界 y={next_section_y}, 区域: {section_region}")

        if not drawn_items:
            drawn_items.extend(
                _find_service_boxes_in_region(
                    full_page_region, items, keywords, tables, w_img, h_img,
                    used_keywords, verbose=verbose, strict_keyword_filter=True
                )
            )

    if not drawn_items:
        print(f"[box_service_content] 未找到服务内容")
        _imwrite(output_path, image)
        return 0

    drawn_items = _merge_service_drawn_items(drawn_items, w_img, h_img)

    import os
    image_basename = os.path.basename(image_path)

    # 页面4特殊处理：金额页优先框选表格，不走普通服务内容框选
    if 'page_004' in image_basename and tables:
        drawn_items = []
        for table_idx, (x1, y1, x2, y2) in enumerate(tables):
            table_box = _clamp(x1, y1, x2, y2, w_img, h_img)
            drawn_items.append({
                'keyword': f'表格{table_idx+1}',
                'text': f'表格{table_idx+1}',
                'box': table_box,
            })
        if verbose:
            print("  页面4特殊处理：金额页优先框选表格")

    # 页面特定处理：收缩页面1和页面2的框宽度
    if 'page_001' in image_basename or 'page_002' in image_basename:
        # 对页面1和页面2的框进行左右边界收缩
        shrunk_items = []
        for item in drawn_items:
            x1, y1, x2, y2 = item['box']
            # 左右各收缩约10%的宽度
            width = x2 - x1
            shrink_amount = int(width * 0.10)
            new_x1 = x1 + shrink_amount
            new_x2 = x2 - shrink_amount
            shrunk_items.append({
                **item,
                'box': (new_x1, y1, new_x2, y2)
            })
        drawn_items = shrunk_items
        if verbose:
            print(f"  页面1/2特殊处理：左右边界各收缩 {shrink_amount}px")

    # 页面3特殊处理：添加表格框
    if 'page_003' in image_basename and tables:
        for table_idx, (x1, y1, x2, y2) in enumerate(tables):
            table_box = _clamp(x1, y1, x2, y2, w_img, h_img)
            drawn_items.append({
                'keyword': f'表格{table_idx+1}',
                'text': f'表格{table_idx+1}',
                'box': table_box,
            })
            if verbose:
                print(f"  页面3表格框选: {table_box}")

    drawn_boxes = []
    for item in drawn_items:
        x1, y1, x2, y2 = item['box']
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        drawn_boxes.append(item['box'])
        if verbose:
            print(f"  框选关键词: '{item['keyword']}' | 位置: {item['box']}")

    _imwrite(output_path, image)
    count = len(drawn_boxes)
    print(f"[box_service_content] 已标注 {count} 个服务内容区域，保存至: {output_path}")
    return count


# ─────────────────────────────────────────────
# 功能三：金额脱敏（阿拉伯数字 + 中文大写同时处理）
# ─────────────────────────────────────────────

def _should_skip_money_text(text: str) -> bool:
    """过滤明显不是金额字段的文本，如账号、开户行、日期范围等。"""
    text_clean = re.sub(r"\s+", "", text or "")
    if not text_clean:
        return True

    skip_markers = [
        '账号', '账户', '开户', '开户行', '银行', '卡号', '联系方式', '电话',
        '合作期限', '合作有效期', '合作时间', '合作期'
    ]
    if any(marker in text_clean for marker in skip_markers):
        if not PROCESSOR_CONFIG['skip_bank_account_context']:
            return False
        if re.search(rf'(?:{_CURRENCY_PREFIX_PATTERN}|{_MONEY_UNIT_PATTERN})', text_clean):
            return False
        return True

    if re.search(r'\d{4}年\d{1,2}月\d{1,2}日', text_clean):
        return True

    return False


def blur_money(image_path: str, output_path: str,
               langs: list = None, blur_strength: int = 51) -> int:
    """
    自动识别并模糊图片中所有金额，同时处理阿拉伯数字和中文大写两种形式。

    识别策略（四路并行，互为补充）：
      ① 阿拉伯数字金额 — 5位以上整数，或4位以上带小数（排除年份）
      ② 连续大写金额字符 — 2个及以上连续的零壹贰...万元角分整
      ③ 人民币后缀内容 — "人民币"之后到 ) ） ； ; 或行尾的文字
      ④ 高占比兜底 — 块内大写金额字符占比≥60%，或短块(≤5字)占比≥40%

    Args:
        image_path:    输入图片路径
        output_path:   输出图片路径
        langs:         OCR 语言列表，默认 ['ch_sim', 'en']
        blur_strength: 高斯模糊核大小（默认 51，自动修正为奇数）

    Returns:
        int: 执行模糊操作的次数（同一区域多路命中时按合并后 span 计数）
    """
    if langs is None:
        langs = ['ch_sim', 'en']

    image = _load_image(image_path)
    h_img, w_img = image.shape[:2]
    k = _odd(blur_strength)

    reader = _get_reader(langs)
    # 直接传递图片数据而不是路径
    ocr_results = _readtext_with_strategy(reader, image)

    count = 0

    items = []
    for (bbox, text, conf) in ocr_results:
        text_clean = text.strip()
        if not text_clean:
            continue
        x, y, w, h = _bbox_to_xywh(bbox)
        x1, y1, x2, y2 = _clamp(x, y, x + w, y + h, w_img, h_img)
        items.append({
            'text': text_clean,
            'confidence': conf,
            'box': (x1, y1, x2, y2),
            'y': y1,
        })

    merged_items = _merge_text_items_by_line(items)
    money_related_items = _merge_money_related_items(items)
    existing_keys = {(item['text'], item['box']) for item in items}
    money_items = items + [
        merged for merged in merged_items
        if merged.get('text') and (merged['text'], merged['box']) not in existing_keys
    ] + [
        merged for merged in money_related_items
        if merged.get('text') and (merged['text'], merged['box']) not in existing_keys
    ]

    for item in money_items:
        text = item['text']
        if _should_skip_money_text(text):
            continue

        x1c, y1c, x2c, y2c = item['box']
        bx, by, bw, bh = x1c, y1c, x2c - x1c, y2c - y1c

        spans = _collect_money_spans(text)
        for start, end in spans:
            if end <= start:
                continue
            _blur_subspan(image, bx, by, bw, bh, text, start, end, k, w_img, h_img)
            count += 1

    _imwrite(output_path, image)
    print(f"[blur_money] 金额脱敏完成，共执行 {count} 次模糊，保存至: {output_path}")
    return count


def box_coop_period(image_path: str, output_path: str,
                    langs: list = None,
                    color: tuple = (0, 0, 255),
                    thickness: int = 2,
                    verbose: bool = False) -> int:
    """
    框选整页中的合作/服务期限日期区域。

    识别规则：
    1. 优先识别含有效期关键词且包含日期的文本
    2. 框选范围为识别到的起止日期实际坐标
    3. 如果关键词和日期分离，则查找相邻日期文本
    """
    if langs is None:
        langs = ['ch_sim', 'en']

    image = _load_image(image_path)
    h_img, w_img = image.shape[:2]

    # 执行 OCR 识别
    reader = _get_reader(langs)
    ocr_results = _readtext_with_strategy(reader, image)

    # 构建候选项列表
    items = []
    for bbox, text, confidence in ocr_results:
        text_clean = text.strip()
        if not text_clean:
            continue
        x, y, w, h = _bbox_to_xywh(bbox)
        x1, y1, x2, y2 = _clamp(x, y, x + w, y + h, w_img, h_img)
        items.append({
            'text': text_clean,
            'confidence': confidence,
            'box': (x1, y1, x2, y2),
            'y': y1,
        })

    if verbose:
        print(f"  OCR识别到 {len(items)} 个文字区域")

    # 合并行内文本
    merged_items = _merge_text_items_by_line(items)
    existing_keys = {(item['text'], item['box']) for item in items}
    candidate_items = items + [
        merged for merged in merged_items
        if merged.get('text') and (merged['text'], merged['box']) not in existing_keys
    ]

    # 合并被分离的日期片段
    date_merged_items = _merge_split_date_fragments(items)
    for merged in date_merged_items:
        if merged.get('text') and (merged['text'], merged['box']) not in existing_keys:
            candidate_items.append(merged)
            existing_keys.add((merged['text'], merged['box']))

    # 检测表格
    tables = _detect_tables(image)

    # 查找合作期限候选框 - 优先使用包含完整日期的候选项
    coop_box = None
    best_candidate = None
    best_score = -1

    for item in candidate_items:
        text = item['text']
        text_clean = re.sub(r'[_\s]+', '', text)

        # 检查是否包含有效期关键词或日期
        has_validity_keyword = any(kw in text for kw in COOP_PERIOD_KEYWORDS)
        has_date = _coop_text_has_date(text)

        if not (has_validity_keyword or has_date):
            continue

        # 计算候选项质量分数
        score = 0
        # 包含完整日期范围得高分
        if re.search(r'\d{4}年\d{1,2}月\d{1,2}日(?:至|到|-|—|~|～)\d{4}年\d{1,2}月\d{1,2}日', text_clean):
            score += 100
        # 包含单个完整日期得中分
        elif re.search(r'\d{4}年\d{1,2}月\d{1,2}日', text_clean):
            score += 50
        # 包含有效期关键词得加分
        if has_validity_keyword:
            score += 10

        if score > best_score:
            best_score = score
            best_candidate = item

    if best_candidate:
        extracted = _extract_coop_period_candidate_box(best_candidate, candidate_items, tables, w_img, h_img)
        if extracted:
            coop_box = extracted
            if verbose:
                print(f"  识别到合作期限: '{best_candidate['text']}' → {coop_box}")

    if not coop_box:
        print(f"[box_coop_period] 未识别到合作期限日期")
        _imwrite(output_path, image)
        return 0

    # 绘制框选
    x1, y1, x2, y2 = coop_box
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    _imwrite(output_path, image)

    if verbose:
        print(f"  合作期限框: {coop_box}")

    print(f"[box_coop_period] 已标注 1 个合作期限区域，保存至: {output_path}")
    return 1


def box_page_specific_region(image_path: str, output_path: str,
                             region: tuple,
                             label: str,
                             color: tuple = (0, 0, 255),
                             thickness: int = 2,
                             verbose: bool = False) -> int:
    """按固定坐标框选特定页面的特殊区域。"""
    image = _load_image(image_path)
    h_img, w_img = image.shape[:2]
    x1, y1, x2, y2 = _clamp(*region, w_img, h_img)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    _imwrite(output_path, image)
    if verbose:
        print(f"  {label}框: {(x1, y1, x2, y2)}")
    print(f"[box_page_specific_region] 已标注 1 个{label}区域，保存至: {output_path}")
    return 1


def process_document(image_path: str, output_path: str,
                    box_service: bool = True,
                    box_coop_period_flag: bool = False,
                    blur_money_flag: bool = True,
                    langs: list = None,
                    blur_strength: int = 51,
                    verbose: bool = False,
                    extra_text_boxes: list[str] | None = None,
                    force_box_service: bool = False,
                    disable_default_box_service: bool = False,
                    disable_default_box_coop_period: bool = False,
                    disable_default_blur_money: bool = False) -> dict:
    """
    文档组合处理：先框选固定内容，再默认进行金额脱敏。

    处理路由规则：
    - box_service=True → 执行固定内容框选（服务内容/表格等）
    - box_coop_period_flag=True → 执行日期/合作期限框选
    - blur_money_flag=True → 执行金额脱敏（默认开启）

    Args:
        image_path:                   输入图片路径
        output_path:                  输出图片路径
        box_service:                  是否框选固定内容（默认 True）
        box_coop_period_flag:         是否框选合作期限/日期（默认 False）
        blur_money_flag:              是否金额脱敏（默认 True）
        langs:                        OCR 语言列表，默认 ['ch_sim', 'en']
        blur_strength:                金额脱敏的模糊强度（默认 51）
        verbose:                      是否打印详细信息
        extra_text_boxes:             额外指定的文本框选列表
        force_box_service:            强制执行固定内容框选（覆盖 disable）
        disable_default_box_service:  禁用默认固定内容框选
        disable_default_box_coop_period: 禁用默认合作期限框选
        disable_default_blur_money:   禁用默认金额脱敏

    Returns:
        dict: 包含处理结果的字典
            - service_count: 框选的固定内容区域数量
            - coop_period_count: 框选的合作期限区域数量
            - money_count: 金额脱敏次数
            - text_box_count: 额外文本框选数量
            - unmatched_text_boxes: 未命中的文本列表
            - output_path: 输出文件路径
    """
    if langs is None:
        langs = ['ch_sim', 'en']

    # 标准化输入参数
    extra_text_boxes = [text.strip() for text in (extra_text_boxes or []) if text and text.strip()]

    # 计算实际执行的操作
    should_box_service = (box_service or force_box_service) and not disable_default_box_service
    should_box_coop_period = (not should_box_service) and box_coop_period_flag and not disable_default_box_coop_period
    should_blur_money = blur_money_flag and not disable_default_blur_money

    # 初始化结果字典
    result = {
        'service_count': 0,
        'coop_period_count': 0,
        'money_count': 0,
        'text_box_count': 0,
        'unmatched_text_boxes': [],
        'output_path': output_path
    }

    # 计算总步骤数
    current_input_path = image_path
    total_steps = (
        int(should_box_service or should_box_coop_period) +
        int(bool(extra_text_boxes)) +
        int(should_blur_money)
    )
    if total_steps == 0:
        total_steps = 1
    current_step = 0

    def _move_output_to_temp(source_path: str) -> str:
        temp_path = output_path + ".temp.jpg"
        import os
        import shutil

        if os.path.exists(temp_path):
            os.remove(temp_path)
        shutil.move(source_path, temp_path)
        return temp_path

    def _prepare_step_input() -> tuple[str, bool]:
        if current_input_path != output_path:
            return current_input_path, False
        return _move_output_to_temp(current_input_path), True

    def _finish_step(step_input_path: str, used_temp_input: bool) -> None:
        import os
        nonlocal current_input_path

        if used_temp_input and os.path.exists(step_input_path):
            os.remove(step_input_path)
        current_input_path = output_path

    # 步骤 1: 固定内容框选
    if should_box_service:
        current_step += 1
        print(f"[process_document] 步骤 {current_step}/{total_steps}: 框选固定内容...")
        step_input_path, used_temp_input = _prepare_step_input()
        result['service_count'] = box_service_content(
            step_input_path, output_path,
            langs=langs, verbose=verbose
        )
        _finish_step(step_input_path, used_temp_input)
    elif box_service and disable_default_box_service:
        print("[process_document] 已按覆盖规则跳过默认服务内容框选")

    # 步骤 2: 合作期限/日期框选
    if should_box_coop_period:
        current_step += 1
        print(f"[process_document] 步骤 {current_step}/{total_steps}: 框选合作期限...")
        step_input_path, used_temp_input = _prepare_step_input()
        result['coop_period_count'] = box_coop_period(
            step_input_path, output_path,
            langs=langs, verbose=verbose
        )
        _finish_step(step_input_path, used_temp_input)
    elif box_coop_period_flag and disable_default_box_coop_period:
        print("[process_document] 已按覆盖规则跳过默认合作期限框选")

    # 步骤 3: 额外文本框选
    if extra_text_boxes:
        current_step += 1
        print(f"[process_document] 步骤 {current_step}/{total_steps}: 框选指定文本...")
        step_input_path, used_temp_input = _prepare_step_input()
        text_result = box_text_targets(
            step_input_path,
            output_path,
            extra_text_boxes,
            langs=langs,
            verbose=verbose,
        )
        result['text_box_count'] = text_result['text_box_count']
        result['unmatched_text_boxes'] = text_result['unmatched_text_boxes']
        _finish_step(step_input_path, used_temp_input)

    # 步骤 4: 金额脱敏
    if should_blur_money:
        current_step += 1
        print(f"[process_document] 步骤 {current_step}/{total_steps}: 金额脱敏...")
        step_input_path, used_temp_input = _prepare_step_input()
        result['money_count'] = blur_money(
            step_input_path, output_path,
            langs=langs, blur_strength=blur_strength
        )
        _finish_step(step_input_path, used_temp_input)
    elif blur_money_flag and disable_default_blur_money:
        print("[process_document] 已按覆盖规则跳过金额脱敏")

    # 如果没有任何操作，直接复制原图
    if current_input_path == image_path and total_steps == 1 and not should_blur_money:
        import shutil
        shutil.copy(current_input_path, output_path)
        current_input_path = output_path
        print(f"[process_document] 跳过所有处理，图片已复制到: {output_path}")

    print(f"\n[process_document] 处理完成！")
    print(f"  - 框选服务内容: {result['service_count']} 个区域")
    print(f"  - 框选合作期限: {result['coop_period_count']} 个区域")
    print(f"  - 框选指定文本: {result['text_box_count']} 个区域")
    print(f"  - 未命中文本: {result['unmatched_text_boxes']}")
    print(f"  - 金额脱敏: {result['money_count']} 次")
    print(f"  - 输出文件: {output_path}")

    return result


# ─────────────────────────────────────────────
# 命令行入口
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="图片处理工具：识别/框选固定内容/金额脱敏（EasyOCR，无需 Tesseract）")
    parser.add_argument("image", help="输入图片路径")
    parser.add_argument("output", nargs="?", default=None, help="输出图片路径（find 操作可省略）")
    parser.add_argument("--text", "-t", help="要处理的文字内容")
    parser.add_argument("--op", choices=["box", "find", "money", "service", "process"], default="find",
                        help="操作类型：box=标注红框, find=仅识别, money=仅金额脱敏, service=框选固定服务内容, process=先框选后默认脱敏（默认 find）")
    parser.add_argument("--no-blur-money", action="store_true", help="process 模式下关闭金额脱敏，仅框选")
    parser.add_argument("--blur-strength", type=int, default=51, help="模糊强度（默认 51，仅用于 money）")
    parser.add_argument("--langs", nargs="+", default=["ch_sim", "en"],
                        help="OCR 语言列表（默认 ch_sim en）")
    parser.add_argument("--verbose", "-v", action="store_true", help="打印详细信息")

    args = parser.parse_args()

    if args.op == "process":
        # 组合处理模式：先框选固定内容，默认执行金额脱敏
        if args.output is None:
            parser.error("process 操作需要指定输出路径 output")
        process_document(args.image, args.output,
                        box_service=True,
                        blur_money_flag=not args.no_blur_money,
                        langs=args.langs,
                        blur_strength=args.blur_strength,
                        verbose=args.verbose)

    elif args.op == "money":
        if args.output is None:
            parser.error("money 操作需要指定输出路径 output")
        blur_money(args.image, args.output, langs=args.langs, blur_strength=args.blur_strength)

    elif args.op == "service":
        if args.output is None:
            parser.error("service 操作需要指定输出路径 output")
        box_service_content(args.image, args.output, langs=args.langs,
                           verbose=args.verbose)

    elif args.op == "find":
        if args.text:
            results = find_text_regions(args.image, args.text, langs=args.langs)
            if not results:
                print(f"未找到文字: '{args.text}'")
            for r in results:
                print(f"  文字: '{r['text']}' | 置信度: {r['confidence']:.2%} | "
                      f"位置: ({r['x']},{r['y']}) | 大小: {r['w']}x{r['h']} | "
                      f"区域: {r['box']}")
        elif args.region:
            info = find_region(args.image, tuple(args.region))
            print(f"  原始区域: {info['original']} | 处理区域: {info['box']}")
        else:
            parser.error("find 操作需要指定 --text 或 --region")

    elif args.output is None:
        parser.error(f"'{args.op}' 操作需要指定输出路径 output")

    elif args.text:
        if args.op == "box":
            box_text(args.image, args.text, args.output, langs=args.langs)
        else:
            parser.error(f"文字操作仅支持 box（标注），不支持 {args.op}")

    else:
        parser.error("请指定 --text")
