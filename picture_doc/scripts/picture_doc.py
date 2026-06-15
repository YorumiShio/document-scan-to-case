#!/usr/bin/env python3
"""picture_doc: 先处理图片，再汇总生成 Word。"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Iterable

import cv2
from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_ROOT = SCRIPT_DIR.parent
REPO_ROOT = SKILL_ROOT.parent
PICTURE_SCRIPTS_DIR = REPO_ROOT / "picture" / "scripts"
if str(PICTURE_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(PICTURE_SCRIPTS_DIR))

from picture_processor import (  # type: ignore  # noqa: E402
    _bbox_to_xywh,
    _get_reader,
    _load_image,
    process_document,
)

DEFAULT_PATTERNS = ["*.jpg", "*.jpeg", "*.png"]
SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
DEFAULT_LANGS = ["ch_sim", "en"]
DEFAULT_IMAGE_WIDTH = 520
PAGE_WIDTH_INCHES = 8.5
PAGE_HEIGHT_INCHES = 11.0
PAGE_MARGIN_INCHES = 1.0
CONTENT_WIDTH_INCHES = PAGE_WIDTH_INCHES - PAGE_MARGIN_INCHES * 2


def _chunked(items: list, chunk_size: int):
    """将列表按指定大小切分成批次迭代器。"""
    for i in range(0, len(items), chunk_size):
        yield items[i:i + chunk_size]


def _normalize_input_paths(input_paths: str | Path | Iterable[str | Path], patterns: list[str]) -> list[Path]:
    if isinstance(input_paths, (str, Path)):
        candidates = [Path(input_paths)]
    else:
        candidates = [Path(item) for item in input_paths]

    resolved: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        candidate = candidate.expanduser().resolve()
        if candidate.is_dir():
            # 每个目录内部已排序，保持目录间的传入顺序
            for path in _collect_images_from_directory(candidate, patterns):
                if path not in seen:
                    seen.add(path)
                    resolved.append(path)
        elif candidate.is_file():
            if candidate.suffix.lower() not in SUPPORTED_SUFFIXES:
                raise ValueError(f"不支持的图片格式: {candidate}")
            rp = candidate.resolve()
            if rp not in seen:
                seen.add(rp)
                resolved.append(rp)
        else:
            raise FileNotFoundError(f"输入路径不存在: {candidate}")

    if not resolved:
        raise ValueError("未找到可处理的图片文件")
    return resolved


def _collect_images_from_directory(directory: Path, patterns: list[str], recursive: bool = True) -> list[Path]:
    found: list[Path] = []
    for pattern in patterns:
        glob_pattern = f"**/{pattern}" if recursive else pattern
        found.extend(path for path in directory.glob(glob_pattern) if path.is_file())
        upper_pattern = _uppercase_pattern(pattern)
        if upper_pattern != pattern:
            glob_pattern_upper = f"**/{upper_pattern}" if recursive else upper_pattern
            found.extend(path for path in directory.glob(glob_pattern_upper) if path.is_file())
    return sorted({path.resolve() for path in found}, key=lambda path: str(path).lower())


def _uppercase_pattern(pattern: str) -> str:
    parts = pattern.rsplit(".", 1)
    if len(parts) != 2:
        return pattern
    return f"{parts[0]}.{parts[1].upper()}"


def _read_image_dimensions(image_path: Path) -> tuple[int, int]:
    image = _load_image(str(image_path))
    height, width = image.shape[:2]
    return width, height


def _safe_temp_image_name(index: int) -> str:
    return f"page_{index:03d}.jpg"


def _scale_dimensions(width: int, height: int, max_width: int) -> tuple[int, int]:
    if width <= max_width:
        return width, height
    ratio = max_width / float(width)
    return int(round(width * ratio)), int(round(height * ratio))


def _normalize_title_text(text: str) -> str:
    text = re.sub(r"\s+", "", text or "")
    text = text.strip("-_—:：.。[]()（）")
    return text


def _merge_title_candidates(candidates: list[dict]) -> list[dict]:
    merged: list[dict] = []
    for candidate in sorted(candidates, key=lambda item: (item["y"], item["x"])):
        if not merged:
            merged.append(candidate.copy())
            continue

        previous = merged[-1]
        same_row = abs(candidate["cy"] - previous["cy"]) <= max(previous["h"], candidate["h"]) * 0.6
        close_x = candidate["x"] <= previous["x"] + previous["w"] + max(previous["h"], candidate["h"]) * 2
        if same_row and close_x:
            previous["text"] += candidate["text"]
            x1 = min(previous["x"], candidate["x"])
            y1 = min(previous["y"], candidate["y"])
            x2 = max(previous["x"] + previous["w"], candidate["x"] + candidate["w"])
            y2 = max(previous["y"] + previous["h"], candidate["y"] + candidate["h"])
            previous["x"] = x1
            previous["y"] = y1
            previous["w"] = x2 - x1
            previous["h"] = y2 - y1
            previous["cy"] = previous["y"] + previous["h"] / 2
            previous["confidence"] = max(previous["confidence"], candidate["confidence"])
        else:
            merged.append(candidate.copy())
    return merged


def _extract_document_title(image_path: Path, langs: list[str]) -> str:
    image = _load_image(str(image_path))
    height, _width = image.shape[:2]
    reader = _get_reader(langs)
    ocr_results = reader.readtext(image)

    top_limit = height * 0.4
    raw_candidates: list[dict] = []
    for bbox, text, confidence in ocr_results:
        normalized = _normalize_title_text(text)
        if not normalized:
            continue
        x, y, w, h = _bbox_to_xywh(bbox)
        if y > top_limit:
            continue
        if len(normalized) > 40:
            continue
        if confidence < 0.2:
            continue
        raw_candidates.append(
            {
                "text": normalized,
                "confidence": float(confidence),
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "cy": y + h / 2,
            }
        )

    merged_candidates = _merge_title_candidates(raw_candidates)
    if not merged_candidates:
        return image_path.stem

    ranked = sorted(
        merged_candidates,
        key=lambda item: (item["h"], item["w"] * item["h"], item["confidence"], -item["y"]),
        reverse=True,
    )
    best = ranked[0]
    return best["text"] or image_path.stem


def _build_page_title(original_path: Path, detected_title: str) -> str:
    return detected_title or original_path.stem


def _extract_source_page(image_path: Path) -> int | None:
    match = re.search(r'page_(\d+)', image_path.stem, re.IGNORECASE)
    if not match:
        return None
    return int(match.group(1))


def _extract_source_pdf_name(image_path: Path) -> str:
    # 如果父目录名是 raw / processed 等处理层级目录，取上一级作为 PDF 名称
    parent_name = image_path.parent.name
    if parent_name.lower() in ('raw', 'processed'):
        return image_path.parent.parent.name
    return parent_name


def _normalize_page_override(raw_page: dict, index: int) -> dict:
    if not isinstance(raw_page, dict):
        raise ValueError(f"overrides.pages[{index}] 必须是对象")

    text_boxes = raw_page.get("text_boxes") or []
    if not isinstance(text_boxes, list):
        raise ValueError(f"overrides.pages[{index}].text_boxes 必须是数组")

    normalized_text_boxes = []
    for text_index, text in enumerate(text_boxes):
        if not isinstance(text, str):
            raise ValueError(f"overrides.pages[{index}].text_boxes[{text_index}] 必须是字符串")
        normalized_text = text.strip()
        if normalized_text:
            normalized_text_boxes.append(normalized_text)

    page_index = raw_page.get("page_index")
    if page_index is not None:
        try:
            page_index = int(page_index)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"overrides.pages[{index}].page_index 必须是整数") from exc

    source_page = raw_page.get("source_page")
    if source_page is not None:
        try:
            source_page = int(source_page)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"overrides.pages[{index}].source_page 必须是整数") from exc

    image_name = raw_page.get("image_name")
    if image_name is not None and not isinstance(image_name, str):
        raise ValueError(f"overrides.pages[{index}].image_name 必须是字符串")

    normalized_image_name = image_name.strip() if isinstance(image_name, str) else None

    if normalized_image_name is None and page_index is None and source_page is None:
        raise ValueError(f"overrides.pages[{index}] 至少需要 image_name、page_index、source_page 之一")

    return {
        "image_name": normalized_image_name or None,
        "page_index": page_index,
        "source_page": source_page,
        "force_box_service": bool(raw_page.get("force_box_service", False)),
        "disable_default_box_service": bool(raw_page.get("disable_default_box_service", False)),
        "disable_default_box_coop_period": bool(raw_page.get("disable_default_box_coop_period", False)),
        "disable_default_blur_money": bool(raw_page.get("disable_default_blur_money", False)),
        "text_boxes": normalized_text_boxes,
    }


def _load_runtime_overrides(overrides_file: str | Path | None = None, overrides_json: str | None = None) -> dict | None:
    if overrides_file and overrides_json:
        raise ValueError("--overrides-file 与 --overrides-json 只能二选一")
    if not overrides_file and not overrides_json:
        return None

    if overrides_file:
        override_path = Path(overrides_file).expanduser().resolve()
        payload = json.loads(override_path.read_text(encoding="utf-8"))
    else:
        payload = json.loads(overrides_json)

    if not isinstance(payload, dict):
        raise ValueError("override 配置必须是 JSON 对象")

    pages = payload.get("pages") or []
    if not isinstance(pages, list):
        raise ValueError("override 配置中的 pages 必须是数组")

    return {
        "pages": [_normalize_page_override(page, index) for index, page in enumerate(pages)]
    }


def _resolve_page_override(image_path: Path, page_index: int, overrides: dict | None) -> dict | None:
    if not overrides:
        return None

    source_page = _extract_source_page(image_path)
    for page_override in overrides.get("pages", []):
        image_name = page_override.get("image_name")
        if image_name and image_name != image_path.name:
            continue

        override_page_index = page_override.get("page_index")
        if override_page_index is not None and override_page_index != page_index:
            continue

        override_source_page = page_override.get("source_page")
        if override_source_page is not None and override_source_page != source_page:
            continue

        return page_override

    return None


def _build_mode_label(blur_money: bool) -> str:
    return "框选+金额脱敏" if blur_money else "仅框选"


def _set_run_font(run, font_name: str, size_pt: float, bold: bool = False) -> None:
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    run.font.size = Pt(size_pt)
    run.bold = bold


def _circled_index(index: int) -> str:
    circled_numbers = [
        "①",
        "②",
        "③",
        "④",
        "⑤",
        "⑥",
        "⑦",
        "⑧",
        "⑨",
        "⑩",
        "⑪",
        "⑫",
        "⑬",
        "⑭",
        "⑮",
        "⑯",
        "⑰",
        "⑱",
        "⑲",
        "⑳",
    ]
    if 1 <= index <= len(circled_numbers):
        return circled_numbers[index - 1]
    return f"({index})"


def _build_cover_page(document: Document, page_entries: list[dict]) -> None:
    for page in page_entries:
        _add_heading4_title(document, f"{_circled_index(page['index'])} {page['page_title']}")


def _px_to_inches(width_px: int) -> float:
    return max(1.0, min(CONTENT_WIDTH_INCHES, width_px / 96.0))


def _add_heading4_title(document: Document, text: str) -> None:
    heading = document.add_heading(level=4)
    heading.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = heading.add_run(text)
    _set_run_font(run, "宋体", 12)


def _build_python_docx(page_entries: list[dict], output_docx: Path) -> None:
    document = Document()
    section = document.sections[0]
    section.page_width = Inches(PAGE_WIDTH_INCHES)
    section.page_height = Inches(PAGE_HEIGHT_INCHES)
    section.left_margin = Inches(PAGE_MARGIN_INCHES)
    section.right_margin = Inches(PAGE_MARGIN_INCHES)
    section.top_margin = Inches(PAGE_MARGIN_INCHES)
    section.bottom_margin = Inches(PAGE_MARGIN_INCHES)

    for index, page in enumerate(page_entries):
        if index > 0:
            section = document.add_section(WD_SECTION_START.NEW_PAGE)
            section.page_width = Inches(PAGE_WIDTH_INCHES)
            section.page_height = Inches(PAGE_HEIGHT_INCHES)
            section.left_margin = Inches(PAGE_MARGIN_INCHES)
            section.right_margin = Inches(PAGE_MARGIN_INCHES)
            section.top_margin = Inches(PAGE_MARGIN_INCHES)
            section.bottom_margin = Inches(PAGE_MARGIN_INCHES)

        if page.get("is_pdf_first_page"):
            _add_heading4_title(document, f"{_circled_index(page['pdf_index'])} {page['page_title']}")

        image_paragraph = document.add_paragraph()
        image_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        image_run = image_paragraph.add_run()
        image_run.add_picture(str(page["image_path"]), width=Inches(_px_to_inches(page["image_width"])))

    document.save(str(output_docx))


def _display_path(path: Path) -> str:
    return str(path).encode(sys.stdout.encoding or "utf-8", errors="backslashreplace").decode(
        sys.stdout.encoding or "utf-8"
    )


def build_picture_doc(
    input_paths: str | Path | Iterable[str | Path],
    output_docx: str | Path,
    blur_money: bool = True,
    title: str | None = None,
    subtitle: str | None = None,
    image_width: int | None = None,
    include_summary: bool = True,
    langs: list[str] | None = None,
    verbose: bool = False,
    patterns: list[str] | None = None,
    runtime_overrides: dict | None = None,
    skip_processing: bool = False,
) -> dict:
    output_docx = Path(output_docx).expanduser().resolve()
    output_docx.parent.mkdir(parents=True, exist_ok=True)

    langs = langs or DEFAULT_LANGS
    patterns = patterns or DEFAULT_PATTERNS
    image_width = image_width or DEFAULT_IMAGE_WIDTH

    input_images = _normalize_input_paths(input_paths, patterns)
    mode_label = _build_mode_label(blur_money)

    page_entries: list[dict] = []
    pdf_indexes: dict[str, int] = {}
    _seen_pdf_indexes: set[int] = set()
    with tempfile.TemporaryDirectory(prefix="picture_doc_assets_") as temp_dir:
        temp_root = Path(temp_dir)

        print(f"[picture_doc] 共 {len(input_images)} 张图片，按每批最多 2 张处理")
        for batch_index, batch in enumerate(_chunked(input_images, 2), start=1):
            batch_indices = list(range(len(page_entries) + 1, len(page_entries) + len(batch) + 1))
            print(
                f"[picture_doc] 处理批次 {batch_index}: "
                f"图片 {', '.join(str(idx) for idx in batch_indices)}"
            )
            for image_path in batch:
                index = len(page_entries) + 1
                output_image_path = temp_root / _safe_temp_image_name(index)
                if verbose:
                    print(f"[picture_doc] 处理第 {index} 张: {_display_path(image_path)}")

                # 根据文件名标签判断页面类型
                page_labels = {
                    'is_home': "首页" in image_path.name,
                    'is_service': "服务业务" in image_path.name,
                    'is_amount': "金额" in image_path.name,
                    'is_validity': "有效期" in image_path.name,
                    'is_signature': "签字盖章" in image_path.name,
                }

                # 处理路由规则：
                # - 首页/服务业务/金额 → 固定内容框选（box_service_content）
                # - 有效期 → 日期框选（box_coop_period）
                # - 签字盖章 → 仅脱敏，不框选
                should_box_service = page_labels['is_home'] or page_labels['is_service'] or page_labels['is_amount']
                should_box_coop_period = page_labels['is_validity']

                source_page = _extract_source_page(image_path)
                source_pdf_name = _extract_source_pdf_name(image_path)
                pdf_index = pdf_indexes.setdefault(source_pdf_name, len(pdf_indexes) + 1)
                detected_title = _extract_document_title(image_path, langs)
                page_title = _build_page_title(image_path, detected_title)
                page_override = _resolve_page_override(
                    image_path=image_path,
                    page_index=index,
                    overrides=runtime_overrides,
                )

                if verbose and page_override:
                    print(f"[picture_doc] 第 {index} 张应用 override: {page_override}")

                if skip_processing:
                    # 图片已经处理过，直接复制到临时目录
                    import shutil
                    shutil.copy(str(image_path), str(output_image_path))
                    result = {
                        "service_count": 1,  # 标记为有内容，避免被过滤
                        "coop_period_count": 0,
                        "text_box_count": 0,
                        "money_count": 0,
                        "unmatched_text_boxes": [],
                    }
                else:
                    result = process_document(
                        str(image_path),
                        str(output_image_path),
                        box_service=should_box_service,
                        box_coop_period_flag=should_box_coop_period,
                        blur_money_flag=blur_money,
                        langs=langs,
                        verbose=verbose,
                        extra_text_boxes=(page_override or {}).get("text_boxes"),
                        force_box_service=(page_override or {}).get("force_box_service", False),
                        disable_default_box_service=(page_override or {}).get("disable_default_box_service", False),
                        disable_default_box_coop_period=(page_override or {}).get("disable_default_box_coop_period", False),
                        disable_default_blur_money=(page_override or {}).get("disable_default_blur_money", False),
                    )

                    # 过滤掉没有任何处理内容的页面（如空白签字盖章页）
                    has_content = (
                        result.get("service_count", 0) > 0 or
                        result.get("coop_period_count", 0) > 0 or
                        result.get("text_box_count", 0) > 0 or
                        result.get("money_count", 0) > 0
                    )

                    if not has_content:
                        if verbose:
                            print(f"[picture_doc] 第 {index} 张无框选无识别，跳过")
                        continue

                original_width, original_height = _read_image_dimensions(output_image_path)
                scaled_width, scaled_height = _scale_dimensions(original_width, original_height, image_width)

                page_entries.append(
                    {
                        "index": index,
                        "pdf_index": pdf_index,
                        "original_name": image_path.name,
                        "page_title": page_title,
                        "source_page": source_page,
                        "source_pdf_name": source_pdf_name,
                        "is_pdf_first_page": pdf_index not in _seen_pdf_indexes,
                        "image_path": str(output_image_path),
                        "image_width": scaled_width,
                        "image_height": scaled_height,
                        "mode_label": mode_label,
                        "service_count": result.get("service_count", 0),
                        "money_count": result.get("money_count", 0),
                        "coop_period_count": result.get("coop_period_count", 0),
                        "text_box_count": result.get("text_box_count", 0),
                        "unmatched_text_boxes": result.get("unmatched_text_boxes", []),
                    }
                )
                _seen_pdf_indexes.add(pdf_index)

        _build_python_docx(page_entries=page_entries, output_docx=output_docx)

    return {
        "output_docx": str(output_docx),
        "image_count": len(page_entries),
        "mode_label": mode_label,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="批量处理图片并生成 Word 文档")
    parser.add_argument("input", help="输入图片路径或目录")
    parser.add_argument("output", help="输出 .docx 路径")
    parser.add_argument("--no-blur-money", action="store_true", help="关闭金额脱敏，仅框选")
    parser.add_argument("--title", help="文档标题")
    parser.add_argument("--subtitle", help="副标题/批次说明")
    parser.add_argument("--pattern", nargs="+", default=DEFAULT_PATTERNS, help="目录输入时的图片匹配模式")
    parser.add_argument("--langs", nargs="+", default=DEFAULT_LANGS, help="OCR 语言列表")
    parser.add_argument("--image-width", type=int, default=DEFAULT_IMAGE_WIDTH, help="插入 Word 的图片宽度")
    parser.add_argument("--no-summary", action="store_true", help="不在首页输出处理摘要")
    parser.add_argument("--overrides-file", help="本次运行的 override JSON 文件路径")
    parser.add_argument("--overrides-json", help="本次运行的 override JSON 字符串")
    parser.add_argument("--verbose", action="store_true", help="打印详细日志")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    runtime_overrides = _load_runtime_overrides(
        overrides_file=args.overrides_file,
        overrides_json=args.overrides_json,
    )
    result = build_picture_doc(
        input_paths=args.input,
        output_docx=args.output,
        blur_money=not args.no_blur_money,
        title=args.title,
        subtitle=args.subtitle,
        image_width=args.image_width,
        include_summary=not args.no_summary,
        langs=args.langs,
        verbose=args.verbose,
        patterns=args.pattern,
        runtime_overrides=runtime_overrides,
    )
    print(
        f"[picture_doc] 文档生成完成: {result['output_docx']} | "
        f"图片数: {result['image_count']} | 处理方式: {result['mode_label']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
