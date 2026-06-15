---
name: picture
description: Use this skill whenever the user wants to process images. This includes recognizing and locating specific text or regions in images, drawing red bounding boxes around specific text or regions to highlight them, applying Gaussian blur to specific coordinate regions, and automatically desensitizing monetary amounts (both Arabic numerals and Chinese uppercase amounts). If the user mentions an image file (.png, .jpg, .jpeg, .bmp, .tiff, .webp) and wants to find/highlight/desensitize something, use this skill.
license: Proprietary. LICENSE.txt has complete terms
---

# 图片处理指南 (Picture Processing Guide)

## 概述

本 skill 提供五大核心功能：
1. **文字与区域识别** — 使用 OCR 识别图片中的指定文字，并获取其坐标和边界框
2. **红色线框标注** — 用红色矩形框圈出指定文字或区域（用于高亮、标注）
3. **服务内容识别与标注** — 自动识别文档中的服务内容章节和副标题，用红框标注
4. **金额脱敏** — 自动识别并模糊图片中所有金额，**同时处理阿拉伯数字和中文大写两种形式**
5. **组合处理** — 先框选服务内容，再可选地进行金额脱敏（推荐使用）

**OCR 引擎**：使用 **EasyOCR**，纯 Python 实现，无需安装 Tesseract 外部工具。首次运行自动下载神经网络模型（约 100-300MB），之后离线可用。

**图像预处理增强**：所有 OCR 识别前自动进行对比度增强预处理，显著提高识别准确率：
- **CLAHE（对比度受限自适应直方图均衡化）**：增强局部对比度
- **降噪处理**：去除图像噪声
- **自适应调整**：根据图像质量自动优化
- 支持三种模式：`off`（关闭）、`light`（轻量增强，默认）、`strong`（强力增强）

**核心原则**：
- 处理固定内容时，统一按**先框选固定内容，后金额脱敏**的顺序执行
- **默认行为已改为”框选+脱敏”**：`process` 模式默认执行金额脱敏
- 如需仅框选不脱敏，使用 `--no-blur-money` 显式关闭
- 识别和标注区域精确等于 OCR 识别到的实际区域，不做任何扩展
- 金额脱敏自动处理，无需手动指定文字
- 如需对特定坐标区域模糊，可使用 `blur_region` 函数

---

## 安装依赖

```bash
pip install easyocr opencv-python numpy
```

仅需这一条命令，无需安装任何外部工具。首次调用 OCR 时会自动下载语言模型。

---

## EasyOCR 说明

EasyOCR 返回的识别结果格式为：

```python
# [(bbox, text, confidence), ...]
# bbox 为 4 个角点: [[x1,y1],[x2,y1],[x2,y2],[x1,y2]]
# text 为识别到的文字字符串
# confidence 为置信度 0.0~1.0
[
    ([[10, 20], [100, 20], [100, 40], [10, 40]], "姓名", 0.9873),
    ...
]
```

**常用语言代码**：
| 语言 | 代码 |
|------|------|
| 简体中文 | `ch_sim` |
| 繁体中文 | `ch_tra` |
| 英文 | `en` |
| 日文 | `ja` |
| 韩文 | `ko` |

**Reader 初始化（首次加载约 10-30 秒，之后缓存复用）**：
```python
import easyocr
reader = easyocr.Reader(['ch_sim', 'en'], gpu=False)  # 中英混合，CPU 模式
```

---

## 功能一：文字与区域识别

### 核心函数

```python
import cv2
import numpy as np
import easyocr

# 全局 Reader 缓存，避免重复加载模型
_reader_cache = {}

def _get_reader(langs: list) -> easyocr.Reader:
    key = tuple(sorted(langs))
    if key not in _reader_cache:
        print(f"[EasyOCR] 首次加载模型，语言: {list(langs)}（约需 10-30 秒）...")
        _reader_cache[key] = easyocr.Reader(list(langs), gpu=False)
    return _reader_cache[key]

def _clamp(x1, y1, x2, y2, w_img, h_img):
    return max(0, x1), max(0, y1), min(w_img, x2), min(h_img, y2)

def _bbox_to_xywh(bbox):
    """将 EasyOCR 的 4 角点坐标转为 (x, y, w, h)"""
    xs = [int(pt[0]) for pt in bbox]
    ys = [int(pt[1]) for pt in bbox]
    x, y = min(xs), min(ys)
    return x, y, max(xs) - x, max(ys) - y


def find_text_regions(image_path: str, target_text: str,
                      langs: list = None) -> list:
    """
    在图片中识别指定文字，返回所有匹配区域的边界框。

    Args:
        image_path:  图片路径
        target_text: 要查找的文字（支持部分匹配）
        langs:       OCR 语言列表，默认 ['ch_sim', 'en']

    Returns:
        list of dict:
            text        — 识别到的文字
            confidence  — 置信度 (0.0-1.0)
            x, y, w, h  — 边界框
            box         — 边界框 (x1, y1, x2, y2) 格式
    """
    if langs is None:
        langs = ['ch_sim', 'en']

    image = cv2.imread(image_path)
    h_img, w_img = image.shape[:2]

    reader = _get_reader(langs)
    ocr_results = reader.readtext(image_path)

    results = []
    for (bbox, text, confidence) in ocr_results:
        word = text.strip()
        if not word:
            continue
        if target_text.lower() in word.lower() or word.lower() in target_text.lower():
            x, y, w, h = _bbox_to_xywh(bbox)
            x1, y1, x2, y2 = _clamp(x, y, x + w, y + h, w_img, h_img)
            results.append({
                "text": word,
                "confidence": round(confidence, 4),
                "x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1,
                "box": (x1, y1, x2, y2),
            })
    return results


def find_region(image_path: str, region: tuple) -> dict:
    """
    根据用户指定的坐标区域，返回限制在图片边界内的处理区域（无需 OCR）。

    Args:
        image_path: 图片路径
        region:     区域，格式为 (x, y, w, h)

    Returns:
        dict: {"original": (x, y, w, h), "box": (x1, y1, x2, y2)}
    """
    image = cv2.imread(image_path)
    h_img, w_img = image.shape[:2]
    x, y, w, h = region
    x1, y1, x2, y2 = _clamp(x, y, x + w, y + h, w_img, h_img)
    return {"original": (x, y, w, h), "box": (x1, y1, x2, y2)}
```

### 使用示例

```python
# 识别图片中的所有"姓名"文字
regions = find_text_regions("document.png", "姓名")
for r in regions:
    print(f"找到: '{r['text']}' 置信度: {r['confidence']:.2%}")
    print(f"  位置: ({r['x']}, {r['y']})  大小: {r['w']}x{r['h']}")
    print(f"  区域: {r['box']}")

# 指定坐标区域（无需 OCR）
info = find_region("document.png", (100, 200, 300, 50))
print(f"原始区域: {info['original']}")
print(f"处理区域: {info['box']}")
```

---

## 功能二：红色线框标注

### 核心函数

```python
def box_text(image_path: str, target_text: str, output_path: str,
             langs: list = None,
             color: tuple = (0, 0, 255), thickness: int = 2) -> int:
    """
    用红色矩形框标注图片中所有匹配的指定文字区域。
    color 为 BGR 格式，默认红色 (0, 0, 255)。
    """
    image = cv2.imread(image_path)
    regions = find_text_regions(image_path, target_text, langs=langs)

    if not regions:
        print(f"未找到文字: '{target_text}'")
        return 0

    for r in regions:
        x1, y1, x2, y2 = r["box"]
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

    cv2.imwrite(output_path, image)
    return len(regions)


def box_region(image_path: str, region: tuple, output_path: str,
               color: tuple = (0, 0, 255), thickness: int = 2) -> str:
    """用红色矩形框标注指定坐标区域（无需 OCR）"""
    image = cv2.imread(image_path)
    h_img, w_img = image.shape[:2]
    x, y, w, h = region
    x1, y1, x2, y2 = _clamp(x, y, x + w, y + h, w_img, h_img)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    cv2.imwrite(output_path, image)
    return output_path
```

### 使用示例

```python
# 用红框标注所有"合格"文字
box_text("report.png", "合格", "report_marked.png")

# 标注指定坐标区域
box_region("document.png", (50, 100, 200, 40), "document_marked.png")

# 加粗线框
box_text("photo.jpg", "PASS", "photo_marked.jpg", thickness=3)
```

---

## 功能四：服务内容识别与标注

自动识别文档中的"采购内容"/"服务内容"章节，并按服务条目整体框选。默认在同一章节下合并为一个总框，避免 1.1、1.2、1.3、1.4 等条目之间出现重叠框。

### 识别规则

1. **章节标题识别**：优先查找"服务内容"等明确章节标题锚点
2. **编号条目识别**：识别标题下的 `1.x`、`1.x.x` 格式服务条目，OCR 轻微乱码时仍按编号序列容错处理
3. **总框优先**：当同一服务内容标题下存在多个 `1.x` 条目时，默认合并为一个总框，而不是分别画多个重叠框
4. **边界精修**：总框上边界应从 `1.1` 首行上方少量留白开始，不吞入标题下的引导文字；下边界应覆盖最后一个服务条目及其紧随说明行
5. **延续页支持**：对于没有章节标题的延续页，自动识别 `1.x` 格式的服务条目
6. **智能合并**：自动合并被 OCR 分开的条目内容和相邻说明行

### 核心函数

```python
def box_service_content(image_path: str, output_path: str,
                       keywords: list = None,
                       langs: list = None,
                       color: tuple = (0, 0, 255),
                       thickness: int = 2,
                       verbose: bool = False) -> int:
    """
    识别并框选文档中的服务内容章节和条目总区域

    规则补充：
        - 识别到“服务内容”标题后，优先按 `1.x` 编号条目序列处理
        - 同一标题下默认合并成一个总框，避免多段框重叠
        - 总框上边界从 `1.1` 首行上方少量留白开始
        - 总框下边界覆盖最后一个服务条目及其紧随说明行
        image_path:  输入图片路径
        output_path: 输出图片路径
        keywords:    服务内容关键词列表（可选）
        langs:       OCR 语言列表，默认 ['ch_sim', 'en']
        color:       线框颜色，BGR 格式（默认红色）
        thickness:   线框粗细（默认 2px）
        verbose:     是否打印详细信息

    Returns:
        int: 标注的区域数量
    """
```

### 使用示例

```python
# 识别并框选服务内容
box_service_content("document.jpg", "document_marked.jpg", verbose=True)
```

---

## 功能五：组合处理（推荐）

**处理顺序**：先框选固定内容，再默认进行金额脱敏。

**使用规则**：
- **默认行为**：`process` 模式默认执行”框选+脱敏”
- 如需仅框选不脱敏，使用 `--no-blur-money` 显式关闭
- 可分别输出”仅框选版本”和”框选+脱敏版本”

### 核心函数

```python
def process_document(image_path: str, output_path: str,
                    box_service: bool = True,
                    blur_money_flag: bool = True,
                    langs: list = None,
                    blur_strength: int = 51,
                    verbose: bool = False) -> dict:
    “””
    文档处理组合功能：先框选服务内容，再默认进行金额脱敏

    Args:
        image_path:       输入图片路径
        output_path:      输出图片路径
        box_service:      是否框选服务内容（默认 True）
        blur_money_flag:  是否进行金额脱敏（默认 True）
        langs:            OCR 语言列表，默认 ['ch_sim', 'en']
        blur_strength:    金额脱敏的模糊强度（默认 51）
        verbose:          是否打印详细信息

    Returns:
        dict: 包含处理结果的字典
            - service_count: 框选的服务内容区域数量
            - money_count: 金额脱敏次数
            - output_path: 输出文件路径
    “””
```

### 使用示例

```python
# 默认：框选服务内容 + 金额脱敏
process_document(“page_18.jpg”, “page_18_full.jpg”, verbose=True)

# 只框选服务内容，不脱敏
process_document(“page_18.jpg”, “page_18_marked.jpg”,
                box_service=True, blur_money_flag=False, verbose=True)

# 只进行金额脱敏，不框选
process_document(“invoice.jpg”, “invoice_blurred.jpg”,
                box_service=False, blur_money_flag=True)
```

---

## 功能三：金额脱敏

自动识别图片中所有金额并模糊，**无需手动指定文字**，阿拉伯数字和中文大写同时处理。

### 四路识别策略

| 策略 | 匹配内容 | 示例 |
|------|---------|------|
| ① 阿拉伯数字金额 | 5位以上整数 / 4位以上带小数（排除年份） | `2150000`、`121698.11` |
| ② 连续大写金额字符 | 2个以上连续的零壹贰…万元角分整 | `壹拾贰万壹仟陆佰玖拾捌元` |
| ③ 人民币后缀内容 | "人民币"之后到 `)；;` 或行尾 | `人民币贰佰壹拾伍万元整` |
| ④ 高占比兜底 | 块内金额字符占比≥60%，或短块(≤5字)占比≥40% | OCR 乱码块如 `壹值零娑伍` |

策略④专门处理 OCR 识别不准时产生乱码但仍含有大量金额字符的文字块。

### 核心函数

```python
import re

_MONEY_SET   = set('零壹贰叁肆伍陆柒捌玖拾百佰仟万亿元角分整五')
_CN_MONEY_RE = re.compile(r'[零壹贰叁肆伍陆柒捌玖拾百佰仟万亿元角分整五]{2,}')
_RENMINBI_RE = re.compile(r'人民币(.+?)(?=[)）；;]|$)')
_ARABIC_RE   = re.compile(r'\d{5,}(?:\.\d+)?|\d{4,}\.\d+')
_YEAR_RE     = re.compile(r'^(19|20)\d{2}$')


def _blur_subspan(image, bx, by, bw, bh, text, start, end, k, w_img, h_img):
    """对文字块内 [start:end] 字符范围对应的像素子区域应用高斯模糊。"""
    n = len(text)
    if n == 0 or end <= start:
        return
    cw = bw / n
    sx = int(bx + start * cw)
    sw = int((end - start) * cw)
    x1, y1, x2, y2 = _clamp(sx, by, sx + sw, by + bh, w_img, h_img)
    if x2 > x1 and y2 > y1:
        image[y1:y2, x1:x2] = cv2.GaussianBlur(image[y1:y2, x1:x2], (k, k), 0)


def _get_money_char_span(text):
    indices = [i for i, c in enumerate(text) if c in _MONEY_SET]
    if not indices:
        return None
    return indices[0], indices[-1] + 1


def blur_money(image_path: str, output_path: str,
               langs: list = None, blur_strength: int = 51) -> int:
    """
    自动识别并模糊图片中所有金额（阿拉伯数字 + 中文大写同时处理）。

    Args:
        image_path:    输入图片路径
        output_path:   输出图片路径
        langs:         OCR 语言列表，默认 ['ch_sim', 'en']
        blur_strength: 高斯模糊核大小（默认 51）

    Returns:
        int: 执行模糊操作的次数
    """
    if langs is None:
        langs = ['ch_sim', 'en']

    image = _load_image(image_path)
    h_img, w_img = image.shape[:2]
    k = _odd(blur_strength)

    reader = _get_reader(langs)
    ocr_results = reader.readtext(image_path)
    count = 0

    for (bbox, text, _conf) in ocr_results:
        x, y, w, h = _bbox_to_xywh(bbox)
        x1c, y1c, x2c, y2c = _clamp(x, y, x + w, y + h, w_img, h_img)
        bx, by, bw, bh = x1c, y1c, x2c - x1c, y2c - y1c

        # ① 阿拉伯数字
        for m in _ARABIC_RE.finditer(text):
            if _YEAR_RE.match(m.group()):
                continue
            _blur_subspan(image, bx, by, bw, bh, text, m.start(), m.end(), k, w_img, h_img)
            count += 1

        # ② 连续大写金额字符
        for m in _CN_MONEY_RE.finditer(text):
            _blur_subspan(image, bx, by, bw, bh, text, m.start(), m.end(), k, w_img, h_img)
            count += 1

        # ③ 人民币后缀
        for m in _RENMINBI_RE.finditer(text):
            s, e = m.start(1), m.end(1)
            if e > s:
                _blur_subspan(image, bx, by, bw, bh, text, s, e, k, w_img, h_img)
                count += 1

        # ④ 高占比兜底
        span = _get_money_char_span(text)
        if span:
            s, e = span
            meaningful = [c for c in text if c.strip()]
            ratio = sum(1 for c in meaningful if c in _MONEY_SET) / max(len(meaningful), 1)
            if (len(text) <= 5 and ratio >= 0.4) or ratio >= 0.6:
                _blur_subspan(image, bx, by, bw, bh, text, s, e, k, w_img, h_img)
                count += 1

    cv2.imwrite(output_path, image)
    print(f"[blur_money] 金额脱敏完成，共执行 {count} 次模糊，保存至: {output_path}")
    return count
```

### 使用示例

```python
# 一键处理图片中所有金额（阿拉伯数字 + 中文大写）
blur_money("contract.png", "contract_desensitized.png")

# 调整模糊强度
blur_money("invoice.jpg", "invoice_blurred.jpg", blur_strength=75)
```

---

## 命令行使用

```bash
# 仅识别（打印坐标）
python picture_processor.py image.png --text "姓名" --op find

# 红框标注指定文字
python picture_processor.py image.png output.png --text "合格" --op box

# 框选服务内容
python picture_processor.py document.jpg output.jpg --op service --verbose

# 一键金额脱敏（阿拉伯数字 + 中文大写同时处理）
python picture_processor.py contract.png contract_out.png --op money

# 组合处理：默认框选+脱敏
python picture_processor.py page_18.jpg page_18_full.jpg --op process --verbose

# 组合处理：仅框选不脱敏
python picture_processor.py page_18.jpg page_18_marked.jpg --op process --no-blur-money --verbose

# 指定纯中文识别
python picture_processor.py document.png output.png --text "金额" --op box --langs ch_sim

# 调整模糊强度
python picture_processor.py invoice.png invoice_out.png --op money --blur-strength 75
```

---

## 参数说明速查

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `langs` | `['ch_sim', 'en']` | OCR 语言列表（中英混合） |
| `blur_strength` | `51` | 高斯模糊核大小（越大越模糊，自动修正为奇数） |
| `color` | `(0,0,255)` | 线框颜色（BGR 格式，红色） |
| `thickness` | `2` | 线框粗细（像素） |

## 注意事项

- **首次运行**：EasyOCR 会自动下载模型文件（约 100-300MB），存储在 `~/.EasyOCR/model/` 目录，之后离线可用。
- **处理区域**：精确等于 OCR 识别到的实际区域，不做任何扩展。
- **默认脱敏**：`process` 模式默认执行金额脱敏，如需仅框选使用 `--no-blur-money`。
- **推荐流程**：优先使用 `process_document()` 或 `--op process`，按”先框选固定内容，再默认脱敏”的顺序处理。
- **Reader 复用**：代码内置了 `_reader_cache` 缓存，同一进程内多次调用不会重复加载模型。
- **输出格式**：支持 `.png`、`.jpg`、`.bmp`、`.tiff` 等 OpenCV 支持的所有格式。
