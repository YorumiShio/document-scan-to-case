---
name: env_setup
description: 用于配置 pre_document、picture 和 picture_doc 这三个 skills 所需的 Python 环境和依赖包。自动检测系统环境，安装必要的 Python 包（easyocr、opencv-python、pdfplumber、pdf2image、pandas、openpyxl、python-docx），并提供 poppler 安装指引（Windows 系统需要）。支持环境检测、依赖安装和验证测试。
license: Proprietary. LICENSE.txt has complete terms
---

# 环境配置指南 (Environment Setup Guide)

## 概述

本 skill 用于一键配置 `pre_document`、`picture` 和 `picture_doc` 三个 skills 所需的完整 Python 环境。

**支持的功能：**
1. **环境检测** — 检查 Python 版本、已安装的包和系统依赖
2. **依赖安装** — 自动安装所有必需的 Python 包
3. **验证测试** — 验证安装是否成功，测试核心功能
4. **Poppler 指引** — 提供 Windows 系统 poppler 安装指引

**涉及的 Python 包：**
- `easyocr` — OCR 文字识别（picture、picture_doc、pre_document）
- `opencv-python` — 图像处理（picture、picture_doc）
- `numpy` — 数值计算（picture、picture_doc、pre_document）
- `pdfplumber` — PDF 文本提取（pre_document）
- `pdf2image` — PDF 转图片（pre_document）
- `pandas` — Excel 数据处理（pre_document 批处理模式）
- `openpyxl` — Excel 文件读写（pre_document 批处理模式）
- `python-docx` — Word 文档生成（picture_doc）

**系统依赖：**
- **poppler**（Windows 需手动安装）— pdf2image 依赖，用于 PDF 渲染

---

## 快速开始

### 一键安装所有依赖

```bash
python env_setup/scripts/env_setup.py --install
```

### 检查当前环境

```bash
python env_setup/scripts/env_setup.py --check
```

### 验证安装

```bash
python env_setup/scripts/env_setup.py --verify
```

### 完整流程（推荐）

```bash
# 1. 检查环境
python env_setup/scripts/env_setup.py --check

# 2. 安装依赖
python env_setup/scripts/env_setup.py --install

# 3. 验证安装
python env_setup/scripts/env_setup.py --verify
```

---

## 命令行参数

| 参数 | 说明 |
|------|------|
| `--check` | 检查当前环境状态（Python 版本、已安装包） |
| `--install` | 安装所有必需的 Python 包 |
| `--verify` | 验证安装是否成功，测试核心功能 |
| `--install-basic` | 仅安装基础包（不含 pandas、openpyxl） |
| `--install-full` | 安装完整包（包含 Excel 批处理支持） |
| `--poppler-guide` | 显示 poppler 安装指引（Windows） |
| `--verbose` | 显示详细输出 |

---

## 详细说明

### 环境检测 (`--check`)

检查以下内容：
- Python 版本（推荐 3.8+）
- pip 版本
- 已安装的相关包及版本
- 系统平台信息
- poppler 是否可用（Windows）

**示例输出：**
```
[env_setup] 环境检测
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Python 版本: 3.11.5
pip 版本: 23.2.1
系统平台: Windows-10-10.0.26100-SP0

已安装的包:
  ✓ easyocr         1.7.0
  ✓ opencv-python   4.8.1.78
  ✓ numpy           1.24.3
  ✓ pdfplumber      0.10.3
  ✓ pdf2image       1.16.3
  ✓ pandas          2.1.1
  ✓ openpyxl        3.1.2
  ✓ python-docx     1.1.0

系统依赖:
  ✗ poppler 未检测到（Windows 需手动安装）
    运行 --poppler-guide 查看安装指引
```

### 依赖安装 (`--install`)

自动安装所有必需的 Python 包。

**安装模式：**
- `--install` 或 `--install-full`：安装完整包（包含 Excel 批处理支持）
- `--install-basic`：仅安装基础包（不含 pandas、openpyxl）

**安装过程：**
1. 检查 pip 是否可用
2. 升级 pip 到最新版本（可选）
3. 按顺序安装各个包
4. 显示安装结果

**注意事项：**
- 首次安装 EasyOCR 时，运行时会自动下载语言模型（约 100-300MB）
- 安装过程可能需要几分钟，取决于网络速度
- 如果安装失败，会显示错误信息和建议

### 验证测试 (`--verify`)

验证安装是否成功，测试核心功能。

**测试项目：**
1. **导入测试** — 测试所有包是否可以正常导入
2. **EasyOCR 测试** — 测试 OCR 引擎初始化（首次会下载模型）
3. **OpenCV 测试** — 测试图像处理功能
4. **PDF 处理测试** — 测试 pdfplumber 和 pdf2image
5. **Excel 处理测试** — 测试 pandas 和 openpyxl
6. **Word 生成测试** — 测试 python-docx

**示例输出：**
```
[env_setup] 验证安装
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✓ 导入测试通过
✓ EasyOCR 初始化成功
✓ OpenCV 功能正常
✓ PDF 处理功能正常
✓ Excel 处理功能正常
✓ Word 生成功能正常

所有测试通过！环境配置成功。
```

### Poppler 安装指引 (`--poppler-guide`)

显示 Windows 系统 poppler 安装指引。

**Windows 安装步骤：**
1. 下载 poppler for Windows
2. 解压到本地目录（如 `C:\poppler`）
3. 将 `bin` 目录添加到系统 PATH
4. 重启终端验证

---

## Python 接口

```python
from env_setup import (
    check_environment,
    install_dependencies,
    verify_installation,
)

# 检查环境
status = check_environment()
print(f"Python 版本: {status['python_version']}")
print(f"缺失的包: {status['missing_packages']}")

# 安装依赖
result = install_dependencies(full=True, verbose=True)
if result['success']:
    print("安装成功")
else:
    print(f"安装失败: {result['errors']}")

# 验证安装
tests = verify_installation()
if all(t['passed'] for t in tests):
    print("所有测试通过")
else:
    failed = [t['name'] for t in tests if not t['passed']]
    print(f"失败的测试: {failed}")
```

---

## 常见问题

### Q: 安装 EasyOCR 时报错？

**A:** EasyOCR 依赖 PyTorch，可能需要先安装 PyTorch：

```bash
# CPU 版本（推荐，体积小）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# GPU 版本（需要 CUDA）
pip install torch torchvision
```

### Q: Windows 上 pdf2image 报错 "Unable to get page count"？

**A:** 需要安装 poppler：

```bash
python env_setup/scripts/env_setup.py --poppler-guide
```

### Q: 如何只安装基础包，不安装 Excel 支持？

**A:** 使用 `--install-basic`：

```bash
python env_setup/scripts/env_setup.py --install-basic
```

### Q: 安装后导入 cv2 报错？

**A:** 可能是 opencv-python 版本冲突，尝试重新安装：

```bash
pip uninstall opencv-python opencv-python-headless
pip install opencv-python
```

### Q: EasyOCR 首次运行很慢？

**A:** 首次运行会自动下载语言模型（约 100-300MB），之后会缓存在 `~/.EasyOCR/model/` 目录，后续运行会很快。

---

## 依赖包详细说明

### 核心包（必需）

| 包名 | 版本要求 | 用途 | 使用的 skill |
|------|---------|------|-------------|
| `easyocr` | >= 1.6.0 | OCR 文字识别 | picture, picture_doc, pre_document |
| `opencv-python` | >= 4.5.0 | 图像处理 | picture, picture_doc |
| `numpy` | >= 1.19.0 | 数值计算 | picture, picture_doc, pre_document |
| `pdfplumber` | >= 0.9.0 | PDF 文本提取 | pre_document |
| `pdf2image` | >= 1.16.0 | PDF 转图片 | pre_document |
| `python-docx` | >= 0.8.11 | Word 文档生成 | picture_doc |

### 可选包（Excel 批处理）

| 包名 | 版本要求 | 用途 | 使用的 skill |
|------|---------|------|-------------|
| `pandas` | >= 1.3.0 | Excel 数据处理 | pre_document（批处理模式） |
| `openpyxl` | >= 3.0.0 | Excel 文件读写 | pre_document（批处理模式） |

### 系统依赖

| 依赖 | 平台 | 用途 | 安装方式 |
|------|------|------|---------|
| `poppler` | Windows | PDF 渲染 | 手动安装（见 --poppler-guide） |
| `poppler-utils` | Linux | PDF 渲染 | `apt install poppler-utils` |
| `poppler` | macOS | PDF 渲染 | `brew install poppler` |

---

## 使用示例

### 示例一：新环境完整配置

```bash
# 1. 检查当前环境
python env_setup/scripts/env_setup.py --check

# 2. 安装所有依赖
python env_setup/scripts/env_setup.py --install --verbose

# 3. 验证安装
python env_setup/scripts/env_setup.py --verify

# 4. 如果是 Windows，查看 poppler 安装指引
python env_setup/scripts/env_setup.py --poppler-guide
```

### 示例二：仅安装基础功能

```bash
# 不需要 Excel 批处理功能，只安装基础包
python env_setup/scripts/env_setup.py --install-basic
```

### 示例三：Python 脚本中使用

```python
from env_setup import check_environment, install_dependencies

# 检查环境
status = check_environment()
if status['missing_packages']:
    print(f"缺失的包: {', '.join(status['missing_packages'])}")

    # 自动安装
    result = install_dependencies(full=True)
    if result['success']:
        print("依赖安装成功")
    else:
        print("依赖安装失败，请手动安装")
```

---

## 注意事项

- **Python 版本**：推荐使用 Python 3.8 或更高版本
- **网络连接**：安装过程需要网络连接下载包和模型
- **磁盘空间**：EasyOCR 模型文件约 100-300MB，请确保有足够空间
- **权限问题**：如果遇到权限错误，可能需要使用 `pip install --user` 或管理员权限
- **虚拟环境**：推荐在虚拟环境中安装，避免与系统包冲突
- **GPU 支持**：EasyOCR 默认使用 CPU，如需 GPU 加速需安装 CUDA 和 GPU 版 PyTorch

---

## 故障排除

### 安装失败

1. **检查网络连接**：确保可以访问 PyPI
2. **升级 pip**：`python -m pip install --upgrade pip`
3. **清理缓存**：`pip cache purge`
4. **使用国内镜像**：
   ```bash
   pip install -i https://pypi.tuna.tsinghua.edu.cn/simple <package>
   ```

### 导入错误

1. **检查 Python 版本**：`python --version`
2. **检查包是否安装**：`pip list | grep <package>`
3. **重新安装**：`pip uninstall <package> && pip install <package>`

### poppler 问题（Windows）

1. 下载：https://github.com/oschwartz10612/poppler-windows/releases/
2. 解压到 `C:\poppler`
3. 添加 `C:\poppler\Library\bin` 到系统 PATH
4. 重启终端

---

## 相关 Skills

- **pre_document** — PDF 页面识别与图片转换
- **picture** — 图片文字识别、标注与脱敏
- **picture_doc** — 图片处理与 Word 生成

---

## 更新日志

### v1.0.0 (2026-03-12)
- 初始版本
- 支持环境检测、依赖安装和验证测试
- 提供 poppler 安装指引
- 支持基础包和完整包安装模式
