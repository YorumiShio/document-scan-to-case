#!/usr/bin/env python3
"""
环境配置工具 (Environment Setup Tool)
用于配置 pre_document、picture 和 picture_doc 所需的 Python 环境。
"""

from __future__ import annotations

import argparse
import importlib
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

# 必需的包（基础功能）
REQUIRED_PACKAGES = {
    "easyocr": "1.6.0",
    "opencv-python": "4.5.0",
    "numpy": "1.19.0",
    "pdfplumber": "0.9.0",
    "pdf2image": "1.16.0",
    "python-docx": "0.8.11",
}

# 可选的包（Excel 批处理）
OPTIONAL_PACKAGES = {
    "pandas": "1.3.0",
    "openpyxl": "3.0.0",
}

# 包名映射（pip 包名 -> import 名）
PACKAGE_IMPORT_MAP = {
    "opencv-python": "cv2",
    "python-docx": "docx",
    "pdf2image": "pdf2image",
    "pdfplumber": "pdfplumber",
}


def _print_header(text: str) -> None:
    """打印标题"""
    print(f"\n[env_setup] {text}")
    print("━" * 50)


def _print_success(text: str) -> None:
    """打印成功信息"""
    print(f"  ✓ {text}")


def _print_error(text: str) -> None:
    """打印错误信息"""
    print(f"  ✗ {text}")


def _print_info(text: str) -> None:
    """打印信息"""
    print(f"  • {text}")


def _get_package_version(package_name: str) -> str | None:
    """获取已安装包的版本"""
    import_name = PACKAGE_IMPORT_MAP.get(package_name, package_name)
    try:
        module = importlib.import_module(import_name)
        return getattr(module, "__version__", "unknown")
    except ImportError:
        return None


def _compare_versions(current: str, required: str) -> bool:
    """比较版本号（简单实现）"""
    if current == "unknown":
        return True  # 无法确定版本，假设满足
    try:
        current_parts = [int(x) for x in current.split(".")[:3]]
        required_parts = [int(x) for x in required.split(".")[:3]]
        return current_parts >= required_parts
    except (ValueError, AttributeError):
        return True  # 版本格式异常，假设满足


def check_environment(verbose: bool = False) -> dict[str, Any]:
    """
    检查当前环境状态

    Returns:
        dict: 环境状态信息
            - python_version: Python 版本
            - pip_version: pip 版本
            - platform: 系统平台
            - installed_packages: 已安装的包 {name: version}
            - missing_packages: 缺失的包列表
            - outdated_packages: 版本过低的包 {name: (current, required)}
    """
    _print_header("环境检测")

    # Python 版本
    py_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    print(f"Python 版本: {py_version}")

    # pip 版本
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "--version"],
            capture_output=True,
            text=True,
            check=True,
        )
        pip_version = result.stdout.split()[1]
        print(f"pip 版本: {pip_version}")
    except Exception as e:
        pip_version = "unknown"
        _print_error(f"无法获取 pip 版本: {e}")

    # 系统平台
    sys_platform = platform.platform()
    print(f"系统平台: {sys_platform}")

    # 检查已安装的包
    print("\n已安装的包:")
    installed = {}
    missing = []
    outdated = {}

    all_packages = {**REQUIRED_PACKAGES, **OPTIONAL_PACKAGES}
    for package, required_version in all_packages.items():
        current_version = _get_package_version(package)
        if current_version is None:
            missing.append(package)
            _print_error(f"{package:<20} 未安装")
        else:
            installed[package] = current_version
            if _compare_versions(current_version, required_version):
                _print_success(f"{package:<20} {current_version}")
            else:
                outdated[package] = (current_version, required_version)
                _print_error(
                    f"{package:<20} {current_version} (需要 >= {required_version})"
                )

    # 检查 poppler（仅 Windows）
    if sys.platform == "win32":
        print("\n系统依赖:")
        try:
            subprocess.run(
                ["pdftoppm", "-v"],
                capture_output=True,
                check=True,
            )
            _print_success("poppler 已安装")
        except (subprocess.CalledProcessError, FileNotFoundError):
            _print_error("poppler 未检测到（Windows 需手动安装）")
            _print_info("运行 --poppler-guide 查看安装指引")

    return {
        "python_version": py_version,
        "pip_version": pip_version,
        "platform": sys_platform,
        "installed_packages": installed,
        "missing_packages": missing,
        "outdated_packages": outdated,
    }


def install_dependencies(
    full: bool = True,
    verbose: bool = False,
    upgrade_pip: bool = False,
) -> dict[str, Any]:
    """
    安装依赖包

    Args:
        full: 是否安装完整包（包含 Excel 支持）
        verbose: 是否显示详细输出
        upgrade_pip: 是否先升级 pip

    Returns:
        dict: 安装结果
            - success: 是否全部成功
            - installed: 成功安装的包列表
            - failed: 安装失败的包 {name: error}
    """
    _print_header("安装依赖包")

    # 升级 pip
    if upgrade_pip:
        _print_info("升级 pip...")
        try:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--upgrade", "pip"],
                capture_output=not verbose,
                check=True,
            )
            _print_success("pip 升级成功")
        except subprocess.CalledProcessError as e:
            _print_error(f"pip 升级失败: {e}")

    # 确定要安装的包
    packages_to_install = dict(REQUIRED_PACKAGES)
    if full:
        packages_to_install.update(OPTIONAL_PACKAGES)
        _print_info("安装模式: 完整（包含 Excel 支持）")
    else:
        _print_info("安装模式: 基础（不含 Excel 支持）")

    # 安装包
    installed = []
    failed = {}

    for package, min_version in packages_to_install.items():
        _print_info(f"安装 {package} (>= {min_version})...")
        try:
            cmd = [
                sys.executable,
                "-m",
                "pip",
                "install",
                f"{package}>={min_version}",
            ]
            subprocess.run(
                cmd,
                capture_output=not verbose,
                check=True,
            )
            installed.append(package)
            _print_success(f"{package} 安装成功")
        except subprocess.CalledProcessError as e:
            error_msg = e.stderr if hasattr(e, "stderr") else str(e)
            failed[package] = error_msg
            _print_error(f"{package} 安装失败: {e}")

    # 总结
    print(f"\n安装完成: 成功 {len(installed)}/{len(packages_to_install)}")
    if failed:
        print("\n安装失败的包:")
        for package, error in failed.items():
            _print_error(f"{package}: {error}")

    return {
        "success": len(failed) == 0,
        "installed": installed,
        "failed": failed,
    }


def verify_installation(verbose: bool = False) -> list[dict[str, Any]]:
    """
    验证安装是否成功

    Returns:
        list[dict]: 测试结果列表
            - name: 测试名称
            - passed: 是否通过
            - message: 详细信息
    """
    _print_header("验证安装")

    tests = []

    # 测试 1: 导入测试
    _print_info("测试 1: 导入测试...")
    try:
        import cv2
        import docx
        import easyocr
        import numpy as np
        import pdf2image
        import pdfplumber

        tests.append({"name": "导入测试", "passed": True, "message": "所有包可以正常导入"})
        _print_success("导入测试通过")
    except ImportError as e:
        tests.append({"name": "导入测试", "passed": False, "message": str(e)})
        _print_error(f"导入测试失败: {e}")
        return tests  # 导入失败，后续测试无法进行

    # 测试 2: EasyOCR 初始化
    _print_info("测试 2: EasyOCR 初始化...")
    try:
        reader = easyocr.Reader(["en"], gpu=False, verbose=verbose)
        tests.append(
            {"name": "EasyOCR 初始化", "passed": True, "message": "OCR 引擎初始化成功"}
        )
        _print_success("EasyOCR 初始化成功")
    except Exception as e:
        tests.append({"name": "EasyOCR 初始化", "passed": False, "message": str(e)})
        _print_error(f"EasyOCR 初始化失败: {e}")

    # 测试 3: OpenCV 功能
    _print_info("测试 3: OpenCV 功能...")
    try:
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        blurred = cv2.GaussianBlur(img, (5, 5), 0)
        assert blurred.shape == img.shape
        tests.append({"name": "OpenCV 功能", "passed": True, "message": "图像处理功能正常"})
        _print_success("OpenCV 功能正常")
    except Exception as e:
        tests.append({"name": "OpenCV 功能", "passed": False, "message": str(e)})
        _print_error(f"OpenCV 功能测试失败: {e}")

    # 测试 4: PDF 处理功能
    _print_info("测试 4: PDF 处理功能...")
    try:
        # 只测试模块是否可用，不实际处理文件
        assert hasattr(pdfplumber, "open")
        assert hasattr(pdf2image, "convert_from_path")
        tests.append(
            {"name": "PDF 处理功能", "passed": True, "message": "PDF 处理模块可用"}
        )
        _print_success("PDF 处理功能正常")
    except Exception as e:
        tests.append({"name": "PDF 处理功能", "passed": False, "message": str(e)})
        _print_error(f"PDF 处理功能测试失败: {e}")

    # 测试 5: Excel 处理功能（可选）
    _print_info("测试 5: Excel 处理功能...")
    try:
        import openpyxl
        import pandas as pd

        assert hasattr(pd, "read_excel")
        tests.append(
            {"name": "Excel 处理功能", "passed": True, "message": "Excel 处理模块可用"}
        )
        _print_success("Excel 处理功能正常")
    except ImportError:
        tests.append(
            {
                "name": "Excel 处理功能",
                "passed": False,
                "message": "pandas 或 openpyxl 未安装（可选功能）",
            }
        )
        _print_info("Excel 处理功能未安装（可选）")
    except Exception as e:
        tests.append({"name": "Excel 处理功能", "passed": False, "message": str(e)})
        _print_error(f"Excel 处理功能测试失败: {e}")

    # 测试 6: Word 生成功能
    _print_info("测试 6: Word 生成功能...")
    try:
        doc = docx.Document()
        doc.add_paragraph("测试")
        tests.append(
            {"name": "Word 生成功能", "passed": True, "message": "Word 生成模块可用"}
        )
        _print_success("Word 生成功能正常")
    except Exception as e:
        tests.append({"name": "Word 生成功能", "passed": False, "message": str(e)})
        _print_error(f"Word 生成功能测试失败: {e}")

    # 总结
    passed_count = sum(1 for t in tests if t["passed"])
    total_count = len(tests)
    print(f"\n测试完成: {passed_count}/{total_count} 通过")

    if passed_count == total_count:
        print("\n✓ 所有测试通过！环境配置成功。")
    else:
        print("\n✗ 部分测试失败，请检查错误信息。")

    return tests


def show_poppler_guide() -> None:
    """显示 poppler 安装指引"""
    _print_header("Poppler 安装指引")

    if sys.platform == "win32":
        print("""
Windows 系统需要手动安装 poppler：

1. 下载 poppler for Windows:
   https://github.com/oschwartz10612/poppler-windows/releases/

2. 下载最新版本的 Release-xx.zip 文件

3. 解压到本地目录，例如: C:\\poppler

4. 添加 bin 目录到系统 PATH:
   - 打开"系统属性" -> "高级" -> "环境变量"
   - 在"系统变量"中找到 Path，点击"编辑"
   - 添加新路径: C:\\poppler\\Library\\bin
   - 点击"确定"保存

5. 重启终端，验证安装:
   pdftoppm -v

如果显示版本信息，说明安装成功。
""")
    elif sys.platform == "darwin":
        print("""
macOS 系统使用 Homebrew 安装 poppler：

brew install poppler

安装完成后，pdf2image 会自动找到 poppler。
""")
    else:
        print("""
Linux 系统使用包管理器安装 poppler：

# Ubuntu/Debian
sudo apt-get install poppler-utils

# CentOS/RHEL
sudo yum install poppler-utils

# Arch Linux
sudo pacman -S poppler

安装完成后，pdf2image 会自动找到 poppler。
""")


def main() -> int:
    """主函数"""
    parser = argparse.ArgumentParser(
        description="环境配置工具 - 配置 pre_document、picture 和 picture_doc 所需环境"
    )
    parser.add_argument("--check", action="store_true", help="检查当前环境状态")
    parser.add_argument("--install", action="store_true", help="安装所有必需的包")
    parser.add_argument(
        "--install-basic", action="store_true", help="仅安装基础包（不含 Excel 支持）"
    )
    parser.add_argument(
        "--install-full", action="store_true", help="安装完整包（包含 Excel 支持）"
    )
    parser.add_argument("--verify", action="store_true", help="验证安装是否成功")
    parser.add_argument(
        "--poppler-guide", action="store_true", help="显示 poppler 安装指引"
    )
    parser.add_argument("--upgrade-pip", action="store_true", help="安装前先升级 pip")
    parser.add_argument("--verbose", action="store_true", help="显示详细输出")

    args = parser.parse_args()

    # 如果没有指定任何操作，显示帮助
    if not any(
        [
            args.check,
            args.install,
            args.install_basic,
            args.install_full,
            args.verify,
            args.poppler_guide,
        ]
    ):
        parser.print_help()
        return 0

    # 执行操作
    if args.check:
        check_environment(verbose=args.verbose)

    if args.install or args.install_full:
        install_dependencies(
            full=True, verbose=args.verbose, upgrade_pip=args.upgrade_pip
        )

    if args.install_basic:
        install_dependencies(
            full=False, verbose=args.verbose, upgrade_pip=args.upgrade_pip
        )

    if args.verify:
        tests = verify_installation(verbose=args.verbose)
        if not all(t["passed"] for t in tests):
            return 1

    if args.poppler_guide:
        show_poppler_guide()

    return 0


if __name__ == "__main__":
    sys.exit(main())
