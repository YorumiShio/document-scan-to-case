"""
环境配置工具 (Environment Setup Tool)
用于配置 pre_document、picture 和 picture_doc 所需的 Python 环境。
"""

from .env_setup import (
    check_environment,
    install_dependencies,
    verify_installation,
    show_poppler_guide,
)

__all__ = [
    "check_environment",
    "install_dependencies",
    "verify_installation",
    "show_poppler_guide",
]

__version__ = "1.0.0"
