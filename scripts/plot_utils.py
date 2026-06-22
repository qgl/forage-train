#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from typing import List

from matplotlib import font_manager, ft2font
import matplotlib.pyplot as plt


def configure_matplotlib_fonts() -> List[str]:
    """自动选择系统可用中文字体，避免可视化中文乱码。"""
    preferred_fonts = [
        "Noto Sans CJK SC",
        "Noto Sans CJK TC",
        "Noto Sans CJK JP",
        "Noto Sans SC",
        "WenQuanYi Micro Hei",
        "WenQuanYi Zen Hei",
        "Source Han Sans SC",
        "Source Han Sans CN",
        "AR PL UKai CN",
        "AR PL UMing CN",
        "Droid Sans Fallback",
        "SimHei",
        "Microsoft YaHei",
        "PingFang SC",
    ]
    fallback_fonts = ["DejaVu Sans"]
    probe_text = "中文苜蓿草"

    selected_fonts: List[str] = []
    for name in preferred_fonts:
        try:
            resolved_path = font_manager.findfont(
                font_manager.FontProperties(family=[name]),
                fallback_to_default=False,
            )
        except Exception:
            continue

        try:
            face = ft2font.FT2Font(resolved_path)
            supports_probe = all(face.get_char_index(ord(ch)) != 0 for ch in probe_text)
        except Exception:
            supports_probe = False

        if supports_probe:
            selected_fonts.append(name)

    if not selected_fonts:
        selected_fonts = fallback_fonts.copy()

    primary_family = selected_fonts[0]
    plt.rcParams["font.family"] = [primary_family]
    plt.rcParams["font.sans-serif"] = selected_fonts + [name for name in fallback_fonts if name not in selected_fonts]

    return selected_fonts
