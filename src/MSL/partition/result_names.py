"""数据划分结果目录名清洗工具。"""

from __future__ import annotations

import re


SAFE_COMPONENT = re.compile(r"[^A-Za-z0-9._-]+")


def safe_result_component(value) -> str:
    text = str(value).strip().lower()
    text = SAFE_COMPONENT.sub("_", text)
    text = text.strip("._-")
    return text or "default"
