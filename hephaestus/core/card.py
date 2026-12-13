#card.py  TYTO-style aligned key/value cards for terminal output
# keeps terminal spam clean and gives headless sweeps a uniform JSON hook.

from __future__ import annotations

import json
import os
import sys
from typing import Any

_COLORS = {
    "PASS": "\033[1;32m",
    "DONE": "\033[1;32m",
    "INFO": "\033[1;36m",
    "WARN": "\033[1;33m",
    "FAIL": "\033[1;31m",
}
_RESET = "\033[0m"


def _use_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    return sys.stdout.isatty()


def format_card(
    tag: str,
    title: str,
    tldr: str,
    fields: list[tuple[str, Any]],
) -> str:
    """render a single aligned TYTO-style card."""
    tag_up = tag.upper()
    if _use_color() and tag_up in _COLORS:
        head = f"{_COLORS[tag_up]}[{tag_up}]{_RESET} {title}"
    else:
        head = f"[{tag_up}] {title}"

    rows = [("tl;dr", tldr), *[(str(k), str(v)) for k, v in fields]]
    width = max(len(k) for k, _ in rows) + 2
    lines = [head]
    for k, v in rows:
        lines.append(f"{k:<{width}}{v}")
    return "\n".join(lines)


def print_card(tag: str, title: str, tldr: str, fields: list[tuple[str, Any]]) -> None:
    print(format_card(tag, title, tldr, fields))
    print()


def emit_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2))
