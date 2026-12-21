"""Optional external TrueType font discovery and metrics.

Fonts are loaded from directories listed in
``RISCOS_IMPRESSION_FONT_DIR`` (os.pathsep-separated).  The fonts are
never bundled with riscos-impression; this is only a local hook for
users who already have licensed copies of a document's original fonts.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from riscos_impression.output.ttf_font import TrueTypeFont, _norm_name

_LOADED_KEY: Optional[str] = None
_FONTS: list[TrueTypeFont] = []
_BY_ALIAS: dict[str, TrueTypeFont] = {}


def _load_fonts() -> None:
    global _LOADED_KEY, _FONTS, _BY_ALIAS
    raw = os.environ.get("RISCOS_IMPRESSION_FONT_DIR", "")
    if raw == _LOADED_KEY:
        return
    _LOADED_KEY = raw
    fonts: list[TrueTypeFont] = []
    by_alias: dict[str, TrueTypeFont] = {}
    roots = [Path(part) for part in raw.split(os.pathsep) if part]
    for root in roots:
        if root.is_file():
            paths = [root]
        elif root.is_dir():
            paths = sorted(
                path for path in root.rglob("*")
                if path.suffix.lower() == ".ttf"
            )
        else:
            continue
        for path in paths:
            try:
                font = TrueTypeFont.from_file(path)
            except Exception:
                continue
            fonts.append(font)
            for alias in font.aliases:
                by_alias.setdefault(alias, font)
    _FONTS = fonts
    _BY_ALIAS = by_alias


def all_fonts() -> list[TrueTypeFont]:
    _load_fonts()
    return list(_FONTS)


def find_font(
    font_style_name: Optional[str],
    bold: bool = False,
    italic: bool = False,
) -> Optional[TrueTypeFont]:
    _load_fonts()
    if not font_style_name:
        return None
    base = _norm_name(font_style_name)
    if not base:
        return None
    candidates = [base]
    if italic:
        candidates += [base + "italic", base + "oblique"]
    if bold:
        candidates += [base + "bold", base + "bolditalic"]
    if bold and italic:
        candidates += [base + "bolditalic", base + "boldoblique"]
    for candidate in candidates:
        font = _BY_ALIAS.get(candidate)
        if font is not None:
            return font
    return None
