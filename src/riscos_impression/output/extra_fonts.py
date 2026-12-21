"""Optional external TrueType/OpenType font discovery and metrics.

Fonts are loaded from directories (or individual font/mapping files) listed
in ``RISCOS_IMPRESSION_FONT_DIR`` (os.pathsep-separated).  The fonts are
never bundled with riscos-impression; this is only a local hook for users
who already have licensed copies of a document's original fonts.

A directory may also hold a ``font-mapping.json`` (or ``fonts.json``) file
mapping RISC OS font names to ordered local candidate paths/names, allowing
alternative fonts to stand in for unavailable originals.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from riscos_impression.output.ttf_font import TrueTypeFont, _norm_name

_LOADED_KEY: Optional[str] = None
_FONTS: list[TrueTypeFont] = []
_BY_ALIAS: dict[str, TrueTypeFont] = {}

#: Optional mapping files inside a font directory, mapping RISC OS font names
#: to one or more local font candidates (paths relative to the mapping file,
#: or absolute).  Candidates are tried in order until one loads.
_MAPPING_FILENAMES = ("font-mapping.json", "fonts.json")


def _apply_mapping(
    mapping_path: Path,
    load_font,
    by_alias: dict[str, TrueTypeFont],
    search_roots: list[Path],
) -> None:
    try:
        data = json.loads(mapping_path.read_text(encoding="utf-8"))
    except Exception:
        return
    if not isinstance(data, dict):
        return
    base = mapping_path.parent
    for riscos_name, candidates in data.items():
        key = _norm_name(str(riscos_name))
        if not key:
            continue
        if isinstance(candidates, str):
            candidates = [candidates]
        if not isinstance(candidates, list):
            continue
        for candidate in candidates:
            if not isinstance(candidate, str):
                continue
            raw_path = Path(candidate).expanduser()
            if raw_path.is_absolute():
                paths = [raw_path]
            else:
                # Prefer a path relative to the mapping file, then allow a
                # bare filename in any configured font root directory.
                paths = [base / raw_path]
                paths += [root / raw_path for root in search_roots if root.is_dir()]
            font = None
            for path in paths:
                if path.is_file():
                    font = load_font(path)
                    if font is not None:
                        break
            if font is not None:
                # Explicit mappings override any auto-detected internal alias.
                by_alias[key] = font
                break


def _load_fonts() -> None:
    global _LOADED_KEY, _FONTS, _BY_ALIAS
    raw = os.environ.get("RISCOS_IMPRESSION_FONT_DIR", "")
    if raw == _LOADED_KEY:
        return
    _LOADED_KEY = raw
    fonts: list[TrueTypeFont] = []
    by_alias: dict[str, TrueTypeFont] = {}
    loaded: dict[Path, TrueTypeFont] = {}
    roots = [Path(part) for part in raw.split(os.pathsep) if part]

    def load_font(path: Path) -> Optional[TrueTypeFont]:
        try:
            resolved = path.resolve()
            cached = loaded.get(resolved)
            if cached is not None:
                return cached
            font = TrueTypeFont.from_file(path)
        except Exception:
            return None
        loaded[resolved] = font
        fonts.append(font)
        return font

    # Mappings are processed first so an explicit candidate list (for example
    # an alternative font standing in for a licensed face) wins over a font's
    # own internal name aliases.
    for root in roots:
        if root.is_file() and root.suffix.lower() == ".json":
            _apply_mapping(root, load_font, by_alias, roots)
        elif root.is_dir():
            for name in _MAPPING_FILENAMES:
                mapping_path = root / name
                if mapping_path.is_file():
                    _apply_mapping(mapping_path, load_font, by_alias, roots)

    for root in roots:
        if root.is_file():
            paths = [root] if root.suffix.lower() in (".ttf", ".otf") else []
        elif root.is_dir():
            paths = sorted(
                path for path in root.rglob("*")
                if path.suffix.lower() in (".ttf", ".otf")
            )
        else:
            continue
        for path in paths:
            font = load_font(path)
            if font is None:
                continue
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
