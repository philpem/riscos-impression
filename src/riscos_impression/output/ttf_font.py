"""Small dependency-free TrueType parser for optional external fonts.

Impression documents commonly reference commercial RISC OS fonts that
are not part of the standard PDF 14 or the bundled metric tables.  When
the user supplies a directory of TrueType fonts (for example a licensed
copy of Plantin), this module reads their metrics and exposes enough to
embed them in generated PDFs.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def _u16(data: bytes, offset: int) -> int:
    return struct.unpack_from(">H", data, offset)[0]


def _s16(data: bytes, offset: int) -> int:
    return struct.unpack_from(">h", data, offset)[0]


def _u32(data: bytes, offset: int) -> int:
    return struct.unpack_from(">I", data, offset)[0]


def _s32(data: bytes, offset: int) -> int:
    return struct.unpack_from(">i", data, offset)[0]


def _norm_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


@dataclass(frozen=True)
class FontAlias:
    """A normalised RISC OS style-name candidate for a loaded font."""

    key: str


class TrueTypeFont:
    """A parsed TrueType font and its PDF-embedding metadata."""

    def __init__(self, path: Path, data: bytes):
        self.path = path
        self.data = data
        self.tables = self._read_tables(data)
        # OpenType fonts with CFF outlines (the RISC OS free font set is
        # distributed as OTF) have the same metric tables but need different
        # PDF font-program handling than glyf-based TrueType.
        self.is_cff = "CFF " in self.tables or "CFF2" in self.tables
        head = self._table("head")
        hhea = self._table("hhea")
        maxp = self._table("maxp")
        self.units_per_em = _u16(data, head + 18)
        self.bbox = tuple(_s16(data, head + offset) for offset in (36, 38, 40, 42))
        self.mac_style = _u16(data, head + 44)
        self.ascent = _s16(data, hhea + 4)
        self.descent = _s16(data, hhea + 6)
        self.line_gap = _s16(data, hhea + 8)
        self.number_of_hmetrics = _u16(data, hhea + 34)
        self.num_glyphs = _u16(data, maxp + 4)
        self.advances = self._read_advances()
        self.cmap = self._read_unicode_cmap()
        self.aliases = self._read_aliases()
        self.post_italic_angle = 0.0
        self.fixed_pitch = False
        if "post" in self.tables:
            post = self._table("post")
            self.post_italic_angle = _s32(data, post + 4) / 65536.0
            self.fixed_pitch = _u32(data, post + 12) != 0
        self.cap_height = self._read_cap_height()
        self._postscript_name: Optional[str] = None
        self._which_font: Optional[int] = None

    @classmethod
    def from_file(cls, path: Path) -> "TrueTypeFont":
        return cls(path, Path(path).read_bytes())

    def _read_tables(self, data: bytes) -> dict[str, tuple[int, int]]:
        count = _u16(data, 4)
        tables: dict[str, tuple[int, int]] = {}
        for index in range(count):
            offset = 12 + index * 16
            tag = data[offset : offset + 4].decode("latin-1")
            _, table_offset, length = struct.unpack_from(">III", data, offset + 4)
            tables[tag] = (table_offset, length)
        return tables

    def _table(self, tag: str) -> int:
        return self.tables[tag][0]

    def _read_advances(self) -> list[int]:
        hmtx = self._table("hmtx")
        advances = []
        for index in range(self.number_of_hmetrics):
            advances.append(_u16(self.data, hmtx + index * 4))
        if not advances:
            advances = [self.units_per_em]
        if len(advances) < self.num_glyphs:
            advances.extend([advances[-1]] * (self.num_glyphs - len(advances)))
        return advances

    def _read_cmap_format4(self, offset: int) -> dict[int, int]:
        data = self.data
        seg_count = _u16(data, offset + 6) // 2
        end_offsets = offset + 14
        start_offsets = end_offsets + seg_count * 2 + 2
        delta_offsets = start_offsets + seg_count * 2
        range_offsets = delta_offsets + seg_count * 2
        ends = struct.unpack_from(f">{seg_count}H", data, end_offsets)
        starts = struct.unpack_from(f">{seg_count}H", data, start_offsets)
        deltas = struct.unpack_from(f">{seg_count}h", data, delta_offsets)
        ranges = struct.unpack_from(f">{seg_count}H", data, range_offsets)
        mapping: dict[int, int] = {}
        for index in range(seg_count):
            if starts[index] == 0xFFFF:
                continue
            for codepoint in range(starts[index], ends[index] + 1):
                if ranges[index] == 0:
                    glyph = (codepoint + deltas[index]) & 0xFFFF
                else:
                    address = (
                        range_offsets
                        + index * 2
                        + ranges[index]
                        + (codepoint - starts[index]) * 2
                    )
                    if address + 2 > len(data):
                        continue
                    glyph = _u16(data, address)
                    if glyph:
                        glyph = (glyph + deltas[index]) & 0xFFFF
                if glyph:
                    mapping[codepoint] = glyph
        return mapping

    def _read_cmap_format12(self, offset: int) -> dict[int, int]:
        data = self.data
        groups = _u32(data, offset + 12)
        mapping: dict[int, int] = {}
        for index in range(groups):
            start, end, glyph = struct.unpack_from(">III", data, offset + 16 + index * 12)
            for codepoint in range(start, end + 1):
                mapping[codepoint] = glyph + codepoint - start
        return mapping

    def _read_unicode_cmap(self) -> dict[int, int]:
        data = self.data
        cmap = self._table("cmap")
        count = _u16(data, cmap + 2)
        candidates = []
        for index in range(count):
            platform, encoding, offset = struct.unpack_from(">HHI", data, cmap + 4 + index * 8)
            address = cmap + offset
            fmt = _u16(data, address)
            priority = {
                (3, 10): 0,
                (0, 4): 1,
                (0, 6): 2,
                (3, 1): 3,
                (0, 3): 4,
                (0, 1): 5,
                (1, 0): 6,
            }.get((platform, encoding), 10)
            candidates.append((priority, fmt, address))
        candidates.sort()
        for _priority, fmt, address in candidates:
            if fmt == 4:
                return self._read_cmap_format4(address)
            if fmt == 12:
                return self._read_cmap_format12(address)
            if fmt == 6:
                first, count_codes = struct.unpack_from(">HH", data, address + 6)
                return {
                    first + index: _u16(data, address + 10 + index * 2)
                    for index in range(count_codes)
                    if _u16(data, address + 10 + index * 2)
                }
        return {}

    def _read_name_strings(self) -> dict[int, str]:
        if "name" not in self.tables:
            return {}
        name = self._table("name")
        count = _u16(self.data, name + 2)
        storage = name + _u16(self.data, name + 4)
        strings: dict[int, str] = {}
        for index in range(count):
            record = name + 6 + index * 12
            platform, encoding, language, name_id, length, offset = struct.unpack_from(
                ">HHHHHH", self.data, record
            )
            if name_id in strings:
                continue
            raw = self.data[storage + offset : storage + offset + length]
            if platform in (0, 3):
                try:
                    strings[name_id] = raw.decode("utf-16-be")
                except UnicodeDecodeError:
                    continue
            elif platform == 1 and language == 0:
                strings[name_id] = raw.decode("latin-1", errors="replace")
        return strings

    def _read_aliases(self) -> frozenset[str]:
        names = self._read_name_strings()
        self._name_strings = names
        aliases = set()
        # Full names and PostScript names are already unique per weight;
        # family names need the subfamily composed in so weight/slant
        # variants do not all claim the bare family key.
        for name_id in (4, 6):
            value = names.get(name_id)
            if value:
                aliases.add(_norm_name(value))
        family = names.get(16) or names.get(1) or ""
        subfamily = _norm_name(names.get(17) or names.get(2) or "")
        if subfamily in ("", "regular", "roman", "book", "normal"):
            subfamily = ""
        for source in (
            family,
            re.sub(r"\bmt\s*pro\b|\bmtpro\b", " ", family, flags=re.IGNORECASE),
        ):
            base = _norm_name(source)
            if not base:
                continue
            if subfamily:
                aliases.add(base + subfamily)
            else:
                aliases.add(base)
        aliases.discard("")
        return frozenset(aliases)

    def _read_cap_height(self) -> Optional[int]:
        if "OS/2" in self.tables:
            os2 = self.tables["OS/2"]
            offset, length = os2
            if length >= 90:
                return _s16(self.data, offset + 88)
        return None

    def glyph_id(self, char: str) -> Optional[int]:
        glyph = self.cmap.get(ord(char))
        if glyph is None and char == "\u00a0":
            # Mapping files often lack an explicit NBSP; use the ordinary
            # space glyph rather than rendering a fallback question mark.
            glyph = self.cmap.get(0x20)
        return glyph

    def width_per_mille(self, char: str) -> Optional[float]:
        glyph = self.glyph_id(char)
        if glyph is None:
            return None
        return self.advances[glyph] * 1000.0 / self.units_per_em

    @property
    def pdf_name(self) -> str:
        if self._postscript_name is None:
            raw = self._name_strings.get(6) or self.path.stem
            safe = re.sub(r"[^A-Za-z0-9_.-]", "", raw) or "EmbeddedFont"
            self._postscript_name = safe
        return self._postscript_name

    @property
    def pdf_flags(self) -> int:
        flags = 32  # nonsymbolic
        if not self.fixed_pitch:
            flags |= 2  # serif
        else:
            flags |= 1
        if "italic" in (self._name_strings.get(2) or "").lower() or (self.mac_style & 2):
            flags |= 64
        return flags

    def widths_1000(self) -> list[int]:
        return [
            int(round(advance * 1000.0 / self.units_per_em))
            for advance in self.advances
        ]

    def pdf_text(self, text: str) -> str:
        codes = []
        fallback = self.cmap.get(ord("?"), 0)
        for char in text:
            glyph = self.glyph_id(char)
            if glyph is None:
                glyph = fallback
            codes.append(f"{glyph:04X}")
        return "<" + "".join(codes) + ">"

    def tounicode_cmap(self) -> bytes:
        by_glyph: dict[int, int] = {}
        for codepoint, glyph in sorted(self.cmap.items()):
            if glyph not in by_glyph:
                by_glyph[glyph] = codepoint
        items = sorted(by_glyph.items())
        lines = [
            "/CIDInit /ProcSet findresource begin",
            "12 dict begin",
            "begincmap",
            "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
            f"/CMapName /{self.pdf_name}-UCS def",
            "/CMapType 2 def",
            "1 begincodespacerange",
            "<0000> <FFFF>",
            "endcodespacerange",
        ]
        for start in range(0, len(items), 100):
            chunk = items[start : start + 100]
            lines.append(f"{len(chunk)} beginbfchar")
            for glyph, codepoint in chunk:
                unicode_hex = chr(codepoint).encode("utf-16-be").hex().upper()
                lines.append(f"<{glyph:04X}> <{unicode_hex}>")
            lines.append("endbfchar")
        lines += [
            "endcmap",
            "CMapName currentdict /CMap defineresource pop",
            "end",
            "end",
        ]
        return ("\n".join(lines) + "\n").encode("latin-1")
