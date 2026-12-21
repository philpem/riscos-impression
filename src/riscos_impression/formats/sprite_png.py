"""Native RISC OS Sprite pixel decoding and PNG encoding.

This module decodes RISC OS Sprite areas directly, with no optional or
third-party dependency.  It covers old- and new-format mode words, palette
and alpha/classic masks, and the 1/2/4/8/16/32bpp and CMYK pixel formats
used by Impression's embedded Sprite pictures.

The pixel unpacking follows the RISC OS conventions:

* bitmap pixels are packed least-significant-bit first within each little-
  endian 32-bit word, with rows padded out to whole words;
* palette entries are two BGR0 words per colour (the first is used);
* old-format modes have implicit palettes (greyscale/desktop colours/VIDC),
  while new-format modes use an explicit palette if present;
* old-format classic masks use the image's own bpp for each pixel slot, while
  new-format classic masks are densely packed 1bpp rows;
* new-format sprites with the alpha bit set carry an 8bpp alpha mask.

Decoding is done row-by-row from the already-read sprite bytes (no
per-pixel file seeks), using lookup tables for byte expansion and 16bpp
colour conversion, matching the performance approach used by Arcology's
sprite converter.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from typing import Optional

COLOUR_TYPE_RGB = 2
COLOUR_TYPE_PALETTE = 3
COLOUR_TYPE_RGBA = 6

SPRITE_HEADER_SIZE = 44
AREA_HEADER_SIZE = 12

#: Old-format screen modes: mode -> (log2(bits per pixel), x scale, y scale).
#: The scale values give the non-square-pixel correction (90 / scale dpi).
_OLD_MODES = {
    0: (0, 1, 2), 1: (1, 2, 2), 2: (2, 3, 2), 3: (1, 1, 2),
    4: (0, 2, 2), 5: (1, 3, 2), 6: (1, 2, 2), 7: (2, 2, 2),
    8: (1, 1, 2), 9: (2, 2, 2), 10: (3, 3, 2), 11: (1, 1, 2),
    12: (2, 1, 2), 13: (3, 2, 2), 14: (2, 1, 2), 15: (3, 1, 2),
    16: (2, 1, 2), 17: (2, 1, 2), 18: (0, 1, 1), 19: (1, 1, 1),
    20: (2, 1, 1), 21: (3, 1, 1), 22: (2, 0, 1), 23: (0, 1, 1),
    24: (3, 1, 2), 25: (0, 1, 1), 26: (1, 1, 1), 27: (2, 1, 1),
    28: (3, 1, 1), 29: (0, 1, 1), 30: (1, 1, 1), 31: (2, 1, 1),
    33: (0, 1, 2), 34: (1, 1, 2), 35: (2, 1, 2), 36: (3, 1, 2),
    37: (0, 1, 2), 38: (1, 1, 2), 39: (2, 1, 2), 40: (3, 1, 2),
    41: (0, 1, 2), 42: (1, 1, 2), 43: (2, 1, 2), 44: (0, 1, 2),
    45: (1, 1, 2), 46: (2, 1, 2), 47: (3, 2, 2), 48: (2, 2, 1),
    49: (3, 2, 1),
}

#: New-format sprite types (mode word bits 27-30) -> (bpp, pixel format).
_NEW_TYPES = {
    1: (1, "indexed"),
    2: (2, "indexed"),
    3: (4, "indexed"),
    4: (8, "indexed"),
    5: (16, "RGB"),
    6: (32, "RGB"),
    7: (32, "CMYK"),
}

#: Default palettes for indexed sprite depths, as BGR/colour tuples.
_PALETTE_1 = ((255, 255, 255), (0, 0, 0))
_PALETTE_2 = (
    (255, 255, 255), (187, 187, 187), (119, 119, 119), (0, 0, 0),
)
_PALETTE_4 = (
    (255, 255, 255), (221, 221, 221), (187, 187, 187), (153, 153, 153),
    (119, 119, 119), (85, 85, 85), (51, 51, 51), (0, 0, 0),
    (68, 68, 153), (238, 238, 0), (0, 204, 0), (221, 0, 0),
    (238, 238, 187), (85, 136, 0), (255, 187, 0), (0, 187, 255),
)

#: Scale factors used by the default palettes / 16bpp expansion.
_SCALE4 = 17  # 255 / 15
_SCALE5 = 255.0 / 31.0

#: Lazy lookup tables: expanding repeated decoding work once per process.
_BYTE_VALUE_TABLES: dict[int, tuple[tuple[int, ...], ...]] = {}
_RGB555_TABLE: Optional[list[tuple[int, int, int]]] = None


@dataclass
class PngImage:
    """An in-memory description of a PNG image ready to encode/embed."""

    width: int
    height: int
    bit_depth: int
    colour_type: int
    rows: list
    palette: Optional[list[tuple[int, int, int]]] = None
    trns_palette: Optional[list[int]] = None
    trns_colour: Optional[tuple[int, int, int]] = None
    dpi: Optional[tuple[int, int]] = None
    sbit: Optional[tuple[int, ...]] = None


@dataclass(frozen=True)
class _SpriteRecord:
    """A fully parsed single sprite record from a sprite area."""

    name: str
    size: int
    width_words: int
    height: int
    first_bit_used: int
    last_bit_used: int
    width_pixels: int
    image_data: bytes
    mask_data: bytes
    has_mask: bool
    palette: tuple[tuple[int, int, int], ...]
    bpp: int
    data_format: str
    mask_kind: Optional[str]
    mask_bpp: Optional[int]
    new_format: bool
    xdpi: Optional[int]
    ydpi: Optional[int]


def _u32(data: bytes, offset: int) -> int:
    return struct.unpack_from("<I", data, offset)[0]


def _parse_mode(raw_mode: int):
    """Decode a sprite mode word into (bpp, format, new_format, mask_kind,
    xdpi, ydpi), or None for an unsupported mode."""
    # New-format mode words have a non-zero sprite type in bits 27-30.
    sprite_type = (raw_mode >> 27) & 0x0F
    if sprite_type == 0:
        base_mode = raw_mode & 0x3F  # ignore shadow-screen bit etc.
        info = _OLD_MODES.get(base_mode)
        if info is None:
            return None
        log2bpp, xscale, yscale = info
        bpp = 1 << log2bpp
        xdpi = int(90 / xscale) if xscale else None
        ydpi = int(90 / yscale) if yscale else None
        return bpp, "indexed", False, "1bpp", xdpi, ydpi

    type_info = _NEW_TYPES.get(sprite_type)
    if type_info is None:
        return None
    bpp, data_format = type_info
    has_alpha = bool(raw_mode & 0x80000000)
    xdpi = (raw_mode >> 1) & 0x1FFF
    ydpi = (raw_mode >> 14) & 0x1FFF
    mask_kind = "alpha" if has_alpha else "1bpp"
    return bpp, data_format, True, mask_kind, xdpi, ydpi


def _parse_palette(
    data: bytes, offset: int, length: int
) -> Optional[tuple[tuple[int, int, int], ...]]:
    """Decode the 8-byte BGR0 palette entries following a sprite header."""
    if length % 8 != 0:
        return None
    entries = []
    for index in range(length // 8):
        word1, _word2 = struct.unpack_from("<II", data, offset + index * 8)
        entries.append(
            ((word1 >> 8) & 0xFF, (word1 >> 16) & 0xFF, (word1 >> 24) & 0xFF)
        )
    return tuple(entries)


def _effective_palette(
    palette: tuple[tuple[int, int, int], ...], bpp: int
) -> tuple[tuple[int, int, int], ...]:
    """Resolve an indexed sprite's palette, expanding partial 8bpp palettes
    and falling back to the standard RISC OS palettes when none is stored."""
    if palette:
        if bpp == 8 and len(palette) in (16, 64):
            # RISC OS stores only the first 16 (or 64) entries and expands the
            # remaining entries algorithmically from them.
            expanded = list(palette)
            stride = len(palette)
            for j in range(stride, 256, stride):
                for i in range(stride):
                    red, green, blue = palette[i]
                    index = j + i
                    r = (((index & 0x10) >> 1) | (red >> 4)) * _SCALE4
                    g = (
                        ((index & 0x40) >> 3)
                        | ((index & 0x20) >> 3)
                        | (green >> 4)
                    ) * _SCALE4
                    b = (((index & 0x80) >> 4) | (blue >> 4)) * _SCALE4
                    expanded.append(
                        (min(255, int(r)), min(255, int(g)), min(255, int(b)))
                    )
            return tuple(expanded)
        return palette

    if bpp == 1:
        return _PALETTE_1
    if bpp == 2:
        return _PALETTE_2
    if bpp == 4:
        return _PALETTE_4
    if bpp == 8:
        # Standard VIDC 256-colour palette, generated by the bit-interleave
        # formula used by RISC OS.
        entries = []
        for value in range(256):
            red = ((value & 0x10) >> 1) | (value & 7)
            green = (
                ((value & 0x40) >> 3) | ((value & 0x20) >> 3) | (value & 3)
            )
            blue = ((value & 0x80) >> 4) | ((value & 8) >> 1) | (value & 3)
            entries.append(
                (
                    int(red * _SCALE4),
                    int(green * _SCALE4),
                    int(blue * _SCALE4),
                )
            )
        return tuple(entries)
    return ()


def _parse_sprite(data: bytes, offset: int) -> Optional[_SpriteRecord]:
    """Parse one sprite record at *offset*, returning None if malformed."""
    if offset + SPRITE_HEADER_SIZE > len(data):
        return None
    size = _u32(data, offset)
    if size < SPRITE_HEADER_SIZE or offset + size > len(data):
        return None
    name = data[offset + 4 : offset + 16].split(b"\0", 1)[0].decode("latin-1")
    stored_width_words = _u32(data, offset + 16)
    stored_height = _u32(data, offset + 20)
    first_bit_used = _u32(data, offset + 24)
    last_bit_used = _u32(data, offset + 28)
    image_offset = _u32(data, offset + 32)
    mask_offset = _u32(data, offset + 36)
    raw_mode = _u32(data, offset + 40)

    if image_offset < SPRITE_HEADER_SIZE or image_offset > size:
        return None
    if mask_offset < image_offset or mask_offset > size:
        return None
    mode = _parse_mode(raw_mode)
    if mode is None:
        return None
    bpp, data_format, new_format, mask_kind, xdpi, ydpi = mode
    width_words = stored_width_words + 1
    height = stored_height + 1

    palette_length = image_offset - SPRITE_HEADER_SIZE
    palette = _parse_palette(data, offset + SPRITE_HEADER_SIZE, palette_length)
    if palette is None:
        return None

    used_bits = width_words * 32 - first_bit_used - (31 - last_bit_used)
    if used_bits <= 0 or used_bits % bpp != 0:
        return None
    width_pixels = used_bits // bpp

    has_mask = mask_offset != image_offset
    image_end = mask_offset if has_mask else size
    image_data = data[offset + image_offset : offset + image_end]
    mask_data = data[offset + mask_offset : offset + size] if has_mask else b""
    if len(image_data) < height * width_words * 4:
        return None
    if has_mask and image_data is not None:
        mask_kind = mask_kind if new_format else "1bpp"
        mask_bpp = bpp if not new_format else (8 if mask_kind == "alpha" else 1)

    return _SpriteRecord(
        name=name,
        size=size,
        width_words=width_words,
        height=height,
        first_bit_used=first_bit_used,
        last_bit_used=last_bit_used,
        width_pixels=width_pixels,
        image_data=image_data,
        mask_data=mask_data,
        has_mask=has_mask,
        palette=palette,
        bpp=bpp,
        data_format=data_format,
        mask_kind=mask_kind if has_mask else None,
        mask_bpp=mask_bpp if has_mask else None,
        new_format=new_format,
        xdpi=xdpi,
        ydpi=ydpi,
    )


def _first_sprite(data: bytes) -> Optional[_SpriteRecord]:
    """Extract the first sprite from a sprite-area byte blob."""
    if len(data) < AREA_HEADER_SIZE:
        return None
    sprite_count = _u32(data, 0)
    first_offset = _u32(data, 4) - 4
    if sprite_count == 0 or first_offset < AREA_HEADER_SIZE:
        return None
    if first_offset >= len(data):
        return None
    return _parse_sprite(data, first_offset)


def _byte_values_table(bpp: int) -> tuple[tuple[int, ...], ...]:
    """Map each byte to its LSB-first pixel values for bpp 1/2/4/8."""
    table = _BYTE_VALUE_TABLES.get(bpp)
    if table is not None:
        return table
    per_byte = 8 // bpp
    mask = (1 << bpp) - 1
    values = []
    for byte in range(256):
        values.append(
            tuple((byte >> (index * bpp)) & mask for index in range(per_byte))
        )
    table = tuple(values)
    _BYTE_VALUE_TABLES[bpp] = table
    return table


def _extract_values(
    row: bytes, first_bit_used: int, count: int, bpp: int
) -> list[int]:
    """Extract *count* little-endian pixel values from one sprite row."""
    if count <= 0:
        return []
    if bpp in (1, 2, 4, 8) and first_bit_used % 8 == 0:
        offset = first_bit_used // 8
        if bpp == 8:
            return list(row[offset : offset + count])
        table = _byte_values_table(bpp)
        per_byte = 8 // bpp
        needed = (count + per_byte - 1) // per_byte
        values = []
        for byte in row[offset : offset + needed]:
            values.extend(table[byte])
        return values[:count]

    # Generic bit extraction for unusual non-byte-aligned first-bit offsets.
    mask = (1 << bpp) - 1
    values = []
    bit_pos = first_bit_used
    for _ in range(count):
        byte_pos = bit_pos >> 3
        shift = bit_pos & 7
        word = row[byte_pos] | (row[byte_pos + 1] << 8 if byte_pos + 1 < len(row) else 0)
        values.append((word >> shift) & mask)
        bit_pos += bpp
    return values


def _extract_words(row: bytes, width_words: int) -> tuple[int, ...]:
    return struct.unpack_from("<%dI" % width_words, row, 0)


def _rgb555_table() -> list[tuple[int, int, int]]:
    """Lazy 5:5:5 -> 8:8:8 expansion table for 16bpp sprite pixels."""
    global _RGB555_TABLE
    if _RGB555_TABLE is None:
        table = []
        for value in range(0x8000):
            r = (value & 31) << 3
            g = ((value >> 5) & 31) << 3
            b = ((value >> 10) & 31) << 3
            r |= r >> 5
            g |= g >> 5
            b |= b >> 5
            table.append((r, g, b))
        _RGB555_TABLE = table
    return _RGB555_TABLE


def _cmyk_to_rgb(cyan: int, magenta: int, yellow: int, black: int):
    # Each ink subtracts from its complementary channel; black darkens all
    # three, clamped at zero.
    return (
        255 - min(255, cyan + black),
        255 - min(255, magenta + black),
        255 - min(255, yellow + black),
    )


def _decode_pixels(sprite: _SpriteRecord):
    """Decode image bytes into rows of palette indices or RGB tuples."""
    bpp = sprite.bpp
    row_words = sprite.width_words
    row_length = row_words * 4
    width = sprite.width_pixels
    height = sprite.height
    rows = []

    if sprite.data_format in ("indexed", "monochrome"):
        for y in range(height):
            row = sprite.image_data[y * row_length : (y + 1) * row_length]
            rows.append(_extract_values(row, sprite.first_bit_used, width, bpp))
        return rows, "indexed"

    if sprite.data_format == "RGB":
        if bpp == 32:
            for y in range(height):
                row = sprite.image_data[y * row_length : (y + 1) * row_length]
                words = _extract_words(row, row_words)
                start = sprite.first_bit_used // 32
                rows.append(
                    [
                        (value & 0xFF, (value >> 8) & 0xFF, (value >> 16) & 0xFF)
                        for value in words[start : start + width]
                    ]
                )
        elif bpp == 16:
            table = _rgb555_table()
            for y in range(height):
                row = sprite.image_data[y * row_length : (y + 1) * row_length]
                words = _extract_words(row, row_words)
                values = []
                for word in words:
                    values.append(word & 0xFFFF)
                    values.append((word >> 16) & 0xFFFF)
                start = sprite.first_bit_used // 16
                rows.append([table[value & 0x7FFF] for value in values[start : start + width]])
        else:
            raise ValueError(f"unsupported RGB sprite depth {bpp}")
        return rows, "rgb"

    if sprite.data_format == "CMYK":
        for y in range(height):
            row = sprite.image_data[y * row_length : (y + 1) * row_length]
            words = _extract_words(row, row_words)
            rows.append(
                [
                    _cmyk_to_rgb(
                        value & 0xFF,
                        (value >> 8) & 0xFF,
                        (value >> 16) & 0xFF,
                        (value >> 24) & 0xFF,
                    )
                    for value in words[:width]
                ]
            )
        return rows, "rgb"

    raise ValueError(f"unsupported sprite data format {sprite.data_format}")


def _decode_mask(sprite: _SpriteRecord):
    """Decode the sprite mask into rows of 0/255 alpha values, or None."""
    if not sprite.has_mask or sprite.mask_kind is None:
        return None
    width = sprite.width_pixels
    height = sprite.height
    mask = sprite.mask_data
    rows = []

    if sprite.mask_kind == "alpha":
        # New-format alpha masks are 8bpp rows padded to whole words.
        row_words = (width * 8 + 31) // 32
        row_length = row_words * 4
        if len(mask) < height * row_length:
            return None
        for y in range(height):
            row = mask[y * row_length : (y + 1) * row_length]
            rows.append(_extract_values(row, 0, width, 8))
        return rows

    if sprite.new_format:
        # New-format classic masks are densely packed 1bpp rows.
        row_words = (width + 31) // 32
        row_length = row_words * 4
        if len(mask) < height * row_length:
            return None
        for y in range(height):
            row = mask[y * row_length : (y + 1) * row_length]
            values = _extract_values(row, 0, width, 1)
            rows.append([255 if value else 0 for value in values])
        return rows

    # Old-format masks use the image's own bpp and row layout.
    row_length = sprite.width_words * 4
    if len(mask) < height * row_length:
        return None
    for y in range(height):
        row = mask[y * row_length : (y + 1) * row_length]
        values = _extract_values(row, sprite.first_bit_used, width, sprite.bpp)
        rows.append([255 if value else 0 for value in values])
    return rows


def _palette_list(sprite: _SpriteRecord):
    """Return the resolved palette as a list of RGB tuples, padded to the
    sprite's palette size."""
    palette = list(_effective_palette(sprite.palette, sprite.bpp))
    size = 1 << sprite.bpp if sprite.bpp and sprite.bpp <= 8 else len(palette)
    if len(palette) < size:
        palette.extend([(0, 0, 0)] * (size - len(palette)))
    return palette[:size]


def _find_unused_index(size: int, used: set[int]) -> Optional[int]:
    for index in range(size):
        if index not in used:
            return index
    return None


def _find_unused_colour_cell(pixels: list[list[tuple[int, int, int]]], mask) -> Optional[tuple[int, int, int]]:
    """Find an unused 4-bit RGB cube cell for a transparent colour key."""
    used = set()
    for pixel_row, mask_row in zip(pixels, mask):
        for (r, g, b), alpha in zip(pixel_row, mask_row):
            if alpha:
                used.add((r >> 4, g >> 4, b >> 4))
    for r in range(16):
        for g in range(16):
            for b in range(16):
                if (r, g, b) not in used:
                    return (r << 4, g << 4, b << 4)
    return None


def _build_indexed(
    sprite: _SpriteRecord,
    pixels: list[list[int]],
    mask,
) -> PngImage:
    palette = _palette_list(sprite)
    bpp = sprite.bpp
    if mask is None:
        return PngImage(
            sprite.width_pixels, sprite.height, bpp, COLOUR_TYPE_PALETTE,
            [list(row) for row in pixels], palette=palette,
        )
    if sprite.mask_kind == "alpha":
        rows = [
            [(*palette[index], alpha) for index, alpha in zip(pixel_row, mask_row)]
            for pixel_row, mask_row in zip(pixels, mask)
        ]
        return PngImage(sprite.width_pixels, sprite.height, 8, COLOUR_TYPE_RGBA, rows)

    # Classic 1bpp mask: transparent pixels become index 0; a visible pixel
    # using the same index 0 must be remapped to a free colour-key index.
    used = {
        index
        for pixel_row, mask_row in zip(pixels, mask)
        for index, alpha in zip(pixel_row, mask_row)
        if alpha
    }
    size = 1 << bpp
    key = _find_unused_index(size, used)
    if key is not None:
        new_palette = list(palette)
        new_palette[key] = palette[0]
        rows = [
            [0 if not alpha else (key if index == 0 else index)
             for index, alpha in zip(pixel_row, mask_row)]
            for pixel_row, mask_row in zip(pixels, mask)
        ]
        trns = [0] + [255] * (size - 1)
        return PngImage(
            sprite.width_pixels, sprite.height, bpp, COLOUR_TYPE_PALETTE,
            rows, palette=new_palette, trns_palette=trns,
        )

    if bpp < 8:
        new_bpp = bpp * 2
        new_size = 1 << new_bpp
        new_palette = palette + [(0, 0, 0)] * (new_size - size)
        new_palette[size] = palette[0]
        rows = [
            [0 if not alpha else (size if index == 0 else index)
             for index, alpha in zip(pixel_row, mask_row)]
            for pixel_row, mask_row in zip(pixels, mask)
        ]
        trns = [0] + [255] * (new_size - 1)
        return PngImage(
            sprite.width_pixels, sprite.height, new_bpp, COLOUR_TYPE_PALETTE,
            rows, palette=new_palette, trns_palette=trns,
        )

    # 8bpp with every palette index in use: promote to true colour + alpha.
    rows = [
        [(*palette[index], 255 if alpha else 0)
         for index, alpha in zip(pixel_row, mask_row)]
        for pixel_row, mask_row in zip(pixels, mask)
    ]
    return PngImage(sprite.width_pixels, sprite.height, 8, COLOUR_TYPE_RGBA, rows)


def _build_rgb(sprite: _SpriteRecord, pixels, mask) -> PngImage:
    if mask is None:
        return PngImage(
            sprite.width_pixels, sprite.height, 8, COLOUR_TYPE_RGB,
            [list(row) for row in pixels],
        )
    if sprite.mask_kind == "alpha":
        rows = [
            [(r, g, b, alpha) for (r, g, b), alpha in zip(pixel_row, mask_row)]
            for pixel_row, mask_row in zip(pixels, mask)
        ]
        return PngImage(sprite.width_pixels, sprite.height, 8, COLOUR_TYPE_RGBA, rows)

    # CMYK sprites are promoted to RGBA directly; RGB sprites first try a
    # colour-key cell (the same strategy as ConvertPNG/Arcology).
    key = None if sprite.data_format == "CMYK" else _find_unused_colour_cell(pixels, mask)
    if key is not None:
        rows = [
            [pixel if alpha else key for pixel, alpha in zip(pixel_row, mask_row)]
            for pixel_row, mask_row in zip(pixels, mask)
        ]
        return PngImage(
            sprite.width_pixels, sprite.height, 8, COLOUR_TYPE_RGB,
            rows, trns_colour=key,
        )
    rows = [
        [(r, g, b, 255 if alpha else 0)
         for (r, g, b), alpha in zip(pixel_row, mask_row)]
        for pixel_row, mask_row in zip(pixels, mask)
    ]
    return PngImage(sprite.width_pixels, sprite.height, 8, COLOUR_TYPE_RGBA, rows)


def sprite_area_to_png_image(data: bytes) -> Optional[PngImage]:
    """Decode the first sprite in a RISC OS sprite-area byte blob into the
    in-memory PngImage form used by the HTML and PDF converters.  Returns
    None if the data isn't a decodable sprite area."""
    try:
        sprite = _first_sprite(data)
        if sprite is None:
            return None
        pixels, kind = _decode_pixels(sprite)
        mask = _decode_mask(sprite)
        if kind == "indexed":
            image = _build_indexed(sprite, pixels, mask)
        else:
            image = _build_rgb(sprite, pixels, mask)
        if sprite.xdpi and sprite.ydpi:
            image.dpi = (
                round(sprite.xdpi / 0.0254),
                round(sprite.ydpi / 0.0254),
            )
        if sprite.bpp == 16:
            image.sbit = (5, 5, 5, 8) if image.colour_type == COLOUR_TYPE_RGBA else (5, 5, 5)
        return image
    except Exception:
        return None


def sprite_area_to_png(data: bytes) -> Optional[bytes]:
    """The first sprite in *data* as standalone PNG bytes, or None."""
    image = sprite_area_to_png_image(data)
    if image is None:
        return None
    try:
        return encode_png(image)
    except Exception:
        return None


def _pack_scanline(row, colour_type: int, bit_depth: int) -> bytes:
    """Pack one decoded row into PNG scanline bytes (MSB-first for <8bpp)."""
    if colour_type == COLOUR_TYPE_PALETTE and bit_depth < 8:
        per_byte = 8 // bit_depth
        out = bytearray()
        for start in range(0, len(row), per_byte):
            chunk = row[start : start + per_byte]
            byte = 0
            for position, value in enumerate(chunk):
                shift = 8 - bit_depth * (position + 1)
                byte |= (value & ((1 << bit_depth) - 1)) << shift
            out.append(byte)
        return bytes(out)
    if colour_type == COLOUR_TYPE_PALETTE:
        return bytes(row)
    if colour_type == COLOUR_TYPE_RGB:
        out = bytearray()
        for red, green, blue in row:
            out.extend((red, green, blue))
        return bytes(out)
    if colour_type == COLOUR_TYPE_RGBA:
        out = bytearray()
        for red, green, blue, alpha in row:
            out.extend((red, green, blue, alpha))
        return bytes(out)
    raise ValueError(f"unsupported PNG colour type: {colour_type}")


def raw_scanline_bytes(image: PngImage) -> bytes:
    """Return the image's raw scanline bytes (no PNG filter/chunk framing)."""
    raw = bytearray()
    for row in image.rows:
        raw.extend(_pack_scanline(row, image.colour_type, image.bit_depth))
    return bytes(raw)


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + tag
        + payload
        + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
    )


def encode_png(image: PngImage) -> bytes:
    """Encode a PngImage into a standalone PNG file."""
    parts = [b"\x89PNG\r\n\x1a\n"]
    parts.append(
        _png_chunk(
            b"IHDR",
            struct.pack(
                ">IIBBBBB",
                image.width,
                image.height,
                image.bit_depth,
                image.colour_type,
                0,
                0,
                0,
            ),
        )
    )
    if image.palette is not None:
        palette = b"".join(struct.pack("BBB", *colour) for colour in image.palette)
        parts.append(_png_chunk(b"PLTE", palette))
    if image.trns_palette is not None:
        parts.append(_png_chunk(b"tRNS", bytes(image.trns_palette)))
    elif image.trns_colour is not None:
        parts.append(_png_chunk(b"tRNS", struct.pack(">HHH", *image.trns_colour)))
    if image.dpi is not None:
        x_ppu, y_ppu = image.dpi
        parts.append(_png_chunk(b"pHYs", struct.pack(">IIB", x_ppu, y_ppu, 1)))
    if image.sbit is not None:
        parts.append(_png_chunk(b"sBIT", bytes(image.sbit)))

    raw = bytearray()
    for row in image.rows:
        raw.append(0)  # PNG filter type 0 (None)
        raw.extend(_pack_scanline(row, image.colour_type, image.bit_depth))
    parts.append(_png_chunk(b"IDAT", zlib.compress(bytes(raw), 9)))
    parts.append(_png_chunk(b"IEND", b""))
    return b"".join(parts)
