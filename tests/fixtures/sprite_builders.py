"""Small byte-level builders for synthetic RISC OS sprite areas used by
the native sprite decoding tests."""

from __future__ import annotations

import struct

SPRITE_HEADER_SIZE = 44
AREA_HEADER_SIZE = 12


def _pack_palette(colours: list[tuple[int, int, int]]) -> bytes:
    """Pack RGB tuples as RISC OS 8-byte BGR0 palette entries."""
    out = bytearray()
    for red, green, blue in colours:
        word = (red << 8) | (green << 16) | (blue << 24)
        out += struct.pack("<II", word, word)
    return bytes(out)


def _pack_rows(rows: list[list[int]], bpp: int, width_words: int) -> bytes:
    """Pack integer pixel rows LSB-first into word-aligned sprite rows."""
    out = bytearray()
    for row in rows:
        word = 0
        bit_offset = 0
        for value in row:
            word |= (value & ((1 << bpp) - 1)) << bit_offset
            bit_offset += bpp
            if bit_offset == 32:
                out += struct.pack("<I", word)
                word = 0
                bit_offset = 0
        if bit_offset:
            out += struct.pack("<I", word)
        while len(out) % (width_words * 4):
            out.append(0)
    return bytes(out)


def _pack_rgb_rows(rows: list[list[tuple[int, int, int]]], width_words: int, bpp: int) -> bytes:
    out = bytearray()
    for row in rows:
        if bpp == 32:
            for red, green, blue in row:
                out += struct.pack("<I", red | (green << 8) | (blue << 16))
        elif bpp == 16:
            for red, green, blue in row:
                value = (red >> 3) | ((green >> 3) << 5) | ((blue >> 3) << 10)
                out += struct.pack("<H", value)
        row_bytes = width_words * 4
        while len(out) % row_bytes:
            out.append(0)
    return bytes(out)


def _pack_mask_rows(rows: list[list[int]], width_words: int, bpp: int) -> bytes:
    out = bytearray()
    for row in rows:
        if bpp == 8:
            out += bytes(value & 0xFF for value in row)
        else:
            word = 0
            bit_offset = 0
            mask = (1 << bpp) - 1
            for value in row:
                word |= (value & mask) << bit_offset
                bit_offset += bpp
                if bit_offset >= 32:
                    out += struct.pack("<I", word)
                    word = 0
                    bit_offset = 0
            if bit_offset:
                out += struct.pack("<I", word)
        row_bytes = width_words * 4
        while len(out) % row_bytes:
            out.append(0)
    return bytes(out)


def build_sprite_record(
    *,
    name: str = "Sprite",
    mode: int,
    width: int,
    height: int,
    bpp: int,
    palette: list[tuple[int, int, int]] | None = None,
    pixels: list | None = None,
    mask: list[list[int]] | None = None,
    mask_bpp: int = 1,
    data_format: str = "indexed",
    dpi: tuple[int, int] | None = None,
) -> bytes:
    """Build one native sprite record (header + optional palette + image +
    optional mask).  *mode* is the raw sprite mode word."""
    pixels = pixels or [[0] * width for _ in range(height)]
    palette_bytes = _pack_palette(palette) if palette else b""
    width_bits = width * bpp
    width_words = (width_bits + 31) // 32
    first_bit = 0
    last_bit = (width_bits - 1) % 32 if width_bits % 32 else 31

    if data_format == "indexed":
        image = _pack_rows(pixels, bpp, width_words)
    else:
        image = _pack_rgb_rows(pixels, width_words, bpp)
    if mask is None:
        mask_bytes = b""
    else:
        mask_width_words = (width * mask_bpp + 31) // 32
        mask_bytes = _pack_mask_rows(mask, mask_width_words, mask_bpp)
    image_offset = SPRITE_HEADER_SIZE + len(palette_bytes)
    mask_offset = image_offset + len(image)
    size = SPRITE_HEADER_SIZE + len(palette_bytes) + len(image) + len(mask_bytes)

    header = bytearray(SPRITE_HEADER_SIZE)
    struct.pack_into("<I", header, 0, size)
    name_bytes = name.encode("latin-1")[:12].ljust(12, b"\x00")
    header[4:16] = name_bytes
    struct.pack_into("<I", header, 16, width_words - 1)
    struct.pack_into("<I", header, 20, height - 1)
    struct.pack_into("<I", header, 24, first_bit)
    struct.pack_into("<I", header, 28, last_bit)
    struct.pack_into("<I", header, 32, image_offset)
    struct.pack_into("<I", header, 36, mask_offset if mask is not None else image_offset)
    struct.pack_into("<I", header, 40, mode)
    return bytes(header) + palette_bytes + image + mask_bytes


def wrap_sprite_area(record: bytes) -> bytes:
    """Wrap one sprite record in a 12-byte on-disk sprite-area header."""
    first_offset = AREA_HEADER_SIZE + 4
    free_offset = first_offset + len(record)
    return struct.pack("<III", 1, first_offset, free_offset) + record


def new_mode(sprite_type: int, *, alpha: bool = False, xdpi: int = 90, ydpi: int = 90) -> int:
    """Build a new-format sprite mode word."""
    mode = (sprite_type & 0x0F) << 27
    if alpha:
        mode |= 0x80000000
    mode |= (xdpi & 0x1FFF) << 1
    mode |= (ydpi & 0x1FFF) << 14
    return mode
