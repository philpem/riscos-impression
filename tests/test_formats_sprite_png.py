"""Tests for the native RISC OS Sprite pixel decoder and PNG encoder."""

import struct
import zlib

from riscos_impression.formats.sprite_png import (
    COLOUR_TYPE_PALETTE,
    COLOUR_TYPE_RGB,
    COLOUR_TYPE_RGBA,
    encode_png,
    raw_scanline_bytes,
    sprite_area_to_png,
    sprite_area_to_png_image,
)
from tests.fixtures.sprite_builders import (
    build_sprite_record,
    new_mode,
    wrap_sprite_area,
)


def _decode_png_rows(png: bytes):
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    offset = 8
    chunks = {}
    while offset < len(png):
        length = struct.unpack_from(">I", png, offset)[0]
        tag = png[offset + 4 : offset + 8]
        data = png[offset + 8 : offset + 8 + length]
        crc = struct.unpack_from(">I", png, offset + 8 + length)[0]
        assert crc == (zlib.crc32(tag + data) & 0xFFFFFFFF)
        chunks.setdefault(tag, []).append(data)
        offset += 12 + length
        if tag == b"IEND":
            break
    width, height, depth, colour_type, _, _, _ = struct.unpack(
        ">IIBBBBB", chunks[b"IHDR"][0]
    )
    raw = zlib.decompress(b"".join(chunks[b"IDAT"]))
    channels = {COLOUR_TYPE_PALETTE: 1, COLOUR_TYPE_RGB: 3, COLOUR_TYPE_RGBA: 4}[colour_type]
    row_bytes = (width * depth + 7) // 8 if colour_type == COLOUR_TYPE_PALETTE and depth < 8 else width * channels
    rows = []
    pos = 0
    for _ in range(height):
        assert raw[pos] == 0
        row = raw[pos + 1 : pos + 1 + row_bytes]
        pos += 1 + row_bytes
        if colour_type == COLOUR_TYPE_PALETTE:
            if depth < 8:
                per_byte = 8 // depth
                values = []
                for byte in row:
                    for index in range(per_byte):
                        shift = 8 - depth * (index + 1)
                        values.append((byte >> shift) & ((1 << depth) - 1))
                rows.append(values[:width])
            else:
                rows.append(list(row))
        else:
            rows.append([tuple(row[i : i + channels]) for i in range(0, len(row), channels)])
    return (width, height, depth, colour_type), chunks, rows


def test_indexed_sprite_with_palette_and_no_mask():
    colours = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)]
    record = build_sprite_record(
        mode=new_mode(2),
        width=4,
        height=2,
        bpp=2,
        palette=colours,
        pixels=[[0, 1, 2, 3], [3, 2, 1, 0]],
    )
    image = sprite_area_to_png_image(wrap_sprite_area(record))
    assert image is not None
    assert image.colour_type == COLOUR_TYPE_PALETTE
    assert image.bit_depth == 2
    assert image.palette == colours
    assert image.rows == [[0, 1, 2, 3], [3, 2, 1, 0]]

    info, chunks, rows = _decode_png_rows(encode_png(image))
    assert info == (4, 2, 2, COLOUR_TYPE_PALETTE)
    assert rows == image.rows
    assert chunks[b"PLTE"][0] == b"\xff\x00\x00\x00\xff\x00\x00\x00\xff\xff\xff\xff"


def test_32bpp_rgb_with_alpha_mask_becomes_rgba():
    pixels = [[(10, 20, 30), (40, 50, 60)]]
    mask = [[0, 255]]
    record = build_sprite_record(
        mode=new_mode(6, alpha=True),
        width=2,
        height=1,
        bpp=32,
        pixels=pixels,
        mask=mask,
        mask_bpp=8,
        data_format="RGB",
    )
    image = sprite_area_to_png_image(wrap_sprite_area(record))
    assert image is not None
    assert image.colour_type == COLOUR_TYPE_RGBA
    assert image.rows == [[(10, 20, 30, 0), (40, 50, 60, 255)]]


def test_16bpp_rgb_expands_5bit_channels():
    pixels = [[(255, 0, 0), (0, 255, 0), (0, 0, 255)]]
    record = build_sprite_record(
        mode=new_mode(5),
        width=3,
        height=1,
        bpp=16,
        pixels=pixels,
        data_format="RGB",
    )
    image = sprite_area_to_png_image(wrap_sprite_area(record))
    assert image is not None
    assert image.colour_type == COLOUR_TYPE_RGB
    assert image.rows == [[(255, 0, 0), (0, 255, 0), (0, 0, 255)]]
    assert image.sbit == (5, 5, 5)


def test_classic_mask_uses_unused_palette_index_as_colour_key():
    colours = [(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255)]
    record = build_sprite_record(
        mode=new_mode(2),
        width=2,
        height=1,
        bpp=2,
        palette=colours,
        pixels=[[0, 1]],
        mask=[[255, 0]],
        mask_bpp=1,
    )
    image = sprite_area_to_png_image(wrap_sprite_area(record))
    assert image is not None
    assert image.colour_type == COLOUR_TYPE_PALETTE
    # Index 1 was unused by any opaque pixel, so it becomes the colour key;
    # the visible index-0 pixel is remapped onto that key.
    assert image.rows == [[1, 0]]
    assert image.trns_palette is not None
    assert image.trns_palette[0] == 0


def test_old_format_default_palette_decodes():
    # Mode 9 is a 4bpp old-format screen mode with the standard 16-colour
    # desktop palette when no explicit palette is stored.
    record = build_sprite_record(
        mode=9,
        width=2,
        height=1,
        bpp=4,
        palette=None,
        pixels=[[0, 15]],
    )
    image = sprite_area_to_png_image(wrap_sprite_area(record))
    assert image is not None
    assert image.colour_type == COLOUR_TYPE_PALETTE
    assert image.palette[0] == (255, 255, 255)
    assert image.palette[15] == (0, 187, 255)
    assert raw_scanline_bytes(image) == b"\x0f"


def test_cmyk_sprite_converts_to_rgb():
    # 32bpp CMYK word bytes are cyan, magenta, yellow, black; the builder's
    # three-byte pixel tuple writes 0, 0, 255, 0 (pure yellow ink), which
    # removes blue and leaves red+green.
    record = build_sprite_record(
        mode=new_mode(7),
        width=1,
        height=1,
        bpp=32,
        pixels=[[(0, 0, 255)]],
        data_format="RGB",
    )
    image = sprite_area_to_png_image(wrap_sprite_area(record))
    assert image is not None
    assert image.rows == [[(255, 255, 0)]]


def test_malformed_sprite_returns_none():
    assert sprite_area_to_png_image(b"") is None
    assert sprite_area_to_png_image(b"\x00" * 12) is None
    assert sprite_area_to_png(b"not a sprite") is None


def test_sprite_area_to_png_is_valid_png():
    record = build_sprite_record(
        mode=new_mode(4),
        width=1,
        height=1,
        bpp=8,
        palette=[(255, 0, 0)],
        pixels=[[0]],
    )
    png = sprite_area_to_png(wrap_sprite_area(record))
    assert png is not None
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
