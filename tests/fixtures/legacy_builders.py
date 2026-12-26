"""Byte-level builders for small synthetic legacy (v20/v22) Impression
directory-mode documents used by the legacy-loader tests."""

from __future__ import annotations

import struct

from tests.fixtures.builders import build_frame_common_body, build_style_record, build_style_table

LEGACY_HEADER_SIZE = 0x118


def _legacy_header(
    *,
    version: int,
    stylebase: int,
    borders: int,
    mapping: int,
    content_table: int,
    master_pages: int,
    end_master_pages: int,
    chapter_pages: int,
    end_chapter_pages: int,
    content: int,
    oldname: str = "TestDoc",
) -> bytes:
    data = bytearray(LEGACY_HEADER_SIZE)
    struct.pack_into("<I", data, 4, 0x12345678)
    struct.pack_into("<I", data, 8, version)
    if version == 14:
        # v14 has a shorter offset table and duplicate words for the shared
        # mapping/content/master/chapter regions; write both duplicates.
        offsets = {
            0x0B0: stylebase,
            0x0D4: mapping,
            0x0D8: mapping,
            0x0DC: content_table,
            0x0E0: content_table,
            0x0E4: master_pages,
            0x0E8: master_pages,
            0x0EC: chapter_pages,
            0x0F0: chapter_pages,
            0x0F8: content,
        }
        name_offset = 0xFC
    else:
        offsets = {
            0x0B0: stylebase,
            0x0C4: borders,
            0x0E4: mapping,
            0x0EC: content_table,
            0x0F4: master_pages,
            0x0FC: end_master_pages,
            0x100: chapter_pages,
            0x104: end_chapter_pages,
            0x108: content,
        }
        name_offset = 0x10C
    for offset, value in offsets.items():
        struct.pack_into("<I", data, offset, value)
    name = oldname.encode("latin-1")[:12]
    data[name_offset : name_offset + len(name)] = name
    return bytes(data)


def _legacy_block(block_type: int, body: bytes, next_type: int = 0) -> bytes:
    """Build one legacy content/page block: a length/type header word, a
    word-aligned body, and a matching terminator whose low byte carries the
    following block's type."""
    if len(body) % 4:
        body = body + bytes(4 - (len(body) % 4))
    total_length = 4 + len(body) + 4
    start_word = (total_length << 8) | (block_type & 0xFF)
    end_word = (start_word & 0xFFFFFF00) | (next_type & 0xFF)
    return struct.pack("<I", start_word) + body + struct.pack("<I", end_word)


def build_legacy_story_blocks(line_contents: "list[bytes] | bytes") -> bytes:
    """Build a minimal legacy block chain from one or more line contents.

    A ``bytes`` argument is treated as a single line, preserving the
    original single-line helper behaviour.  Multiple lines become a
    non-trailing block (continued wrapped line) followed by a trailing
    block, mirroring how the format stores paragraphs over several blocks.
    """
    if isinstance(line_contents, (bytes, bytearray)):
        line_contents = [bytes(line_contents)]
    setup_body = struct.pack("<III", 0, 0, 0)
    blocks = bytearray(_legacy_block(0x02, setup_body, next_type=0x05))
    for index, text in enumerate(line_contents):
        text_bytes = text + bytes((-len(text)) % 4)
        # The first 16 bytes of a legacy text-line body hold line geometry;
        # the zeroed placeholder is ignored by the text extraction parser.
        line_body = bytes(16) + text_bytes
        last = index == len(line_contents) - 1
        block_type = 0x25 if last else 0x05
        next_type = 0x01 if last else 0x05
        blocks += _legacy_block(block_type, line_body, next_type=next_type)
    blocks += _legacy_block(0x01, b"", next_type=0)
    return bytes(blocks)


def _legacy_story_blocks(text: bytes) -> bytes:
    """Build a minimal block chain: frame setup, one text line containing
    *text*, and an end-of-content marker."""
    return build_legacy_story_blocks(text)


def build_legacy_document(
    *,
    version: int = 22,
    story_text: str = "Hello from a legacy Impression document.",
    empty_mapping_markers: int = 0,
) -> tuple[bytes, dict[str, bytes]]:
    """Return ``(docdata_bytes, {relative_path: bytes})`` for a tiny
    directory-mode legacy document with one chapter, one page and one
    text frame."""
    style_record = build_style_record(
        is_body_text=True,
        name="BodyText",
        font_style_name="Homerton.Medium",
        values={"font_size": 200},
    )
    if version == 14:
        # v14 omits the two unknown words at header offsets 12/16, shifting
        # the key/flags word and name earlier by eight bytes.
        style_record = (
            style_record[0:12]
            + style_record[20:24]
            + style_record[24:56]
            + style_record[56:]
        )
    # The style table's slot-0 offset is relative to the table start;
    # build_style_table already lays it out with the record after the
    # 255-entry offset array.
    style_table = build_style_table({0: style_record})
    stylebase = LEGACY_HEADER_SIZE
    style_end = stylebase + len(style_table)

    story_bytes = (
        story_text.encode("latin-1") if isinstance(story_text, str) else bytes(story_text)
    )
    payload = _legacy_story_blocks(story_bytes)
    chunk_id = 5
    text_file = struct.pack("<II", 8 + len(payload), chunk_id) + payload

    if version == 14:
        # v14 mapping entries are 32 bytes (8 words) rather than 40.
        mapping = (
            struct.pack("<8I", 0x200003, 0, len(text_file), *([0] * 5))
            + struct.pack("<8I", 0x200202, chunk_id, *([0] * 6))
        )
    else:
        mapping = (
            struct.pack("<10I", 0x200003, 0, len(text_file), *([0] * 7))
            + struct.pack("<10I", 0x200202, chunk_id, *([0] * 8))
        )
    if empty_mapping_markers:
        stride = 0x20 if version == 14 else 0x28
        empty_file = struct.pack("<I", 0x2203) + bytes(stride - 4)
        placeholder = struct.pack("<II", 4, 1) + bytes(stride - 8)
        mapping = empty_file + placeholder * (empty_mapping_markers - 1) + mapping
    mapping_offset = style_end
    content_table = mapping_offset + len(mapping)
    master_pages = content_table
    end_master_pages = master_pages

    # Legacy frames reuse the same common body layout as later documents;
    # the field at +24 is a content-table index rather than a dictionary
    # index, and points at the identity element after the file markers.
    frame_body = bytearray(
        build_frame_common_body(dictionary_index=1 + empty_mapping_markers)
    )
    page_body = bytearray(28)
    struct.pack_into("<iiii", page_body, 4, 0, -1000, 1000, 0)
    struct.pack_into("<I", page_body, 20, 0)
    struct.pack_into("<I", page_body, 24, (1 << 16) | 1)

    chapter_pages = master_pages
    # The area starts with a page-type word; the block terminator's low
    # byte gives the next block's type (2 = text frame).
    page_area = (
        struct.pack("<I", 1)
        + _legacy_block(0, bytes(page_body), next_type=2)
        + _legacy_block(0, bytes(frame_body), next_type=0)
    )
    end_chapter_pages = chapter_pages + len(page_area)
    content = end_chapter_pages

    docdata = (
        _legacy_header(
            version=version,
            stylebase=stylebase,
            borders=style_end,
            mapping=mapping_offset,
            content_table=content_table,
            master_pages=master_pages,
            end_master_pages=end_master_pages,
            chapter_pages=chapter_pages,
            end_chapter_pages=end_chapter_pages,
            content=content,
        )
        + style_table
        + mapping
        + page_area
    )
    assert len(docdata) == content
    return docdata, {"Chapter1/Text": text_file}


def write_legacy_document(
    root,
    *,
    version: int = 22,
    story_text: str = "Hello from a legacy Impression document.",
    empty_mapping_markers: int = 0,
    suffixed_names: bool = False,
):
    from pathlib import Path

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    docdata, files = build_legacy_document(
        version=version, story_text=story_text, empty_mapping_markers=empty_mapping_markers
    )
    if suffixed_names:
        (root / "!DOCDATA,D87").write_bytes(docdata)
        chapter = root / "CHAPTER1"
        chapter.mkdir(exist_ok=True)
        (chapter / "TEXT,D88").write_bytes(files["Chapter1/Text"])
    else:
        (root / "!DocData").write_bytes(docdata)
        chapter = root / "Chapter1"
        chapter.mkdir(exist_ok=True)
        (chapter / "Text").write_bytes(files["Chapter1/Text"])
    return root
