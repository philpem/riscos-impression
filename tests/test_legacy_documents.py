"""Tests for loading legacy (v14/v20/v21/v22) directory-mode Impression documents."""

import struct

import pytest

from riscos_impression.cli import main
from riscos_impression.io.legacy import LegacyImpressionDocument
from riscos_impression.io.reader import load_document
from riscos_impression.model.dictionary import DictionaryEntryType
from riscos_impression.model.frames import TextFrame
from riscos_impression.model.legacy import parse_legacy_story
from riscos_impression.model.story import PageNumberMark, Run, TabMark
from tests.fixtures.legacy_builders import build_legacy_story_blocks, write_legacy_document


@pytest.mark.parametrize("version", [14, 20, 21, 22])
def test_legacy_document_loads_story_text(tmp_path, version):
    root = write_legacy_document(
        tmp_path / "LegacyDoc",
        version=version,
        story_text="Legacy Impression body text.",
    )

    document = load_document(root)

    assert isinstance(document, LegacyImpressionDocument)
    assert document.header.version == version
    assert len(document.chapters) == 1
    chapter = document.chapters[0]
    assert chapter.section.create_number == 1
    assert len(chapter.pages) == 1

    frames = [
        record.value
        for record in chapter.pages[0].records
        if isinstance(record.value, TextFrame)
    ]
    assert len(frames) == 1
    frame = frames[0]
    assert frame.dictionary_index >= 0
    entry = document.dictionary[frame.dictionary_index]
    assert entry.type is DictionaryEntryType.TEXT
    story = document.story(entry)
    paragraphs = [
        "".join(item.text for item in paragraph.items if isinstance(item, Run))
        for paragraph in story.paragraphs
    ]
    assert any("Legacy Impression body text." in text for text in paragraphs)


@pytest.mark.parametrize("candidate_count", [1, 2])
def test_short_legacy_picture_requires_unambiguous_chapter(tmp_path, candidate_count):
    from riscos_impression.io.legacy import _build_directory_content_resolver
    from riscos_impression.io.source import DocumentSource
    from riscos_impression.log import ConversionLog
    from riscos_impression.model.document import ImpressionFormatError
    from riscos_impression.model.legacy import LegacyHeader

    picture = b"Draw" + bytes(36)
    text = b"legacy text!"
    chapter_text = struct.pack("<II", 8 + len(text), 42) + text
    for index in range(candidate_count):
        chapter = tmp_path / f"Chapter{index + 1}"
        chapter.mkdir()
        (chapter / "Story1").write_bytes(picture)
        (chapter / "Text").write_bytes(chapter_text)
    mapping = (
        struct.pack("<10I", 3, 0, len(chapter_text), *([0] * 7))
        + struct.pack("<10I", 1, 1, 96, *([0] * 7))
        + struct.pack("<10I", 2, 42, *([0] * 8))
    )
    header = LegacyHeader(
        version=22,
        stylebase=0,
        borders=0,
        mapping=0,
        content_table=len(mapping),
        master_pages=0,
        end_master_pages=0,
        chapter_pages=0,
        end_chapter_pages=0,
        content=len(mapping),
        oldname="",
    )
    source = DocumentSource(tmp_path, True, mapping)
    log = ConversionLog()

    if candidate_count == 2:
        with pytest.raises(ImpressionFormatError, match="does not match any chapter"):
            _build_directory_content_resolver(source, mapping, header, log=log)
        return
    resolver = _build_directory_content_resolver(source, mapping, header, log=log)

    assert resolver.content_offsets == [
        header.content,
        header.content,
        header.content + 96,
        header.content + 96 + len(text),
    ]
    assert resolver.read_content(1, 0) == picture
    assert resolver.read_content(2, 0) == text
    entry, = log.entries
    assert "40 of 96 bytes" in entry.message
@pytest.mark.parametrize("markers", [1, 2])
def test_legacy_empty_mapping_entry_preserves_content_indices(tmp_path, markers):
    from riscos_impression.io.legacy import _build_directory_content_resolver
    from riscos_impression.io.source import DocumentSource
    from riscos_impression.model.legacy import parse_legacy_header

    root = write_legacy_document(tmp_path / "LegacyDoc", empty_mapping_markers=markers)
    # A real master directory means the synthetic empty master signature
    # cannot satisfy the extra mapping entry.
    (root / "MasterChap").mkdir()
    (root / "MasterChap" / "Text").write_bytes(struct.pack("<II4s", 12, 42, b"test"))

    source = DocumentSource.open(root)
    header = parse_legacy_header(source.docdata)
    resolver = _build_directory_content_resolver(source, source.docdata, header)

    content_index = markers + 1
    assert resolver.content_offsets[:-1] == [header.content] * (content_index + 1)
    assert resolver.read_content(content_index, 0) == (root / "Chapter1" / "Text").read_bytes()[8:]
    assert load_document(root).dictionary


def test_legacy_document_loads_from_riscos_suffixed_extraction_tree(tmp_path):
    root = write_legacy_document(
        tmp_path / "LegacyDoc",
        version=22,
        story_text="Suffixed legacy names work.",
        suffixed_names=True,
    )

    document = load_document(root)

    assert isinstance(document, LegacyImpressionDocument)
    entry = next(
        entry
        for entry in document.dictionary
        if entry.type is DictionaryEntryType.TEXT
    )
    story = document.story(entry)
    text = " ".join(
        item.text
        for paragraph in story.paragraphs
        for item in paragraph.items
        if isinstance(item, Run)
    )
    assert "Suffixed legacy names work." in text


@pytest.mark.parametrize("fmt,ext", [("markdown", ".md"), ("pdf", ".pdf")])
def test_legacy_document_cli_convert(tmp_path, capsys, fmt, ext):
    root = write_legacy_document(
        tmp_path / "LegacyDoc", version=22, story_text="Convert me."
    )
    out = tmp_path / f"out{ext}"

    assert main(["convert", str(root), "--format", fmt, "-o", str(out)]) == 0
    assert out.stat().st_size > 0
    if fmt == "markdown":
        assert "Convert me." in out.read_text(encoding="utf-8")

def _soft_hyphen_control(prefix: bytes) -> bytes:
    # Control byte followed by padding to the next word boundary and a
    # 4-byte kind word (3 = discretionary hyphen).
    position = len(prefix)
    aligned = (position + 4) & ~3
    return prefix + b"\x0b" + bytes(aligned - position - 1) + struct.pack("<I", 3)


def test_legacy_discretionary_hyphen_is_invisible_and_does_not_split_words():
    mid_line = _soft_hyphen_control(b"under") + b"standing"
    first_line = _soft_hyphen_control(b"Flop")
    story = parse_legacy_story(
        build_legacy_story_blocks([first_line, b"ticals", mid_line]),
        0,
    )
    texts = [
        "".join(item.text for item in paragraph.items if isinstance(item, Run))
        for paragraph in story.paragraphs
    ]
    assert any("Flop\u00adticals" in text for text in texts)
    assert any("under\u00adstanding" in text for text in texts)
    assert not any("21" in text or "23" in text for text in texts)


def test_legacy_0x14_line_end_hyphen_rejoins_word_without_space_or_hyphen():
    first_line = b"Tudor Mon\x14-" + b"\x00\x00"
    story = parse_legacy_story(
        build_legacy_story_blocks([first_line, b"archs and lic\x14-", b"ence"]),
        0,
    )
    texts = [
        "".join(item.text for item in paragraph.items if isinstance(item, Run))
        for paragraph in story.paragraphs
    ]
    assert any("Tudor Mon\u00adarchs" in text for text in texts)
    assert any("lic\u00adence" in text for text in texts)
    assert not any("- " in text for text in texts)

def test_legacy_embed_marker_reads_the_frame_tag():
    data = b"\x13\x00\x00\x00" + struct.pack("<6I", 24, 1, 0, 757, 0, 0)
    story = parse_legacy_story(build_legacy_story_blocks([data]), 0)
    marks = [
        item
        for paragraph in story.paragraphs
        for item in paragraph.items
    ]
    assert any(getattr(item, "embed_tag", None) == 757 for item in marks)


def _legacy_content_block(block_type: int, body: bytes, next_type: int = 0) -> bytes:
    if len(body) % 4:
        body += bytes(4 - (len(body) % 4))
    total = 4 + len(body) + 4
    header = (total << 8) | (block_type & 0xFF)
    return (
        struct.pack("<I", header)
        + body
        + struct.pack("<I", (header & 0xFFFFFF00) | (next_type & 0xFF))
    )


def _legacy_story_with_setup(setup_styles: list[int], lines: list[bytes]) -> bytes:
    setup_body = struct.pack("<II", 0, 0)
    for slot in setup_styles:
        setup_body += struct.pack("<I", (0x100 << 8) | slot)
    setup_body += struct.pack("<I", 0)
    chunks = bytearray(_legacy_content_block(0x02, setup_body, next_type=0x05))
    for index, line in enumerate(lines):
        line_body = bytes(16) + line
        last = index == len(lines) - 1
        chunks += _legacy_content_block(
            0x25,
            line_body,
            next_type=0x01 if last else 0x05,
        )
    chunks += _legacy_content_block(0x01, b"", next_type=0)
    return bytes(chunks)


def _legacy_style_control(prefix: bytes, code: int, slots: list[int]) -> bytes:
    aligned = (len(prefix) + 4) & ~3
    out = prefix + bytes([code]) + bytes(aligned - len(prefix) - 1)
    for slot in slots:
        out += struct.pack("<I", (0x4F2 << 8) | slot)
    return out + struct.pack("<I", 0)


def _legacy_hspace_control(prefix: bytes, millipoints: int) -> bytes:
    aligned = (len(prefix) + 4) & ~3
    out = prefix + b"\x12" + bytes(aligned - len(prefix) - 1)
    return out + struct.pack("<i", millipoints) + struct.pack("<I", 0)


def test_legacy_style_markers_replace_stack_and_skip_the_opening_slot():
    # Real legacy content writes the style list as a complete replacement
    # and starts it with the enclosing slot (which text writers ignore):
    # 40/2/9/40 must leave 2/9/40 active so Centre wins over Heading's left
    # alignment, and a one-slot 0x08 marker must clear that slot.
    lines = [
        _legacy_style_control(b"", 0x07, [40, 2, 9, 40]) + b"Heading\r",
    ]
    story = parse_legacy_story(
        _legacy_story_with_setup([], lines),
        0,
    )
    run = next(item for item in story.paragraphs[0].items if isinstance(item, Run))
    assert run.text == "Heading"
    assert run.style_slots == (2, 9, 40)

    list_lines = [
        _legacy_style_control(b"First\r", 0x07, [12, 7, 12]),
        _legacy_style_control(b"Second\r", 0x08, [7]),
        b"Third\r",
    ]
    story = parse_legacy_story(_legacy_story_with_setup([7], list_lines), 0)
    runs = [
        item
        for paragraph in story.paragraphs
        for item in paragraph.items
        if isinstance(item, Run)
    ]
    assert [(run.text, run.style_slots) for run in runs] == [
        ("First", (7,)),
        ("Second", (7, 12)),
        ("Third", ()),
    ]


def test_legacy_horizontal_space_control_preserves_explicit_advance():
    line = _legacy_hspace_control(b"A", 95000) + b"B"
    line = _legacy_hspace_control(line, -2500) + b"C\r"
    story = parse_legacy_story(_legacy_story_with_setup([], [line]), 0)
    items = story.paragraphs[0].items
    tabs = [item for item in items if isinstance(item, TabMark)]
    assert [tab.space for tab in tabs] == [95000, -2500]
    assert [item.text for item in items if isinstance(item, Run)] == ["A", "B", "C"]


def test_legacy_open_paragraph_marks_continuation_and_visible_hyphen():
    setup_body = struct.pack("<IIII", 0, 0, 0, 0)
    line_body = bytes(16) + b"The client appli\x14-" + b"\x00\x00"
    data = (
        _legacy_content_block(0x02, setup_body, next_type=0x05)
        + _legacy_content_block(0x05, line_body, next_type=0x01)
        + _legacy_content_block(0x01, b"", next_type=0)
    )
    story = parse_legacy_story(data, 0)
    paragraph = story.paragraphs[-1]
    assert paragraph.continues is True
    run = next(item for item in paragraph.items if isinstance(item, Run))
    assert run.text == "The client appli-"
    assert not run.text.endswith("\u00ad")


def test_legacy_trailing_paragraph_is_not_marked_continued():
    setup_body = struct.pack("<IIII", 0, 0, 0, 0)
    line_body = bytes(16) + b"Complete paragraph\r\x00\x00"
    data = (
        _legacy_content_block(0x02, setup_body, next_type=0x05)
        + _legacy_content_block(0x25, line_body, next_type=0x01)
        + _legacy_content_block(0x01, b"", next_type=0)
    )
    story = parse_legacy_story(data, 0)
    assert story.paragraphs[-1].continues is False


def _legacy_page_number_control(prefix: bytes) -> bytes:
    aligned = (len(prefix) + 4) & ~3
    out = prefix + b"\x0b" + bytes(aligned - len(prefix) - 1)
    return out + struct.pack("<I", 1)


def test_legacy_page_number_mark_keeps_frame_setup_styles():
    line = _legacy_page_number_control(b"") + b"\r"
    story = parse_legacy_story(_legacy_story_with_setup([20, 5], [line]), 0)
    items = story.paragraphs[0].items
    assert items == (PageNumberMark(style_slots=(20, 5)),)
