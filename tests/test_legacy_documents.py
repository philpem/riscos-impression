"""Tests for loading legacy (v14/v20/v21/v22) directory-mode Impression documents."""

import struct

import pytest

from riscos_impression.cli import main
from riscos_impression.io.legacy import LegacyImpressionDocument
from riscos_impression.io.reader import load_document
from riscos_impression.model.dictionary import DictionaryEntryType
from riscos_impression.model.frames import TextFrame
from riscos_impression.model.legacy import parse_legacy_story
from riscos_impression.model.story import Run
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
