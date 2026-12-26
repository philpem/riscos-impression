import struct

from riscos_impression.io.reader import load_document
from riscos_impression.output.markdown import MarkdownConverter
from tests.fixtures.builders import (
    HEADER_SIZE,
    build_minimal_document_bytes,
    build_style_record,
    build_style_table,
)


def test_load_document(tmp_path):
    data = build_minimal_document_bytes(v1=42)
    doc_path = tmp_path / "MyDoc"
    doc_path.write_bytes(data)

    document = load_document(doc_path)

    assert document.source.directory_mode is False
    assert document.header.v1 == 42
    assert document.colours == []
    assert document.styles == []
    assert document.numbering == []
    assert document.dictionary == []
    assert document.master_pages == []
    assert document.chapters == []


def test_load_document_ignores_style_offsets_outside_style_records(tmp_path):
    table = bytearray(build_style_table({3: build_style_record(name="Heading")}))
    struct.pack_into("<I", table, 4 * 75, 0x01010100)
    # Also check a bogus reference that fits within the file but points to
    # the numbering region instead of the style records.
    struct.pack_into("<I", table, 4 * 76, len(table))
    numbers = HEADER_SIZE + len(table)
    data = build_minimal_document_bytes(
        numbers=numbers,
        numbers_end=numbers + 60,
        dict1=numbers + 60,
        mdict1=numbers + 60,
        masterpages1=numbers + 64,
        mainpages1=numbers + 64,
        mainpages2=numbers + 64,
        contents1=numbers + 64,
        contents2=numbers + 64,
    )
    doc_path = tmp_path / "MyDoc"
    doc_path.write_bytes(data[:HEADER_SIZE] + table + bytes(64))

    document = load_document(doc_path)

    assert [(style.index, style.name) for style in document.styles] == [(3, "Heading")]
    log_entry, = MarkdownConverter(document).log.entries
    assert "ignored 2 style slot(s)" in log_entry.message
