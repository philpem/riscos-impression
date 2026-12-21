"""Tests for optional external TrueType metrics and PDF embedding."""

import struct

from riscos_impression.model.dictionary import DictionaryEntry, DictionaryEntryType
from riscos_impression.model.document_tree import Chapter, PageGroup
from riscos_impression.model.frames import Page
from riscos_impression.model.story import Paragraph, Run, Story
from riscos_impression.output import extra_fonts
from riscos_impression.output.pdfdoc import PDFConverter

from tests.test_output_base import _document, _frame, _frame_record, _header, _section, _style


def _build_minimal_ttf() -> bytes:
    """A tiny valid-enough TrueType font for parser/embedding tests."""
    units = 1000
    # 128 glyphs, all width 500; glyph id = codepoint - 0x20 + 1.
    num_glyphs = 128

    head = bytearray(54)
    struct.pack_into(">H", head, 18, units)
    struct.pack_into(">hhhh", head, 36, 0, -200, 1000, 800)
    struct.pack_into(">H", head, 44, 0)

    hhea = bytearray(36)
    struct.pack_into(">hhh", hhea, 4, 800, -200, 0)
    struct.pack_into(">H", hhea, 34, 1)

    maxp = struct.pack(">IH", 0x00010000, num_glyphs)
    hmtx = struct.pack(">Hh", 500, 0)
    post = bytearray(32)
    struct.pack_into(">I", post, 0, 0x00030000)

    # Format 4 cmap segment 0x20..0x7E mapping to glyph ids 1..95.
    seg_count = 2
    end_codes = (0x7E, 0xFFFF)
    start_codes = (0x20, 0xFFFF)
    id_deltas = ((1 - 0x20) & 0xFFFF, 1)
    id_range_offsets = (0, 0)
    subtable_body = struct.pack(">%dH" % seg_count, *end_codes)
    subtable_body += struct.pack(">H", 0)
    subtable_body += struct.pack(">%dH" % seg_count, *start_codes)
    subtable_body += struct.pack(">%dH" % seg_count, *id_deltas)
    subtable_body += struct.pack(">%dH" % seg_count, *id_range_offsets)
    subtable = (
        struct.pack(
            ">HHHHHHH", 4, 14 + len(subtable_body), 0, seg_count * 2, 4, 1, 0
        )
        + subtable_body
    )
    cmap = struct.pack(">HHHHI", 0, 1, 3, 1, 12) + subtable

    def name_record(name_id: int, value: str) -> bytes:
        raw = value.encode("utf-16-be")
        return struct.pack(">HHHHHH", 3, 1, 0x0409, name_id, len(raw), 0)

    values = [(1, "Test Sans"), (2, "Regular"), (4, "Test Sans"), (6, "TestSans")]
    records = b"".join(name_record(nid, val) for nid, val in values)
    strings = bytearray()
    offsets = []
    for _nid, val in values:
        offsets.append(len(strings))
        strings += val.encode("utf-16-be")
    # Rebuild records with real offsets.
    records = b"".join(
        struct.pack(">HHHHHH", 3, 1, 0x0409, nid, len(val.encode("utf-16-be")), offsets[i])
        for i, (nid, val) in enumerate(values)
    )
    name = struct.pack(">HHH", 0, len(values), 6 + 12 * len(values)) + records + bytes(strings)

    tables = {
        "cmap": cmap,
        "head": bytes(head),
        "hhea": bytes(hhea),
        "hmtx": hmtx,
        "maxp": maxp,
        "name": name,
        "post": bytes(post),
    }
    count = len(tables)
    directory = bytearray(12 + count * 16)
    struct.pack_into(">IHHHH", directory, 0, 0x00010000, count, 0, 0, 0)
    offset = 12 + count * 16
    body = bytearray()
    for index, (tag, data) in enumerate(sorted(tables.items())):
        while offset % 4:
            body.append(0)
            offset += 1
        struct.pack_into(">4sIII", directory, 12 + index * 16, tag.encode("latin-1"), 0, offset, len(data))
        body += data
        offset += len(data)
    return bytes(directory) + bytes(body)


def test_external_font_metrics_lookup_from_env(tmp_path, monkeypatch):
    (tmp_path / "TestSans.ttf").write_bytes(_build_minimal_ttf())
    monkeypatch.setenv("RISCOS_IMPRESSION_FONT_DIR", str(tmp_path))

    font = extra_fonts.find_font("Test.Sans")
    assert font is not None
    assert font.width_per_mille("A") == 500.0
    assert extra_fonts.find_font("NotAFont") is None


def test_pdf_embeds_external_font_and_uses_its_widths(tmp_path, monkeypatch):
    (tmp_path / "TestSans.ttf").write_bytes(_build_minimal_ttf())
    monkeypatch.setenv("RISCOS_IMPRESSION_FONT_DIR", str(tmp_path))

    body = _style(0, is_body_text=True, font_size=160, font_style_name="Test.Sans")
    frame = _frame(dictionary_index=0, x0=0, y0=0, x1=100000, y1=100000)
    page = PageGroup(
        page=Page(x0=0, y0=0, x1=100000, y1=150000, bleed=0, master_page_name=""),
        offset=1000,
        records=(_frame_record(1008, frame),),
    )
    master = PageGroup(
        page=Page(x0=0, y0=0, x1=100000, y1=150000, bleed=0, master_page_name=""),
        offset=100,
        records=(),
    )
    header = _header(mainpages2=900, masterpages1=50, contents2=100000)
    chapter = Chapter(
        section=_section(create_number=1, master_page_index=0),
        offset=900,
        master_page_1=master,
        master_page_2=None,
        pages=(page,),
    )
    document = _document(chapters=[chapter], master_pages=[master], styles=[body], header=header)
    document.dictionary.append(
        DictionaryEntry(index=0, type=DictionaryEntryType.TEXT, id=0, types=0)
    )
    story = Story(
        frame_chain=(),
        paragraphs=(Paragraph(items=(Run(text="AB", style_slots=()),)),),
    )
    document.story = lambda entry: story  # noqa: ARG005 - test stub

    out = tmp_path / "out.pdf"
    PDFConverter(document).convert(out)
    data = out.read_bytes()
    assert b"/Subtype /Type0" in data
    assert b"/BaseFont /TestSans" in data
    assert b"/FontFile2" in data
    assert b"<00220023> Tj" in data  # cmap glyph ids for A and B


def test_missing_fonts_are_logged_once_and_available_fonts_are_not(tmp_path, monkeypatch):
    from riscos_impression.model.story import Run

    (tmp_path / "TestSans.ttf").write_bytes(_build_minimal_ttf())
    monkeypatch.setenv("RISCOS_IMPRESSION_FONT_DIR", str(tmp_path))

    body = _style(0, is_body_text=True, font_size=160, font_style_name="Test.Sans")
    missing_one = _style(1, font_size=160, font_style_name="Missing.One")
    missing_two = _style(2, font_size=160, font_style_name="Missing.Two")
    frame = _frame(dictionary_index=0, x0=0, y0=0, x1=100000, y1=100000)
    page = PageGroup(
        page=Page(x0=0, y0=0, x1=100000, y1=150000, bleed=0, master_page_name=""),
        offset=1000,
        records=(_frame_record(1008, frame),),
    )
    master = PageGroup(
        page=Page(x0=0, y0=0, x1=100000, y1=150000, bleed=0, master_page_name=""),
        offset=100,
        records=(),
    )
    header = _header(mainpages2=900, masterpages1=50, contents2=100000)
    chapter = Chapter(
        section=_section(create_number=1, master_page_index=0),
        offset=900,
        master_page_1=master,
        master_page_2=None,
        pages=(page,),
    )
    document = _document(
        chapters=[chapter],
        master_pages=[master],
        styles=[body, missing_one, missing_two],
        header=header,
    )
    document.dictionary.append(
        DictionaryEntry(index=0, type=DictionaryEntryType.TEXT, id=0, types=0)
    )
    story = Story(
        frame_chain=(),
        paragraphs=(
            Paragraph(
                items=(
                    Run(text="Available ", style_slots=()),
                    Run(text="One ", style_slots=(1,)),
                    Run(text="Two ", style_slots=(2,)),
                    Run(text="again ", style_slots=(1,)),
                    Run(text="and again", style_slots=(2,)),
                )
            ),
        ),
    )
    document.story = lambda entry: story  # noqa: ARG005 - test stub

    converter = PDFConverter(document)
    converter.convert(tmp_path / "out.pdf")
    font_messages = [e.message for e in converter.log.entries if e.area == "font"]

    assert sum("Missing.One" in message for message in font_messages) == 1
    assert sum("Missing.Two" in message for message in font_messages) == 1
    assert not any("Test.Sans" in message for message in font_messages)


def test_font_mapping_json_candidates_override_names_and_handle_missing(tmp_path, monkeypatch):
    fonts_dir = tmp_path / "fonts"
    (fonts_dir / "sub").mkdir(parents=True)
    (fonts_dir / "sub" / "backup-font.ttf").write_bytes(_build_minimal_ttf())
    (fonts_dir / "font-mapping.json").write_text(
        '{"Plantin.Light": ["missing-first.ttf", "sub/backup-font.ttf"], '
        '"Freestyle.Script": "sub/backup-font.ttf"}',
        encoding="utf-8",
    )
    monkeypatch.setenv("RISCOS_IMPRESSION_FONT_DIR", str(fonts_dir))

    mapped = extra_fonts.find_font("Plantin.Light")
    assert mapped is not None
    assert mapped.path.name == "backup-font.ttf"
    substituted = extra_fonts.find_font("Freestyle.Script")
    assert substituted is mapped
    # Auto-detected internal aliases still work for unmapped names.
    assert extra_fonts.find_font("Test.Sans") is mapped


def test_otf_extension_is_scanned_and_nbsp_uses_space_glyph(tmp_path, monkeypatch):
    (tmp_path / "TestSans.otf").write_bytes(_build_minimal_ttf())
    monkeypatch.setenv("RISCOS_IMPRESSION_FONT_DIR", str(tmp_path))

    font = extra_fonts.find_font("Test.Sans")
    assert font is not None
    # Minimal test cmap maps 0x20 -> glyph 1.
    assert font.glyph_id("\u00a0") == 1
    assert font.pdf_text("\u00a0A") == "<00010022>"
