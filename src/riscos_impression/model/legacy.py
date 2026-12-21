"""Readers for the legacy Impression formats (versions 14, 20, 21 and 22).

These older documents use a compact header and a block-oriented container
inside their directory-mode ``!DocData`` and chapter ``Text``/``StoryN``
files, rather than the later object-record streams and ``ilinestr`` stories.
This module decodes those structures into the same model objects the output
converters already consume.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Optional

from riscos_impression import binary, encoding
from riscos_impression.model.frames import (
    BlankFrame,
    Frame,
    GroupFrame,
    GuideFrame,
    ObjectType,
    Page,
    PictureFrame,
    TextFrame,
    resolve_object_type,
)
from riscos_impression.model.story import (
    ChapterNumberMark,
    EmbedMark,
    HeadingNumberMark,
    PageNumberMark,
    Paragraph,
    Run,
    Story,
    TabMark,
)

LEGACY_VERSIONS = frozenset({14, 20, 21, 22})

#: Header word offset -> table offset field name.  Versions 20 and 22 share
#: the same layout (280-byte header with the internal filename at 0x10C);
#: version 14 has a shorter header (filename at 0xFC) and duplicate offset
#: words where the later versions split regions.  Unlike v28+ there are no
#: header fields for a colour table, numbering table, object dictionary or
#: master dictionary; legacy directory documents derive all content
#: locations from the mapping table.
_OFFSET_TABLES = {
    14: {
        0x0B0: "stylebase",
        0x0D8: "mapping",
        0x0E0: "content_table",
        0x0E8: "master_pages",
        0x0F0: "chapter_pages",
        0x0F8: "content",
    },
    20: {
        0x0B0: "stylebase",
        0x0C4: "borders",
        0x0E4: "mapping",
        0x0EC: "content_table",
        0x0F4: "master_pages",
        0x0FC: "end_master_pages",
        0x100: "chapter_pages",
        0x104: "end_chapter_pages",
        0x108: "content",
    },
    21: {
        0x0B0: "stylebase",
        0x0C4: "borders",
        0x0E4: "mapping",
        0x0EC: "content_table",
        0x0F4: "master_pages",
        0x0FC: "end_master_pages",
        0x100: "chapter_pages",
        0x104: "end_chapter_pages",
        0x108: "content",
    },
    22: {
        0x0B0: "stylebase",
        0x0C4: "borders",
        0x0E4: "mapping",
        0x0EC: "content_table",
        0x0F4: "master_pages",
        0x0FC: "end_master_pages",
        0x100: "chapter_pages",
        0x104: "end_chapter_pages",
        0x108: "content",
    },
}


@dataclass(frozen=True)
class LegacyHeader:
    """The legacy header fields the loader needs; offsets are from the start
    of the ``!DocData`` file."""

    version: int
    stylebase: int
    borders: int
    mapping: int
    content_table: int
    master_pages: int
    end_master_pages: int
    chapter_pages: int
    end_chapter_pages: int
    content: int
    oldname: str


def parse_legacy_header(data: bytes) -> LegacyHeader:
    """Parse a legacy (v14/v20/v22) file header and its version-specific
    offset table."""
    if len(data) < 12:
        raise ValueError(f"legacy Impression file is too short ({len(data)} bytes)")
    version = binary.u32(data, 8)
    if version not in _OFFSET_TABLES:
        raise ValueError(f"unsupported legacy Impression version {version}")

    # The internal filename follows the offset table: at 0xFC for v14 and
    # at 0x10C for the longer v20/v22 header.
    filename_offset = 0xFC if version == 14 else 0x10C
    minimum_size = filename_offset + 12
    if len(data) < minimum_size:
        raise ValueError(
            f"legacy Impression file is too short for its header ({len(data)} bytes)"
        )
    values = {
        name: binary.u32(data, field_offset)
        for field_offset, name in _OFFSET_TABLES[version].items()
    }
    if version == 14:
        # v14 has no borders offset or explicit end-master/end-chapter
        # fields; its page areas run up to the start of the next area.
        values.setdefault("borders", 0)
        values.setdefault("end_master_pages", values["chapter_pages"])
        values.setdefault("end_chapter_pages", values["content"])
    return LegacyHeader(
        version=version,
        oldname=binary.cstring(data, filename_offset, 12),
        **values,
    )


@dataclass(frozen=True)
class LegacyRawFrame:
    """One raw frame record from a legacy page definition block.

    ``body`` uses the same common frame layout as later documents; its
    content reference is a (content-table item, offset-within-item) pair
    rather than a dictionary index.
    """

    raw_type: int
    body: bytes
    address: int
    frame_number: int
    content_item: int
    content_offset: int


@dataclass(frozen=True)
class LegacyRawPage:
    """One legacy page definition block and the frames that follow it."""

    body: bytes
    address: int
    kind: str  # "master" or "chapter"
    definition: Optional[int]  # master-page index (0-based list position)
    chapter: Optional[int]
    page_number: Optional[int]
    frames: tuple[LegacyRawFrame, ...]


def _legacy_page_text(data: bytes, offset: int, length: int) -> str:
    if offset >= len(data):
        return ""
    return binary.cstring(data, offset, min(length, len(data) - offset))


def _legacy_page_from_block(
    body: bytes, address: int, kind: str, frames: tuple[LegacyRawFrame, ...]
) -> LegacyRawPage:
    def word(offset: int) -> int:
        # Some legacy pages are only 28 bytes: coordinates and the
        # definition/chapter-page words, with no optional extra fields.
        return binary.u32(body, offset) if offset + 4 <= len(body) else 0

    definition = word(20)
    chapter = None
    page_number = None
    if kind == "chapter":
        # Chapter pages pack the chapter number into the high 16 bits and
        # the within-chapter page number into the low 16 bits of word 24.
        chapter_page = word(24)
        chapter = (chapter_page >> 16) & 0xFFFF
        page_number = chapter_page & 0xFFFF
    return LegacyRawPage(
        body=body,
        address=address,
        kind=kind,
        definition=definition,
        chapter=chapter,
        page_number=page_number,
        frames=frames,
    )


def _construct_page_offsets(data: bytes, start: int, end: int) -> list[int]:
    """Locate the start offsets of the page definitions in a legacy page
    area.

    Each area begins with a type word and then a stream of length-prefixed
    blocks.  Every block's terminator word has the same upper 24 bits as its
    start word and carries the *next* block's type in its low byte, so the
    type is threaded from one terminator to the next rather than stored in
    each block.
    """
    page_offsets: list[int] = []
    if start + 4 > len(data) or start >= end:
        return page_offsets
    pos = start
    data_type = binary.u32(data, pos) & 0xFF
    pos += 4
    current: Optional[int] = None
    limit = min(end, len(data))
    while pos + 4 <= limit:
        start_offset = pos
        start_block = binary.u32(data, pos)
        pos += 4
        block_length = (start_block & 0xFFFFFF00) >> 8
        if block_length < 8:
            break
        end_offset = start_offset + block_length - 4
        if end_offset + 4 > limit:
            break
        end_block = binary.u32(data, end_offset)
        if (end_block & 0xFFFFFF00) != (start_block & 0xFFFFFF00):
            # A mismatched terminator means the stream is damaged or padded;
            # stop with the pages found so far rather than misreading.
            break
        if data_type == 1:
            if current is not None:
                page_offsets.append(current)
            # Remember the type word immediately before this page block; it
            # is what identifies the page block to the page reader below.
            current = start_offset - 4
        pos = end_offset + 4
        data_type = end_block & 0xFF
    if current is not None:
        page_offsets.append(current)
    page_offsets.append(limit)
    return page_offsets


def _parse_legacy_frame(
    body: bytes, raw_type: int, address: int
) -> LegacyRawFrame:
    # Frame bodies can be shorter than the full 104-byte common layout in
    # malformed/old documents; zero-fill just enough to read the header
    # fields safely rather than indexing past the end.
    padded = body
    if len(padded) < 104:
        padded = padded + bytes(104 - len(padded))
    flags = binary.u32(padded, 20)
    content_item = binary.s32(padded, 24)
    content_offset = binary.s32(padded, 0)
    return LegacyRawFrame(
        raw_type=raw_type & 0xFF,
        body=body,
        address=address,
        frame_number=(flags & 0xFF000000) >> 24,
        content_item=content_item,
        content_offset=content_offset,
    )


def _read_legacy_pages(
    data: bytes, start: int, end: int, kind: str
) -> list[LegacyRawPage]:
    page_offsets = _construct_page_offsets(data, start, end)
    pages: list[LegacyRawPage] = []
    for index in range(len(page_offsets) - 1):
        page_offset = page_offsets[index]
        next_definition = page_offsets[index + 1]
        if page_offset + 4 > len(data):
            continue
        pos = page_offset
        data_type = binary.u32(data, pos) & 0xFF
        pos += 4
        current_body: Optional[bytes] = None
        current_address = page_offset
        frames: dict[int, LegacyRawFrame] = {}
        while pos + 4 <= min(next_definition, len(data)):
            start_offset = pos
            start_block = binary.u32(data, pos)
            pos += 4
            block_length = (start_block & 0xFFFFFF00) >> 8
            if block_length < 8:
                break
            end_offset = start_offset + block_length - 4
            if end_offset + 4 > len(data):
                break
            end_block = binary.u32(data, end_offset)
            if (end_block & 0xFFFFFF00) != (start_block & 0xFFFFFF00):
                break
            # The block body sits between its 4-byte start word and the
            # 4-byte terminator; the terminator's low byte supplies the
            # next block's type.  Types with low bits 2/3/4 are frames.
            body = data[start_offset + 4 : end_offset]
            pos = end_offset + 4
            if data_type == 1:
                current_body = body
                current_address = start_offset
            elif (data_type & 0x07) in (2, 3, 4):
                frame = _parse_legacy_frame(body, data_type, start_offset)
                frames[frame.frame_number] = frame
            data_type = end_block & 0xFF
        if current_body is not None:
            # Frames are stored in display order numbered by the high byte
            # of their flags word; the block stream order need not match it.
            pages.append(
                _legacy_page_from_block(
                    current_body,
                    current_address,
                    kind,
                    tuple(frames[key] for key in sorted(frames)),
                )
            )
    return pages


def parse_legacy_pages(
    data: bytes, header: LegacyHeader
) -> tuple[list[LegacyRawPage], list[LegacyRawPage]]:
    """Parse the legacy master-page and chapter-page block streams."""
    master_pages = _read_legacy_pages(
        data, header.master_pages, header.end_master_pages, "master"
    )
    chapter_pages = _read_legacy_pages(
        data, header.chapter_pages, header.end_chapter_pages, "chapter"
    )
    return master_pages, chapter_pages


def parse_legacy_page_body(raw: LegacyRawPage) -> Page:
    """Convert a legacy page body into the common Page model."""
    body = raw.body

    def sword(offset: int) -> int:
        return binary.s32(body, offset) if offset + 4 <= len(body) else 0

    # Old page blocks usually stop after the coordinate/definition fields;
    # the bleed and paper-name area only exists when a longer block is seen.
    bleed = sword(28) if len(body) >= 32 else 0
    name = _legacy_page_text(body, 40, 12)
    return Page(
        x0=sword(4),
        y0=sword(8),
        x1=sword(12),
        y1=sword(16),
        bleed=bleed,
        master_page_name=name,
    )


def _parse_v14_picture_frame(padded: bytes) -> PictureFrame:
    """Parse a v14 picture frame extension.

    v14 uses a shorter extension than v20+: the scale/shift words sit 24
    bytes earlier (body offset 80 rather than 104) and there is no rotation
    word.
    """
    common = dataclasses.replace(Frame.from_bytes(padded, 0))
    flags = binary.u32(padded, 20)
    group_flags = binary.u32(padded, 72)
    return PictureFrame(
        **dataclasses.asdict(common),
        use_ps_screen=binary.bit(flags, 16),
        use_recommended_screen=binary.bit(group_flags, 15),
        xscale=binary.s32(padded, 80),
        yscale=binary.s32(padded, 84),
        xshift=binary.s32(padded, 88),
        yshift=binary.s32(padded, 92),
        angle=0,
        lpi=0,
        psscreen=0,
        boundary=None,
    )


def parse_legacy_frame(
    raw: LegacyRawFrame, dictionary_index: int, version: int = 22
) -> Optional[Frame]:
    """Convert a legacy raw frame into the common Frame model, replacing its
    content-table reference with the synthesized *dictionary_index*."""
    # Present a full-size buffer so the common frame parser can read its
    # fixed fields even for short legacy picture/guide bodies.
    padded = raw.body
    if len(padded) < 160:
        padded = padded + bytes(160 - len(padded))
    object_type = resolve_object_type(raw.raw_type)
    if object_type is ObjectType.TEXT:
        return dataclasses.replace(
            TextFrame.from_bytes(padded, 0), dictionary_index=dictionary_index
        )
    if object_type is ObjectType.BLANK:
        return dataclasses.replace(
            BlankFrame.from_bytes(padded, 0), dictionary_index=dictionary_index
        )
    if object_type is ObjectType.GUIDE:
        return dataclasses.replace(
            GuideFrame.from_bytes(padded, 0), dictionary_index=dictionary_index
        )
    if object_type is ObjectType.GROUP:
        return dataclasses.replace(
            GroupFrame.from_bytes(padded, 0), dictionary_index=dictionary_index
        )
    if object_type is ObjectType.PICTURE:
        try:
            if version == 14:
                frame = _parse_v14_picture_frame(padded)
            else:
                frame = PictureFrame.from_bytes(padded, 0, len(raw.body))
            return dataclasses.replace(frame, dictionary_index=dictionary_index)
        except Exception:
            # A damaged picture extension should not drop the whole frame;
            # keep the common frame fields so the page walk still reports it.
            return dataclasses.replace(
                TextFrame.from_bytes(padded, 0), dictionary_index=dictionary_index
            )
    return None


# ---------------------------------------------------------------------------
# Legacy text-content blocks
# ---------------------------------------------------------------------------


def _read_zero_terminated_words(data: bytes, pos: int) -> tuple[list[int], int]:
    words = []
    while pos + 4 <= len(data):
        word = binary.u32(data, pos)
        pos += 4
        if word == 0:
            break
        words.append(word)
    return words, pos


def _align_after_control(offset: int) -> int:
    """Advance past the byte at *offset* to the next 4-byte word boundary.

    Legacy text control codes are stored inline in the text stream; their
    arguments start on the next aligned word after the control byte.
    """
    return (offset + 4) & ~3


class _LegacyStoryBuilder:
    def __init__(self) -> None:
        self.paragraphs: list[Paragraph] = []
        self.current_items: list[object] = []
        self.text_buffer: list[str] = []
        self.style_stack: list[int] = []
        #: True when the visual line just decoded ended at a discretionary
        #: hyphen: the next line block continues the same word, so no
        #: separating space should be inserted.
        self.soft_hyphen_at_end = False

    @property
    def style_slots(self) -> tuple[int, ...]:
        # Slot 0 is the implicit body style already applied by the style
        # cascade; keeping it out of the explicit stack lets converters
        # distinguish plain body text from a named style.
        return tuple(slot for slot in self.style_stack if slot != 0)

    def flush_text(self) -> None:
        if self.text_buffer:
            self.current_items.append(
                Run(text="".join(self.text_buffer), style_slots=self.style_slots)
            )
            self.text_buffer = []

    def finish_paragraph(self, *, continues: bool = False) -> None:
        self.flush_text()
        if continues and self.current_items:
            last = self.current_items[-1]
            if isinstance(last, Run) and last.text.endswith("\u00ad"):
                # A soft hyphen at a frame boundary marks a word carried into
                # the next frame/column; the break is visible in the output.
                self.current_items[-1] = Run(
                    text=last.text[:-1] + "-", style_slots=last.style_slots
                )
        if self.current_items:
            self.paragraphs.append(
                Paragraph(items=tuple(self.current_items), continues=continues)
            )
        self.current_items = []
        self.soft_hyphen_at_end = False

    def add_space_between_lines(self) -> None:
        # Legacy stories store each visual line as a separate block.  A
        # wrapped line has no trailing space of its own, so reinsert one
        # when flattening consecutive lines back into a paragraph.  A line
        # ending at a discretionary hyphen continues the same word instead.
        if self.soft_hyphen_at_end:
            self.soft_hyphen_at_end = False
            return
        if self.current_items or self.text_buffer:
            if not (self.text_buffer and self.text_buffer[-1].endswith(" ")):
                self.text_buffer.append(" ")

    def finish(self, *, continues: bool = False) -> Story:
        self.finish_paragraph(continues=continues)
        return Story(frame_chain=(), paragraphs=tuple(self.paragraphs))


def _decode_legacy_text_line(
    data: bytes, builder: _LegacyStoryBuilder
) -> None:
    """Decode one legacy line body after its 16-byte line-info prefix.

    This is the older inline control-code stream (not the ``ilinestr``
    framing used by v28+ stories); unknown codes are consumed best-effort.
    """
    i = 0
    length = len(data)
    soft_hyphen_at_end = False
    while i < length:
        byte = data[i]
        if byte == 0x0D:
            # CR is not a control code with arguments; it forces a paragraph
            # break directly (unlike 0x0E and friends).
            builder.finish_paragraph()
            soft_hyphen_at_end = False
            i += 1
            continue
        if byte >= 0x20 or byte == 0x09:
            builder.text_buffer.append(encoding.decode_byte(byte))
            soft_hyphen_at_end = False
            i += 1
            continue
        if byte == 0x00:
            # Zero padding/sentinel: skip to the next word boundary.
            i = _align_after_control(i)
            continue
        if byte in (0x07, 0x08):
            # 0x07/0x08 carry an active style list: each following word's
            # low byte is a style slot and the remaining bits are an editor
            # application counter.  The list is a wholesale replacement for
            # the active stack (not an incremental push/pop), and its first
            # entry is the style being closed/opened around the change (the
            # lexer records it but text writers ignore it), so the slots that
            # remain active are the words after the first.  This ordering is
            # what lets 40/2/9/40 centre a heading (the later Centre wins
            # over Heading's left alignment) while 11/11 or 12/7/12 carry
            # the next style through to its duplicate trailing entry.
            i = _align_after_control(i)
            words, i = _read_zero_terminated_words(data, i)
            styles = [word & 0xFF for word in words[1:]]
            builder.flush_text()
            builder.style_stack = styles
            continue
        if byte == 0x0B:
            # Number/mark directive: the aligned word's low byte selects the
            # kind.  Kind 3 is a discretionary hyphen embedded in a word (for
            # example at a line-break point); kinds 1/2/4 are page, chapter
            # and heading-number markers.
            aligned = _align_after_control(i)
            word = binary.u32(data, aligned) if aligned + 4 <= length else 0
            i = aligned + 4
            kind = word & 0xFF
            if kind == 3:
                builder.text_buffer.append("\u00ad")
                soft_hyphen_at_end = True
                continue
            builder.flush_text()
            if kind == 1:
                builder.current_items.append(
                    PageNumberMark(style_slots=builder.style_slots)
                )
            elif kind == 2:
                builder.current_items.append(
                    ChapterNumberMark(style_slots=builder.style_slots)
                )
            elif kind == 4:
                builder.current_items.append(
                    HeadingNumberMark(
                        tag=(word >> 8) & 0xFFFFFF,
                        style_slots=builder.style_slots,
                    )
                )
            soft_hyphen_at_end = False
            continue
        if byte == 0x12:
            # Horizontal-space/tab run: the aligned first word is an explicit
            # advance in millipoints (signed: negative kerns backward), which
            # Impression uses to hand-position table columns when its editor
            # has calculated the gaps from the real font metrics.  Preserve
            # it as an explicit TabMark advance so reflow doesn't snap to a
            # style ruler that may not have been used for that line.
            aligned = _align_after_control(i)
            words, i = _read_zero_terminated_words(data, aligned)
            space = binary.s32(data, aligned) if words else 0
            builder.flush_text()
            builder.current_items.append(TabMark(space=space))
            continue
        if byte == 0x13:
            # Embedded-frame reference: a 24-byte record follows the
            # aligned control prefix (length word, type word = 1, two
            # unknown words, then the frame's embed tag at +12).
            aligned = _align_after_control(i)
            embed_tag = (
                binary.u32(data, aligned + 12)
                if aligned + 16 <= length
                else 0
            )
            i = aligned + 24
            builder.flush_text()
            builder.current_items.append(
                EmbedMark(embed_tag=embed_tag, style_slots=builder.style_slots)
            )
            continue
        if byte == 0x14:
            # Special-character escape: the character byte follows
            # immediately, then the stream re-aligns to a word boundary.
            # A hyphen here is Impression's discretionary line-break
            # hyphen: record it as a soft hyphen so reflow can break the
            # word (with a visible '-') or hide it if the word still fits.
            i += 1
            if i < length:
                if data[i] == 0x2D:
                    builder.text_buffer.append("\u00ad")
                    soft_hyphen_at_end = True
                else:
                    builder.text_buffer.append(encoding.decode_byte(data[i]))
                    soft_hyphen_at_end = False
            i = _align_after_control(i)
            continue
        if byte == 0x15:
            # Margin-override pair (two words).
            i = _align_after_control(i) + 8
            continue
        if byte == 0x16:
            # Line-width override pair (two words).
            i = _align_after_control(i) + 8
            continue
        if byte == 0x18:
            # Composite formatting block carrying five words.
            i = _align_after_control(i) + 20
            continue
        if byte == 0x1D:
            # Kerning tuple: four words of adjustments.
            i = _align_after_control(i) + 16
            continue
        # Other low control bytes are treated as single-byte opcodes with
        # no payload in this best-effort reader.
        i += 1
    if soft_hyphen_at_end:
        builder.soft_hyphen_at_end = True


def parse_legacy_story(data: bytes, start_offset: int) -> Story:
    """Decode the legacy block chain describing one frame's text story.

    *data* is the content item's bytes and *start_offset* is the frame's
    offset within that item.  Malformed or trailing bytes end parsing rather
    than raising, matching the package's best-effort conversion policy.
    """
    builder = _LegacyStoryBuilder()

    def seek_block(pos: int) -> int:
        # A block header has a non-zero type byte and a byte length divisible
        # by four.  Scanning forward tolerates leading zero padding or a few
        # stray words left by the editor.
        while pos + 4 <= len(data):
            word = binary.u32(data, pos)
            if (word & 0xFF) != 0 and (((word >> 8) & 0xFFFFFF) % 4) == 0:
                return pos
            pos += 4
        return len(data)

    pos = seek_block(start_offset)
    seen_setup = False
    last_line_trailing = True
    saw_line = False
    while pos + 4 <= len(data):
        start = pos
        header = binary.u32(data, pos)
        block_type = header & 0xFF
        block_length = (header >> 8) & 0xFFFFFF
        pos += 4
        if block_length < 8:
            break
        end_word_offset = start + block_length - 4
        if end_word_offset + 4 > len(data):
            break
        end_word = binary.u32(data, end_word_offset)
        if (end_word & 0xFFFFFF00) != (header & 0xFFFFFF00):
            break
        body = data[start + 4 : end_word_offset]
        pos = end_word_offset + 4

        if block_type == 0x01:
            # End-of-content marker for this frame.
            break
        if block_type == 0x02:
            # A frame setup block precedes the text lines and carries style
            # hints.  Seeing a second setup means the following blocks belong
            # to another frame in the same content item; stop here.
            if seen_setup:
                break
            seen_setup = True
            # Word 0 is a frame offset and word 1 is zero; the zero-terminated
            # words after those are the style slots active at frame start.
            if len(body) >= 12:
                words = []
                cursor = 8
                while cursor + 4 <= len(body):
                    word = binary.u32(body, cursor)
                    cursor += 4
                    if word == 0:
                        break
                    words.append(word)
                builder.style_stack = [word & 0xFF for word in words]
            continue

        if (block_type & 0x05) == 0x05:
            # The block type's 0x20 bit marks the trailing line of a
            # paragraph.  (The high nibble also varies with per-line
            # style/justification changes -- e.g. a style change inside a
            # paragraph can set 0x80 -- so it must not be treated as a
            # paragraph-start boundary; paragraphs are ended by the 0x20
            # flag and the line's own CR controls.)
            trailing = bool(block_type & 0x20)
            saw_line = True
            last_line_trailing = trailing
            if len(body) >= 16:
                # The first 16 bytes are line geometry (unused for plain-text
                # extraction); the actual inline-coded text follows.
                _decode_legacy_text_line(body[16:], builder)
            if trailing:
                builder.finish_paragraph()
            else:
                builder.add_space_between_lines()
            continue
        # Unknown block types are skipped; the next block is examined.
    return builder.finish(continues=saw_line and not last_line_trailing)
