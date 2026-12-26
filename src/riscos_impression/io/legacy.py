"""Loading of legacy (v14/v20/v21/v22) Impression documents.

Older Impression releases stored directory-mode documents as chapter files
(``Text`` and ``StoryN``) described by a mapping table, rather than the
later object-dictionary / master-dictionary pair.  This module reconstructs
those documents into the same model the output converters consume.

The key concept is a *virtual content address space*: the legacy mapping
table lists every text chunk and picture in order, and the loader assigns
each one a synthetic address starting at the end of ``!DocData``.  Frames
refer to an item index in that table plus an offset within the item, which
this module resolves back to the actual chapter file bytes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from riscos_impression import binary
from riscos_impression.io.source import (
    DocumentSource,
    resolve_riscos_entry,
    strip_riscos_suffix,
    text_chunk_length,
)
from riscos_impression.log import ConversionLog
from riscos_impression.model.dictionary import DictionaryEntry, DictionaryEntryType
from riscos_impression.model.document import (
    FileHeader,
    ImpressionDocument,
    ImpressionFormatError,
)
from riscos_impression.model.document_tree import Chapter, PageGroup
from riscos_impression.model.frames import (
    ObjectRecord,
    ObjectType,
    Section,
    resolve_object_type,
)
from riscos_impression.model.legacy import (
    LegacyHeader,
    LegacyRawFrame,
    LegacyRawPage,
    parse_legacy_frame,
    parse_legacy_header,
    parse_legacy_page_body,
    parse_legacy_pages,
    parse_legacy_story,
)
from riscos_impression.model.story import Story
from riscos_impression.model.styles import parse_style_table


@dataclass
class _FileSignature:
    """Features of one chapter directory, used to match it to a mapping
    table signature.  The mapping table does not name chapters; it only
    describes their Text file length, chunk identities and Story sizes."""

    directory: Path
    text_file: Optional[Path]
    length: int
    identities: list[int]
    id_addresses: dict[int, tuple[int, int]]
    stories: dict[int, int]


@dataclass(frozen=True)
class _ContentRange:
    """A slice of a chapter file occupying a range of virtual addresses."""

    path: Path
    start_within: int
    end_within: int


@dataclass
class LegacyContentResolver:
    """Resolve a legacy frame's (content-table item, offset) reference to
    bytes, either from the virtual directory layout or a single file."""

    content_offsets: list[int]
    ranges: dict[tuple[int, int], Optional[_ContentRange]]
    docdata: bytes
    directory_mode: bool
    _file_cache: dict[Path, bytes] = field(default_factory=dict)

    def _read_file(self, path: Path) -> bytes:
        data = self._file_cache.get(path)
        if data is None:
            data = path.read_bytes()
            self._file_cache[path] = data
        return data

    def read_content(self, item: int, offset: int) -> bytes:
        """Return the content bytes for table *item* starting at *offset*.

        The content-table offsets mark the start of each element; repeated
        consecutive offsets represent zero-length placeholders/new-file
        markers.  The extent of an item is therefore found by scanning
        forward to the next distinct offset, matching how the reference
        converter treats duplicate offsets.
        """
        # The final content-table entry is the end sentinel, not a real item.
        if item < 0 or item >= len(self.content_offsets) - 1:
            return b""
        address = self.content_offsets[item]
        amount = 0
        for index in range(item + 1, len(self.content_offsets)):
            delta = self.content_offsets[index] - address
            if delta != 0:
                amount = delta
                break
        if amount <= 0:
            return b""
        if not self.directory_mode:
            # Legacy single-file documents keep content at file offsets.
            return self.docdata[address : address + amount]
        # Directory mode: virtual addresses are contiguous, so find the
        # mapped chapter-file slice containing this address.
        for (start, end), content_range in self.ranges.items():
            if start <= address < end:
                if content_range is None:
                    return b""
                file_offset = content_range.start_within + (address - start)
                data = self._read_file(content_range.path)
                return data[file_offset : min(file_offset + amount, content_range.end_within)]
        return b""


class LegacyImpressionDocument(ImpressionDocument):
    """An ImpressionDocument whose stories/pictures were decoded directly
    from a legacy content block stream rather than via the v28 dictionary."""

    def __init__(
        self,
        *args,
        legacy_stories: dict[int, Story],
        legacy_story_bytes: dict[int, bytes],
        legacy_pictures: dict[int, bytes],
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._legacy_stories = legacy_stories
        self._legacy_story_bytes = legacy_story_bytes
        self._legacy_pictures = legacy_pictures

    def story_bytes(self, entry: DictionaryEntry) -> bytes:
        return self._legacy_story_bytes.get(entry.index, b"")

    def picture_bytes(self, entry: DictionaryEntry) -> bytes:
        return self._legacy_pictures.get(entry.index, b"")

    def story(self, entry: DictionaryEntry) -> Story:
        if entry.type is not DictionaryEntryType.TEXT:
            raise ValueError(f"dictionary entry {entry.index} is not a text story")
        try:
            return self._legacy_stories[entry.index]
        except KeyError as exc:
            raise ValueError(
                f"no legacy story for dictionary entry {entry.index}"
            ) from exc


def _scan_chapter_directories(path: Path) -> dict[int, Path]:
    """Find chapter directories, keyed by chapter number.

    ``MasterChap`` gets key 0 so it sorts before real chapters; chapter
    names are matched case-insensitively because RISC OS filing systems
    are (extracted Linux trees may be upper-case).
    """
    chapters: dict[int, Path] = {}
    for entry in path.iterdir():
        if not entry.is_dir():
            continue
        base = strip_riscos_suffix(entry.name).casefold()
        if base.startswith("chapter"):
            suffix = base[7:]
            if suffix.isdigit():
                chapters[int(suffix)] = entry
        elif base.startswith("masterch"):
            chapters[0] = entry
    return chapters


def _build_file_signature(directory: Path) -> _FileSignature:
    """Summarise a chapter directory: its Text file chunks and StoryN sizes."""
    text_file = None
    try:
        text_file = resolve_riscos_entry(directory, "Text")
    except FileNotFoundError:
        # A chapter can exist without a Text file (e.g. pictures only).
        pass

    identities: list[int] = []
    id_addresses: dict[int, tuple[int, int]] = {}
    length = 0
    if text_file is not None:
        data = text_file.read_bytes()
        length = len(data)
        pos = 0
        # Text file chunks are an 8-byte header (total length, chunk id)
        # followed by the payload; the id is what mapping entries reference.
        while pos + 8 <= len(data):
            next_length = text_chunk_length(binary.u32(data, pos), len(data) - pos)
            if next_length is None:
                break
            ident = binary.u32(data, pos + 4)
            identities.append(ident)
            id_addresses[ident] = (pos + 8, pos + next_length)
            pos += next_length

    stories: dict[int, int] = {}
    for entry in directory.iterdir():
        if not entry.is_file() or entry.name.lower().endswith(".inf"):
            continue
        # Strip a comma filetype suffix and any DOS-style extension before
        # pulling the StoryN number out of the name.
        stem = entry.name.split(",", 1)[0].split(".", 1)[0]
        if not stem.casefold().startswith("story"):
            continue
        number = stem[5:]
        if number.isdigit():
            stories[int(number)] = entry.stat().st_size

    return _FileSignature(
        directory=directory,
        text_file=text_file,
        length=length,
        identities=identities,
        id_addresses=id_addresses,
        stories=stories,
    )


def _parse_mapping_signatures(
    data: bytes, header: LegacyHeader
) -> list[dict]:
    """Decode the legacy mapping table into one description per chapter.

    Entries are fixed-stride blocks.  The low three bits of the first word
    identify: 3 = a new Text file (with its length at +8), 2 = a text-chunk
    identity (at +4), 1 = a StoryN file (number at +4, length at +8), and
    4 = a zero-length placeholder.  A new Text-file entry ends the previous
    signature.
    """
    block_size = 0x28 if header.version in (20, 21, 22) else 0x20
    start = header.mapping
    end = min(header.content_table, len(data))
    if start >= end:
        return []
    signatures: list[dict] = []
    current_length: Optional[int] = None
    current_elements: list[tuple] = []
    pos = start
    while pos + 4 <= end:
        word = binary.u32(data, pos)
        kind = word & 0x07
        if kind == 4:  # placeholder
            current_elements.append(("placeholder", binary.u32(data, pos + 4)))
        elif kind == 3:  # start of a Text file signature
            if current_length is not None:
                signatures.append(
                    {"length": current_length, "elements": current_elements}
                )
            current_elements = [("new file", word)]
            current_length = binary.u32(data, pos + 8)
        elif kind == 2:  # text chunk identity within current file
            current_elements.append(("identity", binary.u32(data, pos + 4)))
        elif kind == 1:  # picture StoryN file
            current_elements.append(
                (
                    "story",
                    binary.u32(data, pos + 4),
                    binary.u32(data, pos + 8),
                )
            )
        else:
            current_elements.append(("other", word))
        pos += block_size
    if current_length is not None:
        signatures.append({"length": current_length, "elements": current_elements})
    return signatures


def _signature_matches(
    signature: dict,
    file_signature: _FileSignature,
    *,
    require_length: bool = True,
    allow_missing_stories: bool = False,
    allow_short_pictures: bool = False,
) -> bool:
    """Return True if a mapping signature describes *file_signature*.

    Matching primarily uses the Text file length plus the ordered sequence of
    Text chunk ids and the StoryN numbers/sizes, because mapping entries
    carry no chapter directory names.  Some v14 documents have a mapping
    length word that does not agree with the actual extracted Text file size
    (while their chunk ids and Story sizes still agree), so the caller can
    retry with *require_length=False* as a fallback.  Likewise a real disc
    image may be missing an orphan StoryN file; *allow_missing_stories*
    ignores absent story files after the stricter passes have failed.
    A shorter picture file can be accepted when the chapter's text still
    identifies it unambiguously.
    """
    if require_length and file_signature.length != signature["length"]:
        return False
    identity_index = 0
    for element in signature["elements"]:
        if element[0] == "identity":
            if identity_index >= len(file_signature.identities):
                return False
            if element[1] != file_signature.identities[identity_index]:
                return False
            identity_index += 1
        elif element[0] == "story":
            number, length = element[1], element[2]
            if number not in file_signature.stories:
                if allow_missing_stories:
                    continue
                return False
            actual = file_signature.stories[number]
            if actual != length and not (allow_short_pictures and 0 < actual < length):
                return False
    return identity_index == len(file_signature.identities)


def _build_directory_content_resolver(
    source: DocumentSource, data: bytes, header: LegacyHeader,
    *, log: Optional[ConversionLog] = None,
) -> LegacyContentResolver:
    """Match chapter directories to mapping signatures and build the virtual
    content address map used by frames."""
    signatures = _parse_mapping_signatures(data, header)
    chapter_directories = _scan_chapter_directories(source.path)
    file_signatures = {
        directory: _build_file_signature(directory)
        for directory in chapter_directories.values()
    }
    if 0 not in chapter_directories:
        # A document may legitimately have no master pages; the mapping
        # table still has a zero-length signature for the empty MasterChap.
        file_signatures[source.path / "MasterChap"] = _FileSignature(
            directory=source.path / "MasterChap",
            text_file=None,
            length=0,
            identities=[],
            id_addresses={},
            stories={},
        )

    content_list: list[tuple[Optional[_FileSignature], dict]] = []
    unused = dict(file_signatures)
    for index, signature in enumerate(signatures):
        elements = signature["elements"]
        if signature["length"] == 0 and all(
            kind in ("new file", "placeholder") for kind, *_ in elements
        ):
            # Empty mappings can have no chapter directory. Their markers
            # still occupy content-table indices used by later frames.
            content_list.append((None, signature))
            continue
        match = None
        # Prefer exact length matches among as-yet-unused directories.  A
        # second pass ignores the (occasionally stale in v14) length word
        # and picks the closest-sized unused directory by ids/stories.
        match_options = (
            (True, False),
            (False, False),
            (True, True),
            (False, True),
        )
        for require_length, allow_missing in match_options:
            candidates = [
                (directory, file_signature)
                for directory, file_signature in unused.items()
                if _signature_matches(
                    signature,
                    file_signature,
                    require_length=require_length,
                    allow_missing_stories=allow_missing,
                )
            ]
            if candidates:
                candidates.sort(
                    key=lambda item: abs(item[1].length - signature["length"])
                )
                match = candidates[0]
                break
        if match is None:
            # Documents can contain genuinely identical chapters; allow a
            # directory to satisfy more than one mapping entry.
            for require_length, allow_missing in match_options:
                candidates = [
                    (directory, file_signature)
                    for directory, file_signature in file_signatures.items()
                    if _signature_matches(
                        signature,
                        file_signature,
                        require_length=require_length,
                        allow_missing_stories=allow_missing,
                    )
                ]
                if candidates:
                    candidates.sort(
                        key=lambda item: abs(item[1].length - signature["length"])
                    )
                    match = candidates[0]
                    break
        if match is None:
            candidates = [
                (directory, file_signature)
                for directory, file_signature in unused.items()
                if file_signature.identities
                and _signature_matches(signature, file_signature, allow_short_pictures=True)
            ]
            if len(candidates) == 1:
                match = candidates[0]
        if match is None:
            raise ImpressionFormatError(
                f"legacy document mapping entry {index} does not match any "
                "chapter directory"
            )
        unused.pop(match[0], None)
        content_list.append((match[1], signature))

    ranges: dict[tuple[int, int], Optional[_ContentRange]] = {}
    content_offsets: list[int] = []
    # Virtual addresses start just past !DocData so they cannot be confused
    # with offsets into the header file itself.
    address = header.content
    for file_signature, signature in content_list:
        if file_signature is None:
            content_offsets.extend([address] * len(signature["elements"]))
            continue
        directory = file_signature.directory
        for element in signature["elements"]:
            # Every table element gets an offset entry, including zero-length
            # placeholder/new-file markers, so frame item indices line up.
            content_offsets.append(address)
            kind = element[0]
            if kind == "story":
                number, length = element[1], element[2]
                try:
                    story_path = resolve_riscos_entry(directory, f"Story{number}")
                except FileNotFoundError:
                    # A missing orphan story file (seen in real disc extractions)
                    # should leave a hole in the virtual address map rather than
                    # failing the whole document; any frame pointing at it will
                    # simply have no content.
                    ranges[(address, address + length)] = None
                else:
                    available = file_signature.stories[number]
                    if available < length and log is not None:
                        log.best_effort(
                            "picture",
                            f"picture has {available} of {length} bytes declared in the mapping",
                            f"{directory.name}/Story{number}",
                        )
                    ranges[(address, address + length)] = _ContentRange(
                        story_path, 0, available
                    )
                address += length
            elif kind == "identity":
                start_within, end_within = file_signature.id_addresses.get(
                    element[1], (0, 0)
                )
                length = end_within - start_within
                if file_signature.text_file is not None and length > 0:
                    ranges[(address, address + length)] = _ContentRange(
                        file_signature.text_file, start_within, end_within
                    )
                else:
                    ranges[(address, address)] = None
                address += length
            else:
                ranges[(address, address)] = None
    content_offsets.append(address)
    # N.B. the header's own content-table word array is not used here: at
    # least one real v20 document's copy disagrees with the mapping table,
    # while regenerating offsets from the mapping keeps item indices and
    # file ranges consistent.
    return LegacyContentResolver(
        content_offsets=content_offsets,
        ranges=ranges,
        docdata=data,
        directory_mode=True,
    )


def _build_single_file_content_resolver(
    data: bytes, header: LegacyHeader
) -> LegacyContentResolver:
    """Resolver for a legacy single-file document, where content-table
    offsets are direct file offsets into the document data block."""
    content_offsets = [
        binary.u32(data, offset)
        for offset in range(header.content_table, header.master_pages, 4)
    ]
    return LegacyContentResolver(
        content_offsets=content_offsets,
        ranges={},
        docdata=data,
        directory_mode=False,
    )


@dataclass
class _DecodedContent:
    dictionary_index: int
    entry: DictionaryEntry
    story: Optional[Story] = None
    raw_bytes: bytes = b""


class _ContentStore:
    """Synthesizes v28-style dictionary entries for legacy frame contents.

    Legacy frames point at (item, offset) content references; the common
    converters expect a dictionary index and a Story or picture.  This
    adapter assigns each unique reference an index and decodes its content
    once, reusing it if the same reference appears on multiple pages.
    """

    def __init__(self, resolver: LegacyContentResolver):
        self.resolver = resolver
        self.entries: list[DictionaryEntry] = []
        self.stories: dict[int, Story] = {}
        self.story_bytes: dict[int, bytes] = {}
        self.pictures: dict[int, bytes] = {}
        self._by_ref: dict[tuple[int, int], _DecodedContent] = {}

    def index_for(self, raw_frame: LegacyRawFrame) -> int:
        if raw_frame.content_item < 0:
            return -1
        if raw_frame.content_item >= len(self.resolver.content_offsets) - 1:
            return -1
        key = (raw_frame.content_item, raw_frame.content_offset)
        if key in self._by_ref:
            return self._by_ref[key].dictionary_index

        raw = self.resolver.read_content(
            raw_frame.content_item, raw_frame.content_offset
        )
        if not raw:
            return -1

        index = len(self.entries)
        magic4 = raw[:4]
        # Legacy picture content is recognised by the embedded file's own
        # magic bytes; the frame's record type alone is not enough because
        # some picture/blank frames have no useful content reference.
        if magic4 == b"Draw":
            entry = DictionaryEntry(
                index=index,
                type=DictionaryEntryType.PICTURE,
                id=raw_frame.content_item,
                types=0xAFF,
            )
            self.entries.append(entry)
            self.pictures[index] = raw
            decoded = _DecodedContent(index, entry, raw_bytes=raw)
        elif magic4 == b"Top!":
            # Old ArtWorks files start with the "Top!" signature.
            entry = DictionaryEntry(
                index=index,
                type=DictionaryEntryType.PICTURE,
                id=raw_frame.content_item,
                types=0xD94,
            )
            self.entries.append(entry)
            self.pictures[index] = raw
            decoded = _DecodedContent(index, entry, raw_bytes=raw)
        elif raw.lstrip(b"\x00")[:4] == b"%!PS":
            entry = DictionaryEntry(
                index=index,
                type=DictionaryEntryType.PICTURE,
                id=raw_frame.content_item,
                types=0xFF5,
            )
            self.entries.append(entry)
            self.pictures[index] = raw.lstrip(b"\x00")
            decoded = _DecodedContent(index, entry, raw_bytes=raw)
        else:
            entry = DictionaryEntry(
                index=index,
                type=DictionaryEntryType.TEXT,
                id=raw_frame.content_item,
                types=0,
            )
            story = parse_legacy_story(raw, raw_frame.content_offset)
            self.entries.append(entry)
            self.stories[index] = story
            self.story_bytes[index] = raw
            decoded = _DecodedContent(index, entry, story=story, raw_bytes=raw)
        self._by_ref[key] = decoded
        return index


def _make_records(
    raw_page: LegacyRawPage, store: _ContentStore, version: int
) -> tuple[ObjectRecord, ...]:
    """Build common ObjectRecord wrappers for a legacy page's frames."""
    records: list[ObjectRecord] = []
    for raw_frame in raw_page.frames:
        object_type = resolve_object_type(raw_frame.raw_type)
        dictionary_index = store.index_for(raw_frame)
        frame = parse_legacy_frame(raw_frame, dictionary_index, version)
        if frame is None:
            # Unrecognised frame type: skip rather than inventing a frame.
            continue
        records.append(
            ObjectRecord(
                # Use the block's own document offset as the record offset so
                # DDL/table code has a stable unique identifier per frame.
                offset=raw_frame.address,
                raw_type=raw_frame.raw_type,
                type=object_type or ObjectType.UNKNOWN,
                length=len(raw_frame.body) + 8,
                value=frame,
            )
        )
    return tuple(records)


def _build_page_group(
    raw_page: LegacyRawPage,
    store: _ContentStore,
    version: int,
    master_page: Optional[PageGroup] = None,
) -> PageGroup:
    return PageGroup(
        page=parse_legacy_page_body(raw_page),
        offset=raw_page.address,
        records=_make_records(raw_page, store, version),
        master_page=master_page,
    )


def load_legacy_document(
    source: DocumentSource, data: bytes
) -> LegacyImpressionDocument:
    """Load a legacy v20/v22 document into the common document model."""
    header = parse_legacy_header(data)
    styles = parse_style_table(data, header.stylebase, version=header.version)

    load_log = ConversionLog()
    if source.directory_mode:
        resolver = _build_directory_content_resolver(source, data, header, log=load_log)
    else:
        resolver = _build_single_file_content_resolver(data, header)

    raw_master_pages, raw_chapter_pages = parse_legacy_pages(data, header)
    store = _ContentStore(resolver)

    master_page_groups = [
        _build_page_group(page, store, header.version) for page in raw_master_pages
    ]

    # Old documents have no XSECT records; the chapter number packed into
    # each chapter page's word 24 is what groups pages into chapters.
    by_chapter: dict[int, list[LegacyRawPage]] = {}
    for raw_page in raw_chapter_pages:
        chapter_number = raw_page.chapter or 0
        by_chapter.setdefault(chapter_number, []).append(raw_page)

    chapters: list[Chapter] = []
    for chapter_number in sorted(by_chapter):
        raw_pages = by_chapter[chapter_number]
        page_groups: list[PageGroup] = []
        for raw_page in raw_pages:
            # The page's definition word is a direct index into the master
            # page list (e.g. 2/3 select the left/right master pair).
            definition = raw_page.definition
            master = (
                master_page_groups[definition]
                if definition is not None
                and 0 <= definition < len(master_page_groups)
                else None
            )
            page_groups.append(
                _build_page_group(raw_page, store, header.version, master)
            )

        master_page_1 = page_groups[0].master_page if page_groups else None
        master_page_2 = None
        for page in page_groups:
            if page.master_page is not None and page.master_page is not master_page_1:
                master_page_2 = page.master_page
                break

        first_number = (
            raw_pages[0].definition
            if raw_pages and raw_pages[0].definition is not None
            else 0
        )
        start_page_number = (
            raw_pages[0].page_number
            if raw_pages and raw_pages[0].page_number is not None
            else 1
        )
        section = Section(
            create_number=chapter_number,
            master_page_index=first_number,
            start_page_number=start_page_number,
            override_start_page=False,
            start_on_right=False,
            copy_previous=False,
            start_chapter_number=chapter_number,
            override_start_chapter=False,
        )
        chapters.append(
            Chapter(
                section=section,
                offset=raw_pages[0].address if raw_pages else 0,
                master_page_1=master_page_1,
                master_page_2=master_page_2,
                pages=tuple(page_groups),
            )
        )

    # Build a v28-shaped header object for the converters' benefit (DDL uses
    # contents2 as an epoch stride; logs/formatting read version and
    # contents fields).  Legacy headers have no colour/numbering/dictionary
    # offsets, so those table fields are zero and the synthesized dictionary
    # lives on the document instead.
    synthesized_header = FileHeader(
        v1=binary.u32(data, 0) if len(data) >= 4 else 0,
        magic=binary.u32(data, 4) if len(data) >= 8 else 0,
        version=header.version,
        colour1=0,
        colour2=0,
        colour3=0,
        tints=0,
        stylebase=header.stylebase,
        x3=0,
        x4=0,
        x5=0,
        numbers=0,
        numbers_end=0,
        x8=0,
        x9=0,
        x10=0,
        dict1=0,
        dict2=0,
        mdict1=0,
        mdict2=0,
        masterpages1=header.master_pages,
        masterpages2=header.master_pages,
        mainpages1=header.chapter_pages,
        mainpages2=header.chapter_pages,
        contents1=header.content,
        contents2=len(data),
        oldname=header.oldname,
    )

    return LegacyImpressionDocument(
        source=source,
        header=synthesized_header,
        colours=[],
        styles=styles,
        numbering=[],
        dictionary=store.entries,
        master_dictionary=[],
        master_pages=master_page_groups,
        chapters=chapters,
        load_log=load_log,
        legacy_stories=store.stories,
        legacy_story_bytes=store.story_bytes,
        legacy_pictures=store.pictures,
    )


def is_legacy_document(data: bytes) -> bool:
    """True if *data* carries a legacy header version supported here."""
    if len(data) < 12:
        return False
    version = binary.u32(data, 8)
    return version in (14, 20, 21, 22)
