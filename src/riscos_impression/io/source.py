"""Uniform byte access to an Impression document, regardless of whether it
is stored as a single file or as a directory (``!DocData`` plus separate
story/picture files).

See docs/impression-documents.xml, "Document storage: single file versus
directory mode".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from riscos_impression import binary

DOCDATA_NAME = "!DocData"
TEXT_CHUNK_HEADER_SIZE = 8


def strip_riscos_suffix(name: str) -> str:
    """Strip a RISC OS comma filetype suffix (``,ff9``, ``,D87``, ...),
    if present, leaving the underlying name."""
    if "," in name:
        return name.rsplit(",", 1)[0]
    return name


def text_chunk_length(raw_length: int, remaining: int) -> Optional[int]:
    """Decode a textchunkstr length word and check it fits *remaining* bytes.

    The documented field is a 32-bit total length, but real directory-mode
    documents have been seen with non-zero bits in the top byte of the first
    chunk's length word (for example ``0x4000476c`` where the next chunk
    begins 18284 bytes later).  Fall back to the low 24 bits when the full
    word is implausibly large, matching the 24-bit length convention used by
    the legacy content-block headers.
    """
    candidates = (raw_length, raw_length & 0x00FFFFFF)
    for length in candidates:
        if 8 <= length <= remaining:
            return length
    return None


def resolve_riscos_entry(
    directory: Path, wanted_name: str, *, is_dir: bool = False
) -> Path:
    """Find *wanted_name* inside *directory*, the way a RISC OS filing system
    would when files have been extracted onto a case-sensitive filesystem.

    RISC OS names are case-insensitive, and extracted trees commonly carry
    comma filetype suffixes with paired ``.inf`` sidecars (for example
    ``!DOCDATA,D87`` plus ``!DOCDATA,D87.inf``, ``CHAPTER5/TEXT,D88``,
    ``STORY10,AFF``). Match the base name case-insensitively, skip ``.inf``
    sidecars, and prefer an exact unsuffixed match if several exist.

    Raises ``FileNotFoundError`` if nothing matches.
    """
    matches = []
    for entry in directory.iterdir():
        if entry.name.lower().endswith(".inf"):
            continue
        if entry.is_dir() != is_dir:
            continue
        if strip_riscos_suffix(entry.name).casefold() == wanted_name.casefold():
            matches.append(entry)
    if not matches:
        kind = "directory" if is_dir else "file"
        raise FileNotFoundError(
            f"required {kind} {wanted_name!r} not found in {directory}"
        )
    matches.sort(key=lambda entry: (entry.name != wanted_name, "," in entry.name, entry.name))
    return matches[0]


@dataclass
class DocumentSource:
    """Access to one Impression document's raw data.

    ``docdata`` holds the document-data block: the fixed file header and
    every table addressed by offset from it (colours, styles, numbering,
    dictionary, and the master-page and main-page object-record streams).
    In directory mode, this is the whole of the ``!DocData`` file; in
    single-file mode, it is the whole of the input file, which may also
    have story/picture data appended after the tables, addressed by
    absolute file offset via the master dictionary (see
    ``model.dictionary``).

    Directory-mode story and picture files (``MasterChap``, ``ChapterN``,
    and their ``Text``/``StoryN`` files) are read with
    ``read_picture_file``/``read_text_chunk`` below, given a directory
    name; mapping a dictionary entry to that directory name needs the
    decoded dictionary and chapter structure, so it lives on
    ``model.document.ImpressionDocument`` instead (see
    ``model.dictionary.chapter_index_for``).
    """

    path: Path
    directory_mode: bool
    docdata: bytes

    @classmethod
    def open(cls, path: str | Path) -> "DocumentSource":
        path = Path(path)
        directory_mode = path.is_dir()
        docdata_path = (
            resolve_riscos_entry(path, DOCDATA_NAME) if directory_mode else path
        )
        docdata = docdata_path.read_bytes()
        return cls(path=path, directory_mode=directory_mode, docdata=docdata)

    def chapter_directory(self, chapter_directory: str) -> Path:
        """Resolve a directory-mode chapter subdirectory, tolerating RISC OS
        case differences and comma filetype suffixes."""
        return resolve_riscos_entry(self.path, chapter_directory, is_dir=True)

    def read_picture_file(self, chapter_directory: str, story_id: int) -> bytes:
        """Read a directory-mode DCPICT entry's whole StoryN file."""
        directory = self.chapter_directory(chapter_directory)
        return resolve_riscos_entry(
            directory, f"Story{story_id}"
        ).read_bytes()

    def read_text_chunk(self, chapter_directory: str, chunk_id: int) -> bytes:
        """Read a directory-mode DCTEXT entry's chunk from a chapter's
        Text file, scanning textchunkstr-framed chunks by id; see
        "Directory layout and story files"."""
        directory = self.chapter_directory(chapter_directory)
        data = resolve_riscos_entry(directory, "Text").read_bytes()
        pos = 0
        while pos + TEXT_CHUNK_HEADER_SIZE <= len(data):
            length = text_chunk_length(binary.u32(data, pos), len(data) - pos)
            if length is None:
                break
            found_id = binary.u32(data, pos + 4)
            if found_id == chunk_id:
                return data[pos + TEXT_CHUNK_HEADER_SIZE : pos + length]
            pos += length
        raise LookupError(
            f"text chunk {chunk_id} not found in {chapter_directory}/Text"
        )
