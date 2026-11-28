"""Lexical candidate channel (experimental, report-only).

The n-gram channel misses a reworded copy of a benchmark item: a paraphrase keeps
most of the item's words but few of its 13-word runs. The lexical channel looks for
that trace. ``build_lexical_index`` writes ``<index>.lexical`` from the index's item
text sidecar: for each rare word, word pair and number pair of the items, the items
that hold it and its share of each item's weight. A scan with ``--lexical-index``
then lists, for every sub-document, the items whose features it covers within one
window of normalized tokens (``lexical_candidates/<shard>.ndjson``).

Candidates are leads for review, not findings: they never flag a document, and the
``filter`` command ignores them. The scoring itself lives in Rust (``src/lexical.rs``);
see ``docs/experimental-lexical-candidates.md`` for the method and its evaluation.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from corpus_assay import formats
from corpus_assay.constants import ITEMS_TEXT_SUFFIX

LEXICAL_SUFFIX = ".lexical"
# Version of the records in lexical_candidates/<shard>.ndjson; mirrors
# LEXICAL_RECORD_SCHEMA_VERSION in src/scan.rs.
LEXICAL_RECORD_SCHEMA_VERSION = 1
LEXICAL_FORMAT_VERSION = 1

# Build defaults: a feature held by more than this many items (or this share of
# them) carries no evidence. See docs/experimental-lexical-candidates.md.
DEFAULT_MAX_DF = 10
DEFAULT_MAX_SHARE = 0.2
# Scan defaults.
DEFAULT_THRESHOLD = 0.45
DEFAULT_MIN_FEATURES = 15
DEFAULT_MAX_CANDIDATES = 5


@dataclass(frozen=True)
class LexicalBuildStats:
    n_items: int
    uncovered_items: int
    features_seen: int
    features_kept: int
    postings: int
    longest_posting: int


def lexical_index_path(index_path: str | Path) -> Path:
    """Default location of an index's lexical sidecar: ``<index>.lexical``."""
    p = Path(index_path)
    return p.with_name(f"{p.name}{LEXICAL_SUFFIX}")


def items_text_path(index_path: str | Path) -> Path:
    p = Path(index_path)
    return p.with_name(f"{p.name}{ITEMS_TEXT_SUFFIX}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_lexical_index(
    index_path: str | Path,
    out_path: str | Path | None = None,
    *,
    max_df: int = DEFAULT_MAX_DF,
    max_share: float = DEFAULT_MAX_SHARE,
) -> tuple[Path, LexicalBuildStats]:
    """Build the lexical sidecar of an index from its ``.items.text.jsonl``.

    Tokens come from the active normalization config, the same the scanner uses;
    the sidecar records that config's hash and the item text's sha256, and a scan
    refuses a sidecar that does not match its index.
    """
    from corpus_assay import _native
    from corpus_assay._version import dist_version

    index_path = Path(index_path)
    text_path = items_text_path(index_path)
    if not text_path.exists():
        raise FileNotFoundError(
            f"{text_path} not found: the lexical index is built from the item text "
            "sidecar, which indexes built before corpus-assay 0.2.0 lack. Rebuild "
            "the index with build-index."
        )
    out = Path(out_path) if out_path is not None else lexical_index_path(index_path)
    meta_path = index_path.with_name(f"{index_path.name}.meta.json")
    extra = {
        "library_version": dist_version(),
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "index": index_path.name,
        "items_text_sha256": _sha256(text_path),
        "index_meta_sha256": _sha256(meta_path) if meta_path.exists() else None,
        "ngram_config_hash": _native.ngram_config_hash(),
    }
    stats = _native.build_lexical_index_rust(
        str(text_path),
        str(out),
        max_df=max_df,
        max_share=max_share,
        extra_meta=json.dumps(extra),
    )
    return out, LexicalBuildStats(*stats)


def read_lexical_meta(path: str | Path) -> dict[str, Any]:
    """The JSON metadata of a lexical sidecar (without its vocabulary)."""
    with Path(path).open("rb") as f:
        header = formats.read_header(f)
        if header.file_type != formats.FileType.LEXICAL_POSTINGS:
            raise ValueError(
                f"{path} is not a lexical index (file type {header.file_type})"
            )
        (meta_len,) = struct.unpack("<Q", f.read(8))
        meta = json.loads(f.read(meta_len))
    meta.pop("vocab", None)
    return dict(meta)


def check_lexical_compatibility(
    index_path: str | Path, lexical_path: str | Path
) -> None:
    """Raise ``ValueError`` when a lexical sidecar was not built from this index's
    item text (item ids would point at the wrong items)."""
    lexical_path = Path(lexical_path)
    if not lexical_path.exists():
        raise ValueError(
            f"Lexical index {lexical_path} not found; build it with "
            f"`corpus-assay build-lexical-index --index {index_path}`."
        )
    meta = read_lexical_meta(lexical_path)
    if meta.get("format_version") != LEXICAL_FORMAT_VERSION:
        raise ValueError(
            f"Lexical index {lexical_path} has format version {meta.get('format_version')}; "
            f"this corpus-assay reads {LEXICAL_FORMAT_VERSION}. Rebuild it with build-lexical-index."
        )
    text_path = items_text_path(index_path)
    if not text_path.exists():
        raise ValueError(
            f"{text_path} not found; the lexical channel needs the item text sidecar."
        )
    if meta.get("items_text_sha256") != _sha256(text_path):
        raise ValueError(
            f"Lexical index {lexical_path} was built from different item text than "
            f"{text_path}; rebuild it with build-lexical-index."
        )
