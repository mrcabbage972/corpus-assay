"""Type stubs for the compiled Rust extension (``src/lib.rs``)."""

import os
from typing import IO, Any

__version__: str

def scan_stream_rust(
    input: IO[bytes] | str | os.PathLike[str],
    text_key: str | list[str],
    id_key: str | None,
    index_path: str,
    n: int,
    min_hits: int,
    min_coverage: float,
    index_backend: str = "auto",
    out_hits_path: str | None = None,
    packed_doc_sep: str | None = "<|endoftext|>",
    packed_doc_sep_typo: str | None = "<|endoftext}>",
    max_return_records: int | None = 500,
    stopgrams_path: str | None = None,
    gate_mode: str = "auto",
    min_longest_run: int = 0,
    spaced_path: str | None = None,
    spaced_min_loci: int = 3,
    spaced_ver_min_span: int = 17,
    spaced_ver_identity: float = 0.85,
    boilerplate_threshold: int = 50,
    messages_key: str | None = None,
    min_item_coverage: float = 0.0,
    out_item_best_path: str | None = None,
    exact_channel: str = "off",
    exact_min_chars: int = 12,
    confirm: bool = False,
    channel_counts: dict[str, int] | None = None,
    row_groups: tuple[int, int] | None = None,
    lexical_path: str | None = None,
    lexical_threshold: float = 0.45,
    lexical_min_features: int = 15,
    lexical_max_candidates: int = 5,
    out_lexical_path: str | None = None,
    lexical_counts: dict[str, int] | None = None,
    lexical_min_lcs: int = 19,
) -> tuple[int, int, list[str], int]:
    """Scan a Parquet stream; returns ``(scanned, contaminated, records, empty)``.

    ``text_key`` is one text column or a list of them; ``messages_key`` names an
    optional ``list<struct{role, content}>`` chat column. Each text, and each chat
    turn, is scanned as its own sub-document(s). ``packed_doc_sep=None`` turns
    packed-document splitting off; ``max_return_records`` of ``None`` or ``0``
    returns every flagged record. ``min_item_coverage`` > 0 also flags a document
    holding that share of one item's n-grams (union mode) or requires it of the
    flagging item (item mode). ``out_item_best_path`` receives, as JSON, the best
    single-document coverage of each item with a hit (needs item postings).

    ``exact_channel`` (``off`` / ``short`` / ``all``) turns on the exact-match
    channel over questions of at least ``exact_min_chars`` characters, and
    ``confirm`` the copy-vs-variant evidence; both need the index's
    ``.items.text.jsonl``. ``channel_counts``, when given, receives the flagged
    sub-documents per enabled channel (``ngram``, ``spaced``, ``exact``).

    ``input`` is a Parquet file path (read in place) or a binary file-like object
    (copied to a temporary file first). ``row_groups=(start, end)`` reads only
    that half-open range of the file's row groups; ``row_index`` in the records
    still counts rows from the start of the file.

    ``lexical_path`` turns on the experimental lexical candidate channel
    (report-only): each sub-document is scored against that ``.lexical`` index and
    its candidates are written as JSON lines to ``out_lexical_path``;
    ``lexical_counts`` receives ``docs`` (sub-documents with candidates) and
    ``candidates``. Each candidate carries ``lcs_chars``, the longest run its item
    shares with the sub-document; ``lexical_min_lcs`` drops candidates below it.
    """

def set_ngram_config_path(path: str) -> None: ...
def normalize_text(s: str) -> list[str]: ...
def light_normalize(s: str) -> str:
    """NFKC, lowercase, whitespace runs collapsed to one space, trimmed."""

def longest_common_substring(a: str, b: str) -> int:
    """Longest common substring, in characters, of two light-normalized texts."""

def ngram_allowed(ngram: str) -> bool: ...
def hash_ngram(ngram: str) -> int: ...
def ngram_filter(ngram: str) -> tuple[bool, int | None]: ...
def ngram_config_version() -> str: ...
def ngram_config_hash() -> str: ...
def normalization_config_sha() -> str: ...
def hash_function_metadata() -> dict[str, Any]: ...
def spaced_seed_hashes_rust(
    tokens: list[str], patterns: list[str]
) -> list[tuple[int, int, int]]: ...
def spaced_verified_item_rust(
    spaced_path: str,
    tokens: list[str],
    min_loci: int,
    ver_min_span: int,
    ver_identity: float,
) -> int | None: ...
def build_lexical_index_rust(
    items_text_path: str,
    out_path: str,
    max_df: int = 10,
    max_share: float = 0.2,
    window: int = 64,
    stride: int = 32,
    pair_reach: int = 6,
    extra_meta: str = "{}",
) -> tuple[int, int, int, int, int, int]:
    """Build a ``.lexical`` index from an ``.items.text.jsonl`` sidecar; returns
    ``(n_items, uncovered_items, features_seen, features_kept, postings,
    longest_posting)``. ``extra_meta`` (a JSON object) is merged into the file's
    metadata."""

def lexical_score_texts(
    lexical_path: str,
    texts: list[str],
    threshold: float = 0.45,
    min_features: int = 15,
    max_candidates: int = 5,
) -> list[list[tuple[int, float, int, int, int]]]:
    """Lexical candidates of each text, as the scanner scores a sub-document:
    ``(item, score, features, window_start, window_end)``, strongest first."""
