"""Bounded, resumable pagination sessions over a :class:`usearch.DenseIndex` batch search.

The session cuts one query matrix into fixed-size pages along the query axis and answers one
page per :meth:`QuerySession.next_page` call, delegating each page to the same
:meth:`DenseIndex.search` verb with the same knobs an independent full search would use. It keeps
no result pages between calls: one caller-supplied (or session-owned) :class:`usearch.Arena` holds
the current page and is rewound by the next search.

The durable state is a deterministic token - URL-safe Base64 of a compact JSON record holding the
geometry, the query batch fingerprint, the search knobs and the committed cursor. A token produced
before a cancellation, a ``save_token``/``load_token`` round trip or a process restart resumes at
the first query of the page that was not delivered, so pages are neither repeated nor skipped.

The default page path passes no progress callback, so each page is one whole-batch search exactly
like a standalone full search on that slice. A progress callback is installed only when the caller
supplies ``progress_hook`` (or drives :meth:`cancel` together with a hook); the engine then takes
its per-step chunked path, which is why the hook is opt-in. Page-boundary cancellation through
:meth:`cancel` needs no callback: the flag is checked before each page starts.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterator

from usearch.lib import CancelledError

__all__ = ["QueryPage", "QuerySession", "encode_token", "decode_token"]

_TOKEN_VERSION = 1
_PROGRESS_HOOK = Callable[[int, int], bool]


def _fingerprint(queries: Any) -> str:
    """Deterministic BLAKE2b-64 fingerprint of the query batch's raw bytes."""
    try:
        import numpy as np

        buffer = np.ascontiguousarray(queries)
        payload = buffer.tobytes()
    except Exception:  # pragma: no cover - non-NumPy buffer fallback
        payload = bytes(memoryview(queries))
    return hashlib.blake2b(payload, digest_size=8).hexdigest()


def encode_token(record: dict[str, Any]) -> str:
    """Encodes a token record as unpadded URL-safe Base64 of canonical JSON."""
    body = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return base64.urlsafe_b64encode(body).decode("ascii").rstrip("=")


def decode_token(token: str) -> dict[str, Any]:
    """Decodes and validates a token produced by :func:`encode_token`."""
    padded = token + "=" * (-len(token) % 4)
    try:
        record = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")))
    except Exception as error:  # noqa: BLE001 - any codec failure is a bad token
        raise ValueError(f"invalid query session token: {error}") from error
    if not isinstance(record, dict) or record.get("v") != _TOKEN_VERSION:
        raise ValueError("unsupported query session token version")
    return record


@dataclass
class QueryPage:
    """One delivered page: the ranked matches of ``count`` consecutive queries at ``offset``."""

    offset: int
    """Global index of this page's first query in the caller's batch."""

    index: int
    """Zero-based page ordinal."""

    count: int
    """Query rows this page answers (the last page may be shorter)."""

    last: bool
    """True when this page ends the batch."""

    keys: Any
    """``(count, columns)`` uint64 integer keys when the identities fit the integer bridge;
    otherwise the raw ``(count, columns, 16)`` big-endian key bytes."""

    distances: Any
    """``(count, columns)`` float64 distances, nearest-first, in the index metric."""

    counts: Any
    """``(count,)`` match counts per query."""

    matches: Any = None
    """The raw :class:`usearch.Matches` result, valid until the arena is rewound."""

    def global_query(self, row: int) -> int:
        """The global query index of page row ``row``."""
        return self.offset + row


class QuerySession:
    """A bounded, resumable pagination session over one :class:`usearch.DenseIndex`."""

    def __init__(
        self,
        index: Any,
        queries: Any,
        wanted: int,
        *,
        page_size: int = 256,
        arena: Any | None = None,
        progress_hook: _PROGRESS_HOOK | None = None,
        **search_options: Any,
    ) -> None:
        if wanted <= 0:
            raise ValueError("wanted (k) must be positive")
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        self._index = index
        self._queries = queries
        self._wanted = int(wanted)
        self._page_size = int(page_size)
        self._arena = arena
        self._progress_hook = progress_hook
        self._search_options = dict(search_options)
        self._fingerprint = _fingerprint(queries)
        self._offset = 0
        self._pages = 0
        self._cancel = threading.Event()
        self._closed = False

    # -- lifecycle ---------------------------------------------------------

    @classmethod
    def resume(
        cls,
        index: Any,
        queries: Any,
        token: str,
        *,
        arena: Any | None = None,
        progress_hook: _PROGRESS_HOOK | None = None,
        **search_options: Any,
    ) -> "QuerySession":
        """Continues from a token previously produced by :attr:`token` or :meth:`save_token`.

        The re-supplied batch must match the token's query count and fingerprint; the token's
        ``wanted``/``page_size`` and serialized search knobs are restored.
        """
        record = decode_token(token)
        session = cls(
            index,
            queries,
            record["k"],
            page_size=record["page"],
            arena=arena,
            progress_hook=progress_hook,
            **search_options,
        )
        try:
            query_count = len(queries)
        except TypeError:
            query_count = record["q"]
        if query_count != record["q"] or session._fingerprint != record["fp"]:
            raise ValueError("query batch does not match the session token")
        for key in ("expansion_factor", "traversal"):
            if key in record and key not in search_options:
                session._search_options[key] = record[key]
        session._offset = int(record["off"])
        session._pages = int(record["pages"])
        return session

    def cancel(self) -> None:
        """Requests cancellation at the next page boundary (or inside a hooked page)."""
        self._cancel.set()

    def clear_cancel(self) -> None:
        """Clears a latched cancellation so the session can continue."""
        self._cancel.clear()

    @property
    def cancel_requested(self) -> bool:
        return self._cancel.is_set()

    @property
    def finished(self) -> bool:
        return self._offset >= self._total_queries()

    @property
    def completed_queries(self) -> int:
        return self._offset

    @property
    def completed_pages(self) -> int:
        return self._pages

    @property
    def total_queries(self) -> int:
        return self._total_queries()

    def _total_queries(self) -> int:
        try:
            return len(self._queries)
        except TypeError:  # pragma: no cover
            return self._offset

    # -- tokens ------------------------------------------------------------

    def token_record(self) -> dict[str, Any]:
        return {
            "v": _TOKEN_VERSION,
            "q": self._total_queries(),
            "k": self._wanted,
            "page": self._page_size,
            "ef": self._search_options.get("expansion_factor", 0),
            "tr": _traversal_token(self._search_options.get("traversal")),
            "fp": self._fingerprint,
            "off": self._offset,
            "pages": self._pages,
        }

    @property
    def token(self) -> str:
        """The deterministic Base64 token at the current committed cursor."""
        return encode_token(self.token_record())

    def save_token(self, path: str | os.PathLike[str]) -> None:
        """Writes the token text (plus a newline) to ``path``."""
        with open(path, "w", encoding="ascii") as handle:
            handle.write(self.token + "\n")

    @staticmethod
    def load_token(path: str | os.PathLike[str]) -> str:
        """Reads a token file written by :meth:`save_token`."""
        with open(path, "r", encoding="ascii") as handle:
            return handle.read().strip()

    # -- pagination --------------------------------------------------------

    def next_page(self) -> QueryPage:
        """Answers and returns the next page; raises :class:`StopIteration` at the end."""
        if self.finished:
            raise StopIteration
        if self._cancel.is_set():
            raise CancelledError("query session cancelled before the page started")

        begin = self._offset
        end = min(begin + self._page_size, self._total_queries())
        chunk = self._queries[begin:end]

        # Name the page's global position so the engine seeds each row's stochastic landmarks
        # exactly as the corresponding row of one independent whole-batch search. The C
        # extension gains the `row_seed_offset` keyword with this feature; an older extension
        # rejects it, and the wide-expansion convergence path still gives the contracted match.
        search_options = dict(self._search_options)
        # The cursor-derived global offset always wins; it is not a caller knob.
        search_options["row_seed_offset"] = begin
        progress = self._make_progress() if self._progress_hook is not None else None
        try:
            matches = self._index.search(
                chunk,
                self._wanted,
                self._arena,
                progress=progress,
                **search_options,
            )
        except TypeError as error:
            if "row_seed_offset" not in str(error):
                raise
            search_options.pop("row_seed_offset", None)
            matches = self._index.search(
                chunk,
                self._wanted,
                self._arena,
                progress=progress,
                **search_options,
            )

        keys, distances, counts = self._decode_outputs(matches)
        page_index = self._pages
        last = end >= self._total_queries()
        page = QueryPage(
            offset=begin,
            index=page_index,
            count=end - begin,
            last=last,
            keys=keys,
            distances=distances,
            counts=counts,
            matches=matches,
        )
        # Commit point: the page is fully written and decoded.
        self._offset = end
        self._pages += 1
        return page

    def __iter__(self) -> Iterator[QueryPage]:
        return self

    def __next__(self) -> QueryPage:
        return self.next_page()

    # -- internals ---------------------------------------------------------

    def _make_progress(self) -> Callable[[int, int], bool | None]:
        hook = self._progress_hook

        def progress(completed: int, total: int) -> bool | None:
            if self._cancel.is_set():
                return False
            if hook is not None and not hook(completed, total):
                self._cancel.set()
                return False
            return None

        return progress

    @staticmethod
    def _decode_outputs(matches: Any) -> tuple[Any, Any, Any]:
        import numpy as np

        try:
            from usearch.keys import keys_to_integers

            keys = np.asarray(keys_to_integers(matches.keys)).copy()
        except Exception:
            keys = np.asarray(matches.keys).copy()
        distances = np.array(matches.distances, dtype=np.float64, copy=True)
        counts = np.array(matches.counts, copy=True)
        return keys, distances, counts


def _traversal_token(traversal: Any) -> Any:
    if traversal is None:
        return "unknown"
    return getattr(traversal, "name", str(traversal))
