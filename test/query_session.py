"""Tests for the bounded, resumable :class:`usearch.session.QuerySession`.

The RAM walk seeds each query row's stochastic landmarks from its global row in one logical
batch. The session passes the page's global offset through the search config
(``row_seed_offset`` in the C extension / ``dense_search_config_t::row_seed_offset`` in C++), so
every page draws the same landmark streams as the corresponding rows of one independent full
search; on the calling-thread receiver the walk width is batch-shape constant, making the
page-vs-full comparison bit-exact at any expansion. The EF=256 cases also cover the wide,
converged path used by the C++ acceptance gate; ``test_pages_exact_at_default_expansion`` proves
the offset fix at the engine-derived default breadth. The C++ gate under
``verification/query_session_gate/`` covers the 50k-query performance path and process restart.
"""

from __future__ import annotations

import numpy as np
import pytest

import usearch
from usearch import DenseIndex, DenseMetric, Scalar
from usearch.keys import keys_to_integers
from usearch.session import QuerySession, decode_token, encode_token


def _vectors(seed: int, rows: int, dims: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vectors = rng.standard_normal((rows, dims), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.ascontiguousarray(vectors, dtype=np.float32)


@pytest.fixture(scope="module")
def index_and_queries():
    dims = 32
    base = _vectors(101, 2000, dims)
    queries = _vectors(202, 500, dims)
    index = DenseIndex.init_ram(dimensions=dims, metric=DenseMetric.ANGULAR, quantization=Scalar.BF16,
                                connectivity=16)
    index.reserve(len(base))
    index.insert(np.arange(len(base), dtype=np.int64), base)
    return index, base, queries, dims


def _full_keys_distances(index, queries, wanted, expansion):
    matches = index.search(queries, wanted, expansion_factor=expansion)
    keys = np.asarray(keys_to_integers(matches.keys)).copy()
    distances = np.array(matches.distances, dtype=np.float64, copy=True)
    counts = np.array(matches.counts, copy=True)
    return keys, distances, counts


def test_pages_match_independent_full_search(index_and_queries):
    index, _base, queries, _dims = index_and_queries
    wanted, page_size, expansion = 8, 64, 256

    full_keys, full_distances, full_counts = _full_keys_distances(index, queries, wanted, expansion)

    session = QuerySession(index, queries, wanted, page_size=page_size, expansion_factor=expansion)
    page_keys, page_distances, page_counts = [], [], []
    offsets = []
    while not session.finished:
        page = session.next_page()
        assert page.keys.shape == (page.count, wanted)
        assert page.distances.shape == (page.count, wanted)
        assert page.counts.shape == (page.count,)
        offsets.append((page.offset, page.offset + page.count))
        page_keys.append(page.keys)
        page_distances.append(page.distances)
        page_counts.append(page.counts)
        assert page.last == (session.completed_queries == len(queries))

    got_keys = np.concatenate(page_keys, axis=0)
    got_distances = np.concatenate(page_distances, axis=0)
    got_counts = np.concatenate(page_counts, axis=0)

    # Pages partition the query batch contiguously, with global attribution preserved.
    assert offsets[0][0] == 0
    assert offsets[-1][1] == len(queries)
    for (begin, end), (prev_begin, prev_end) in zip(offsets[1:], offsets[:-1], strict=False):
        assert begin == prev_end

    assert got_counts.shape == full_counts.shape
    assert np.array_equal(got_counts, full_counts)
    assert np.array_equal(got_keys, full_keys)
    assert np.array_equal(got_distances, full_distances)
    assert session.completed_pages == (len(queries) + page_size - 1) // page_size


def test_pages_exact_at_default_expansion(index_and_queries):
    """The global seed offset makes paging exact with the engine-derived default breadth."""
    index, _base, queries, _dims = index_and_queries
    wanted, page_size = 8, 64

    full_matches = index.search(queries, wanted)  # expansion_factor=0 -> derived breadth
    full_keys = np.asarray(keys_to_integers(full_matches.keys)).copy()
    full_distances = np.array(full_matches.distances, dtype=np.float64, copy=True)
    full_counts = np.array(full_matches.counts, copy=True)

    session = QuerySession(index, queries, wanted, page_size=page_size)  # default expansion
    page_keys, page_distances, page_counts = [], [], []
    while not session.finished:
        page = session.next_page()
        page_keys.append(page.keys)
        page_distances.append(page.distances)
        page_counts.append(page.counts)

    got_keys = np.concatenate(page_keys, axis=0)
    got_distances = np.concatenate(page_distances, axis=0)
    got_counts = np.concatenate(page_counts, axis=0)

    assert np.array_equal(got_counts, full_counts)
    assert np.array_equal(got_keys, full_keys)
    assert np.array_equal(got_distances, full_distances)
    assert session.completed_queries == len(queries)


def test_token_resume_after_page_cancel_and_file_roundtrip(index_and_queries, tmp_path):
    index, _base, queries, _dims = index_and_queries
    wanted, page_size, expansion = 8, 64, 256
    full_keys, full_distances, _ = _full_keys_distances(index, queries, wanted, expansion)

    session = QuerySession(index, queries, wanted, page_size=page_size, expansion_factor=expansion)
    prefix_keys, prefix_distances = [], []
    for _ in range(2):
        page = session.next_page()
        prefix_keys.append(page.keys)
        prefix_distances.append(page.distances)
    assert session.completed_queries == 2 * page_size

    session.cancel()
    with pytest.raises(usearch.CancelledError):
        session.next_page()
    # The cancelled page is never committed; the token stays at the boundary.
    assert session.completed_queries == 2 * page_size
    token = session.token
    assert isinstance(token, str) and len(token) > 0
    assert session.token == token  # deterministic for the same state

    token_path = tmp_path / "session.token"
    session.save_token(token_path)
    assert QuerySession.load_token(token_path).strip() == token.strip()

    resumed = QuerySession.resume(
        index, queries, QuerySession.load_token(token_path), expansion_factor=expansion
    )
    assert resumed.completed_queries == 2 * page_size
    suffix_keys, suffix_distances = [], []
    while not resumed.finished:
        page = resumed.next_page()
        suffix_keys.append(page.keys)
        suffix_distances.append(page.distances)

    got_keys = np.concatenate(prefix_keys + suffix_keys, axis=0)
    got_distances = np.concatenate(prefix_distances + suffix_distances, axis=0)
    assert np.array_equal(got_keys, full_keys)
    assert np.array_equal(got_distances, full_distances)
    assert resumed.completed_queries == len(queries)


def test_token_codec_rejects_tampering():
    record = {"v": 1, "q": 10, "k": 3, "page": 4, "off": 4, "pages": 1, "fp": "00"}
    token = encode_token(record)
    assert decode_token(token)["off"] == 4
    with pytest.raises(ValueError):
        decode_token(token[:-2] + ("AA" if not token.endswith("AA") else "BB"))
    with pytest.raises(ValueError):
        decode_token(encode_token({**record, "v": 99}))


def test_describe_count_save_load_compatible(index_and_queries, tmp_path):
    index, _base, queries, dims = index_and_queries
    description = index.describe()
    assert description.metadata.dimensions == dims
    assert description.metadata.quantization == Scalar.BF16
    assert description.metadata.metric == DenseMetric.ANGULAR
    assert index.count(7) == 1

    checkpoint = tmp_path / "index.usearch"
    index.save(str(checkpoint))
    assert checkpoint.stat().st_size > 0

    loaded = DenseIndex.load_ram(str(checkpoint))
    assert loaded.describe().metadata.dimensions == dims
    matches = loaded.search(queries[:32], 8, expansion_factor=256)
    assert np.asarray(matches.keys).shape == (32, 8, 16)
    assert np.asarray(matches.distances).shape == (32, 8)


def test_invalid_arguments_rejected(index_and_queries):
    index, _base, queries, _dims = index_and_queries
    with pytest.raises(ValueError):
        QuerySession(index, queries, 0)
    with pytest.raises(ValueError):
        QuerySession(index, queries, 8, page_size=0)
    bad = QuerySession(index, queries, 8)
    with pytest.raises(ValueError):
        QuerySession.resume(index, queries, encode_token({"v": 1, "q": 1, "k": 8, "page": 64, "off": 0,
                                                        "pages": 0, "fp": "deadbeef"}))
    assert bad.completed_queries == 0
