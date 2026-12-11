# Query-session acceptance gate

A bounded, recoverable pagination session for batch similarity queries, with a self-contained
acceptance executable that checks the four gates of the task on the fixed WSL Linux host.

The feature itself is the header-only C++ SDK component
[`cpp/usearch/query_session.hpp`](../../cpp/usearch/query_session.hpp)
(`unum::usearch::query_session_t`), with a pure-Python counterpart in
[`python/usearch/session.py`](../../python/usearch/session.py)
(`usearch.QuerySession`) and a pytest suite in
[`test/query_session.py`](../../test/query_session.py).

## What the session does

A plain `DenseIndex::search` answers every row of a query batch at once and packs all matches into
one arena, so a large batch keeps the whole result tape resident and a cancellation leaves no
cursor. `query_session_t` cuts the query matrix into fixed-size pages along the query axis and
answers one page per `next_page` call. Each page is the same `search` verb on the contiguous slice
with the same knobs, so every page's keys, distances and nearest-first order are the search's own,
and the page carries its global query offset for attribution.

The session retains no results between pages: one `arena_t` holds the current page and the next
search rewinds it. Its durable state is a deterministic, checksummed token
(`query_token_t` -> versioned little-endian binary -> unpadded URL-safe Base64) encoding the query
count and width, the query-batch fingerprint (fixed-seed 64-bit mixer over the addressed bytes),
the scalar kind, `wanted`, `page_size`, the search knobs and the committed cursor
(`completed_queries` / `completed_pages`). `token_text()`, `save_token(path)` and
`read_token_file(path)` persist it; `resume(index, arena, queries, token, config)` validates the
re-supplied batch against the token before continuing.

Commit semantics: a page is committed only after its search returns and its outputs are complete;
the cursor then advances past the page. A cancelled or failed page leaves the cursor at that
page's first query, so resuming from the token recomputes exactly that page once. Pages delivered
before a cancellation stay delivered; concatenating the prefix and the resumed suffix covers every
query exactly once.

Cancellation has two levels:

- `cancel()` sets an atomic flag checked before every page starts, so a running page finishes and
  commits at the page boundary (the bounded unit). This needs no progress callback and keeps the
  default page path identical to a plain full-batch search on the slice.
- An optional `progress_hook` (a `(completed, total) -> bool` observer) chains into the engine's
  progress callback for cooperative in-page cancellation. The engine splits progress-enabled
  calls into per-step chunks; the hook is therefore opt-in.

The session is additive at the API level: `describe`, `search`, `count`, `save` and `load_ram`
keep their signatures and ordering semantics, and every existing caller keeps the historical
behavior because the one new search knob (`row_seed_offset`, default `0`) leaves the engine's
seed formula unchanged when zero. To make paged results *exactly* equal to one independent full
search rather than merely converged, the feature also threads an optional global-row seed offset
through the dense search path (see [Exact page-vs-full equivalence](#exact-page-vs-full-equivalence-the-global-seed-offset)).

## The four gates

`query_session_gate.cpp` runs all checks in one process (plus a `fork`/`exec` worker for the
restart test) and prints `GATE ... PASS/FAIL` lines and a final `GATE overall PASS`. Exit code is
non-zero if any check fails.

1. **Functional correctness (G1, G1-full, G1b).** Every session page is compared cell by cell
   against one independent full-batch `search` on the same index and knobs: 16-byte key identity,
   exact `double` distances, rank order and global query attribution. G1 runs on a bounded
   deterministic world with a pinned wide expansion (EF=256, calling thread); **G1-full runs the
   strict comparison on the exact fixed 50k/D=256 workload with the engine-derived default
   breadth**, so the correctness clause is proven at the acceptance scale, not only on a small
   world. A tie-heavy micro workload with identical vectors checks ordering across page boundaries.
2. **Run quality (G2).** The fixed workload is 100,000 stored bf16 vectors at D=256 (angular) and
   50,000 f32 query rows at D=256, k=10. Three full threaded sweeps are timed and the median must be
   `<= 1.5 s`. Memory is checked two ways: the exact one-page packed footprint
   (`page * k * (sizeof(key) + sizeof(double)) + page * sizeof(size_t)`) must be `<= 512 KiB`, and
   a glibc-malloc interposition meter reports the window-scoped extra live heap of one sweep.
3. **State lifecycle (G3).** Cancel between pages with a token file round trip and an in-process
   resume; cancel inside a page through the progress hook and resume from the cancel token in a
   fresh session; and a true process restart (`query_session_gate --worker ...` via `fork`+`exec`)
   that rebuilds the deterministic world, loads the saved token and dumps its suffix pages and its
   own full-search oracle. The parent verifies contiguity/coverage from the token cursor to Q,
   compares the restarted pages against the **worker's own** oracle, and cross-checks them against
   the parent process's oracle.
4. **Compatibility (G4).** `describe` reports the frozen geometry/metric/quantization and the
   entry count; `count` reports one per inserted integer key and two after a shared-key insert;
   `save(path)` + `load_ram(path)` round-trip the checkpoint, the reloaded index returns the same
   nearest-first key order for all 50k queries (both oracles on the deterministic calling-thread
   receiver), and a session paging the reloaded index matches the pristine full search.

### Exact page-vs-full equivalence: the global seed offset

This snapshot's RAM walk is a greedy best-first NSW walk from *stochastic random landmarks*
(`search_around` in `include/usearch/dense/ram_index.hpp`). In
`for_each_row_` (`include/usearch/dense/ram_indexes.hpp`) each row's RNG is seeded from the row's
**local** index inside that batch call: `seeded_stream(u64_t(row) + 1)`. Splitting one logical
50k-query batch into per-page `search` calls therefore re-seeds later pages from zero: page at
global offset `B` gives its local row `r` the seed of a full-batch row `r`, not of global row
`B + r`. At wide enough expansion the walks happen to converge to the same ranking (the original
G1-only-on-a-bounded-world strategy), but at the full scale with the production breadth the two
chunkings differ in a small number of cells (measured before the fix: hundreds of cell diffs on a
10k prefix even at EF=2048).

The delivered fix makes equivalence structural instead of convergence-dependent:

- `dense_search_config_t::row_seed_offset` (`cpp/usearch/dense_index.hpp`) and the C ABI field
  `usearch_dense_search_t::query_row_offset` (`c/usearch/dense_index.h`) name the first query's
  global position in the logical batch.
- The value is lowered through `src/lib.hpp::search_config_of` and copied across the punned
  specialization conversion (`src/dense_specializations.cuh`) into the engine's
  `dense::search_config_t::row_seed_offset` (`include/usearch/dense/types.hpp`).
- The RAM seed site becomes `seeded_stream(u64_t(row) + 1 + config.row_seed_offset)`.
- `query_session_t::next_page` sets the offset to the page's committed cursor `begin` on every
  page; the Python `QuerySession` passes the same `row_seed_offset` keyword to the rebuilt
  extension (with a graceful retry on older extensions).

A page at `begin` with local row `r` now draws exactly the landmark stream the independent full
search draws for global query `begin + r`. On the owning (calling-thread) receiver the saturated
walk-width adaptation is batch-shape constant (`walk_width` is always 1 for a size-one executor),
so the page and the full call are bit-identical for keys and `double` distances at any scale and
expansion. That is what G1-full asserts at the fixed 50k workload with the derived default
breadth, and what G3/G4 strict checks rely on. The G2 timing sweeps deliberately use the
multi-thread RAM executor and `expansion_factor = 0` (the engine-derived production breadth);
threaded tail-width scheduling can make two identical large calls differ in a handful of tail
rows, which is why the strict save/load order comparison in G4 uses the deterministic
calling-thread receiver while G2 measures the threaded production path. All new fields default to
zero, so every pre-existing `search` caller (and the C ABI layout consumers rebuilt with the
headers) keeps the exact previous seeding and ordering.

The opt-in `progress_hook` path still takes the engine's per-step chunked walk; it is used only
for in-page cancellation tests, and resume always returns to the default progress-free page path
that carries the offset.

## Building and running

The repository requires CMake >= 4.3 and a C++23 compiler that advertises `__cplusplus >= 202302L`
(GCC 14+; the image's system GCC 13 only advertises `202102L`). The pinned submodules
(`numkong`, `forkunion`, `stringzilla`, `smashtable`) must be checked out
(`git submodule update --init --recursive`).

On the fixed WSL host the toolchain was provisioned without root:

- CMake/Ninja wheels into `~/.local/bin` (`pip install --user cmake ninja` -> CMake 4.5.1).
- A user-local GCC 14 extracted from the Ubuntu `g++-14-x86-64-linux-gnu` /
  `gcc-14-x86-64-linux-gnu` / `libstdc++-14-dev` / `libstdc++6` / `libgcc-s1` packages into
  `$HOME/work/gcc14` (the C compiler stays the system GCC 13 for the vendored C sources).

The one-command script configures a Release/Ninja build under
`$HOME/work/uid10-build/cmake-multi`, builds only the `query_session_gate` target (linking the
punned C ABI objects and the RAM variant tables; a small `nvme_table_stub.cpp` supplies the
optional NVMe table symbol whose baseline TU does not instantiate under the image GCC), and runs
the gate:

```bash
bash verification/query_session_gate/run.sh
```

Useful overrides:

```bash
GATE_EF=1024 GATE_PAGE=1024 bash verification/query_session_gate/run.sh   # full-scale tuned run
GATE_BUILD_DIR=/path/to/build GATE_CXX=/usr/bin/g++-14 GATE_CC=/usr/bin/gcc bash run.sh
# Fast small-scale iteration (seconds):
GATE_BIG_N=2000 GATE_Q=2000 GATE_D=64 GATE_K=8 GATE_PAGE=128 \
GATE_SMALL_N=500 GATE_SMALL_Q=500 GATE_SMALL_D=32 GATE_SMALL_K=4 GATE_SMALL_PAGE=64 \
bash verification/query_session_gate/run.sh
```

Additional binary modes (after building the target): `query_session_gate --diag` prints the
batch-vs-slice search experiment that motivated the global seed offset;
`query_session_gate --bench` times thread/page choices and the full-scale EF convergence table;
`query_session_gate --timeonly` runs three clean sweeps per `(page, threads)` configuration in
one world build for host tuning; and `query_session_gate --worker ...` is the G3c fresh-process
restart worker.

## Python session

`python/usearch/session.py` is a pure-Python layer over the compiled `usearch` extension:

```python
from usearch import DenseIndex, DenseMetric, Scalar
from usearch.session import QuerySession

index = DenseIndex.init_ram(dimensions=256, metric=DenseMetric.ANGULAR, quantization=Scalar.BF16)
index.insert(keys, vectors)  # keys: ints or (N,16) big-endian key rows; vectors: (N,256) f32

session = QuerySession(index, queries, wanted=10, page_size=1024, expansion_factor=256)
while not session.finished:
    page = session.next_page()          # page.keys / page.distances / page.counts (copied arrays)
    for row in range(page.count):
        global_query = page.global_query(row)
        ...
token = session.token                   # deterministic Base64 token
session.save_token("session.token")
resumed = QuerySession.resume(index, queries, QuerySession.load_token("session.token"),
                              expansion_factor=256)
```

The pytest suite `test/query_session.py` covers page/full equivalence, cancel + token resume +
file round trip, token codec tampering and the describe/count/save/load entries. It runs against a
built `usearch` extension (`pip install -e .` via scikit-build-core, or a CMake
`-DUSEARCH_BUILD_PYTHON=ON` build with the produced `lib*.so` placed in `python/usearch/`). On the
provisioned WSL host the relocated GCC 14 runtime is not the system libstdc++, so the one-command
companion runner sets `LD_LIBRARY_PATH`/`PYTHONPATH`, reuses the warm `cmake-py` extension (or
builds it with a memory-bounded `-j6`) and runs the suite from the repository root:

```bash
bash verification/query_session_gate/run_python_tests.sh
# -> 6 passed
```

The equivalent raw invocation is:

```bash
LD_LIBRARY_PATH=$HOME/work/gcc14/usr/lib/x86_64-linux-gnu \
PYTHONPATH=python \
python3 -m pytest test/query_session.py -q -p no:asyncio -o addopts="" -W ignore
```

(The `-o addopts=""` keeps the repository's pytest add-ons out of this standalone suite; the test
file is self-contained and defines its own fixtures. Running from the repository root is required
so `test/conftest.py`'s `numkong` namespace import resolves from the vendored submodule.)

## Files

- `cpp/usearch/query_session.hpp` - the C++23 session, token codec and page type (additive SDK
  header; included by `cpp/usearch/usearch.hpp`).
- `cpp/usearch/dense_index.hpp` - `dense_search_config_t::row_seed_offset` carried into the C ABI.
- `c/usearch/dense_index.h` - `usearch_dense_search_t::query_row_offset` (appended field, zero
  default).
- `include/usearch/dense/types.hpp` and `include/usearch/dense/ram_indexes.hpp` - the engine
  config field and the global-row landmark seed.
- `src/lib.hpp` and `src/dense_index.cuh` / `src/dense_specializations.cuh` - lower and forward
  the offset through the C-to-engine config conversions.
- `python/dense_index.c` - the `row_seed_offset` keyword of the Python `search` binding.
- `verification/query_session_gate/query_session_gate.cpp` - the four-gate executable.
- `verification/query_session_gate/nvme_table_stub.cpp` - gate-only stub for the optional NVMe
  table symbol not buildable with the image GCC.
- `verification/query_session_gate/CMakeLists.txt` - gate target wired to `usearch::cpp`-equivalent
  RAM objects.
- `verification/query_session_gate/run.sh` - configure/build/run entry point for the C++ gate
  (caps build parallelism at 6 on hosts under 20 GiB RAM; `GATE_BUILD_JOBS` overrides).
- `verification/query_session_gate/run_python_tests.sh` - one-command runner for
  `test/query_session.py` with the GCC 14 runtime and the warm Python extension.
- `python/usearch/session.py` - Python `QuerySession` / `QueryPage` / token codec.
- `python/usearch/__init__.py` - re-exports `QuerySession`, `QueryPage`.
- `test/query_session.py` - pytest coverage (including default-breadth exactness).
- `CMakeLists.txt` - adds the gate option/subdirectory and `USEARCH_BUILD_NVME_VARIANTS`
  (default ON; set OFF for toolchains that cannot compile the NVMe variant units).
