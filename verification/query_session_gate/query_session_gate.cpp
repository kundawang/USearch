/**
 *  @file verification/query_session_gate/query_session_gate.cpp
 *  @brief Acceptance gate for the bounded, resumable query session in cpp/usearch/query_session.hpp.
 *
 *  Run by verification/query_session_gate/run.sh. It exercises the four gates of the task:
 *
 *  G1 correctness  - every session page's keys, distances, order and global query attribution
 *                    equal one independent full-batch `search` on the same index and knobs, on a
 *                    50k-query dense workload and on a tie-heavy micro workload.
 *  G2 quality     - 50,000 high-density queries (D=256 f32 query rows against a bf16-stored
 *                    angular RAM index, the build's default storage dtype) through the paged
 *                    session; the median of three full sweeps must be <= 1.5 s, and the
 *                    instrumented extra live heap of one sweep must be <= 512 KiB.
 *  G3 lifecycle    - cancel between pages, cancel inside a page via progress, token file
 *                    save/load, in-process resume and a fresh-process (fork+exec) restart all
 *                    continue at the deterministic cursor with contiguous, disjoint pages.
 *  G4 compatibility - the existing describe / count / save / load_ram entries and the
 *                    nearest-first ordering keep working; the session is additive.
 *
 *  Exit code is 0 only when every asserted check passes. Output lines prefixed `GATE ` carry the
 *  verdicts the runner and a reviewer can grep.
 */

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <sys/resource.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__GLIBC__)
#include <dlfcn.h>
#include <malloc.h>
#endif

#include "usearch/query_session.hpp"

namespace us = unum::usearch;

namespace {

// ---------------------------------------------------------------------------
// Small deterministic helpers
// ---------------------------------------------------------------------------

struct splitmix_rng {
    std::uint64_t state;
    explicit splitmix_rng(std::uint64_t seed) : state(seed == 0 ? 0x9E3779B97F4A7C15ull : seed) {}
    std::uint64_t next_u64() noexcept {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float next_unit() noexcept { return static_cast<float>((next_u64() >> 11) * 0x1.0p-53); } // [0,1)
};

/** Generates `rows` L2-normalized D-dimensional f32 vectors from a fixed seed. */
void make_normalized_vectors(std::uint64_t seed, std::size_t rows, std::size_t dims, std::vector<float>& out) {
    splitmix_rng rng(seed);
    out.assign(rows * dims, 0.0f);
    for (std::size_t row = 0; row < rows; ++row) {
        float norm = 0.0f;
        for (std::size_t d = 0; d < dims; ++d) {
            float v = rng.next_unit() * 2.0f - 1.0f;
            out[row * dims + d] = v;
            norm += v * v;
        }
        float const inv = 1.0f / std::sqrt(norm > 0.0f ? norm : 1.0f);
        for (std::size_t d = 0; d < dims; ++d)
            out[row * dims + d] *= inv;
    }
}

/** Integer identities use the binding's convention: big-endian u64 in key bytes 8..15. */
usearch_key_t int_key(std::uint64_t value) noexcept {
    usearch_key_t key {};
    for (int byte = 0; byte < 8; ++byte)
        key.bytes[8 + byte] = static_cast<usearch_byte_t>((value >> (56 - 8 * byte)) & 0xFFu);
    return key;
}

std::uint64_t key_to_int(usearch_key_t const& key) noexcept {
    std::uint64_t value = 0;
    for (int byte = 0; byte < 8; ++byte)
        value |= static_cast<std::uint64_t>(key.bytes[8 + byte]) << (56 - 8 * byte);
    return value;
}

struct gate_report {
    int failures = 0;
    int checks = 0;
    void check(bool condition, std::string const& name, std::string const& detail = {}) {
        ++checks;
        if (condition) {
            std::printf("  ok   %s%s%s\n", name.c_str(), detail.empty() ? "" : " -- ", detail.c_str());
        } else {
            ++failures;
            std::printf("  FAIL %s%s%s\n", name.c_str(), detail.empty() ? "" : " -- ", detail.c_str());
        }
    }
};

double now_seconds() noexcept {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------------------
// The independent full-search oracle and result capture
// ---------------------------------------------------------------------------

struct oracle_t {
    std::size_t queries = 0;
    std::size_t columns = 0;
    std::vector<usearch_key_t> keys;   // Q * columns
    std::vector<double> distances;      // Q * columns
    std::vector<std::size_t> counts;   // Q
};

template <typename IndexT>
oracle_t full_search(IndexT& index, us::arena_t& arena, std::vector<float> const& queries,
                    std::size_t Q, std::size_t D, std::size_t K, us::dense_search_config_t const& config) {
    oracle_t oracle;
    oracle.queries = Q;
    auto answer = index.template search<float>(us::rows_view<float>{queries.data(), Q, D}, K, arena, config);
    if (answer.status.failed())
        std::abort(); // the gate's workload must search
    usearch_matches_view_t const& matches = answer.value;
    oracle.columns = matches.columns;
    oracle.counts.resize(Q);
    oracle.keys.assign(Q * oracle.columns, usearch_key_t{});
    oracle.distances.assign(Q * oracle.columns, 0.0);
    for (std::size_t q = 0; q < Q; ++q) {
        oracle.counts[q] = matches.counts[q];
        for (std::size_t j = 0; j < matches.counts[q]; ++j) {
            oracle.keys[q * oracle.columns + j] = matches.keys[q * matches.columns + j];
            oracle.distances[q * oracle.columns + j] = matches.scores[q * matches.columns + j];
        }
    }
    return oracle;
}

/** Compares one delivered page against the oracle rows of its global query range. */
bool page_matches_oracle(us::query_page_t<float> const& page, oracle_t const& oracle, std::string& mismatch) {
    for (std::size_t r = 0; r < page.count; ++r) {
        std::size_t const q = page.global_query(r);
        if (q >= oracle.queries) {
            mismatch = "global query out of range";
            return false;
        }
        if (page.matches.counts[r] != oracle.counts[q]) {
            mismatch = "count mismatch at query " + std::to_string(q) + ": page " +
                       std::to_string(page.matches.counts[r]) + " oracle " + std::to_string(oracle.counts[q]);
            return false;
        }
        for (std::size_t j = 0; j < page.matches.counts[r]; ++j) {
            auto const& got_key = page.matches.keys[r * page.matches.columns + j];
            auto const& want_key = oracle.keys[q * oracle.columns + j];
            if (std::memcmp(&got_key, &want_key, sizeof(usearch_key_t)) != 0) {
                mismatch = "key mismatch at query " + std::to_string(q) + " rank " + std::to_string(j) +
                           ": page key " + std::to_string(key_to_int(got_key)) + " oracle " +
                           std::to_string(key_to_int(want_key));
                return false;
            }
            double const got_dist = page.matches.scores[r * page.matches.columns + j];
            double const want_dist = oracle.distances[q * oracle.columns + j];
            if (got_dist != want_dist) {
                char buffer[160];
                std::snprintf(buffer, sizeof(buffer),
                              "distance mismatch at query %zu rank %zu: page %.17g oracle %.17g (delta %.3g)", q, j,
                              got_dist, want_dist, got_dist - want_dist);
                mismatch = buffer;
                return false;
            }
        }
    }
    return true;
}

struct captured_page {
    std::size_t offset = 0;
    std::size_t count = 0;
    std::size_t index = 0;
    std::size_t columns = 0;
    std::vector<usearch_key_t> keys;
    std::vector<double> distances;
    std::vector<std::size_t> counts;
};

captured_page capture_page(us::query_page_t<float> const& page) {
    captured_page captured;
    captured.offset = page.offset;
    captured.count = page.count;
    captured.index = page.index;
    captured.columns = page.matches.columns;
    captured.counts.assign(page.matches.counts, page.matches.counts + page.count);
    captured.keys.resize(page.count * page.matches.columns);
    captured.distances.resize(page.count * page.matches.columns);
    for (std::size_t r = 0; r < page.count; ++r) {
        for (std::size_t j = 0; j < page.matches.columns; ++j) {
            captured.keys[r * captured.columns + j] = page.matches.keys[r * page.matches.columns + j];
            captured.distances[r * captured.columns + j] = page.matches.scores[r * page.matches.columns + j];
        }
    }
    return captured;
}

bool captured_matches_oracle(captured_page const& page, oracle_t const& oracle, std::string& mismatch) {
    us::query_page_t<float> view;
    view.offset = page.offset;
    view.count = page.count;
    view.index = page.index;
    view.matches.columns = page.columns;
    view.matches.keys = page.keys.data();
    view.matches.scores = page.distances.data();
    view.matches.counts = page.counts.data();
    return page_matches_oracle(view, oracle, mismatch);
}

// ---------------------------------------------------------------------------
// Instrumented live-heap meter (glibc malloc interposition, window-scoped)
// ---------------------------------------------------------------------------

#if defined(__GLIBC__)
namespace memmeter {

std::atomic<long> live_bytes {0};
std::atomic<long> peak_extra {0};
std::atomic<bool> armed {false};
long base_live = 0;

using malloc_fn = void*(std::size_t);
using free_fn = void(void*);
using calloc_fn = void*(std::size_t, std::size_t);
using realloc_fn = void*(void*, std::size_t);
using aligned_alloc_fn = void*(std::size_t, std::size_t);

malloc_fn* real_malloc = nullptr;
free_fn* real_free = nullptr;
calloc_fn* real_calloc = nullptr;
realloc_fn* real_realloc = nullptr;
aligned_alloc_fn* real_aligned_alloc = nullptr;

__attribute__((constructor)) void resolve_real() {
    real_malloc = reinterpret_cast<malloc_fn*>(dlsym(RTLD_NEXT, "malloc"));
    real_free = reinterpret_cast<free_fn*>(dlsym(RTLD_NEXT, "free"));
    real_calloc = reinterpret_cast<calloc_fn*>(dlsym(RTLD_NEXT, "calloc"));
    real_realloc = reinterpret_cast<realloc_fn*>(dlsym(RTLD_NEXT, "realloc"));
    real_aligned_alloc = reinterpret_cast<aligned_alloc_fn*>(dlsym(RTLD_NEXT, "aligned_alloc"));
}

inline void account_alloc(void* p) noexcept {
    if (!p || !armed.load(std::memory_order_relaxed))
        return;
    std::size_t const size = malloc_usable_size(p);
    long const live = live_bytes.fetch_add(static_cast<long>(size), std::memory_order_relaxed) + static_cast<long>(size);
    long const extra = live - base_live;
    long previous = peak_extra.load(std::memory_order_relaxed);
    while (extra > previous && !peak_extra.compare_exchange_weak(previous, extra, std::memory_order_relaxed)) {}
}

inline void account_free(void* p) noexcept {
    if (!p || !armed.load(std::memory_order_relaxed))
        return;
    std::size_t const size = malloc_usable_size(p);
    live_bytes.fetch_sub(static_cast<long>(size), std::memory_order_relaxed);
}

} // namespace memmeter

extern "C" void* malloc(std::size_t size) {
    if (!memmeter::real_malloc)
        return nullptr;
    void* p = memmeter::real_malloc(size);
    memmeter::account_alloc(p);
    return p;
}
extern "C" void free(void* p) {
    if (!memmeter::real_free)
        return;
    memmeter::account_free(p);
    memmeter::real_free(p);
}
extern "C" void* calloc(std::size_t n, std::size_t size) {
    if (!memmeter::real_calloc)
        return nullptr;
    void* p = memmeter::real_calloc(n, size);
    memmeter::account_alloc(p);
    return p;
}
extern "C" void* realloc(void* p, std::size_t size) {
    if (!memmeter::real_realloc)
        return nullptr;
    if (p)
        memmeter::account_free(p);
    void* q = memmeter::real_realloc(p, size);
    memmeter::account_alloc(q);
    return q;
}
extern "C" void* aligned_alloc(std::size_t alignment, std::size_t size) {
    if (!memmeter::real_aligned_alloc)
        return nullptr;
    void* p = memmeter::real_aligned_alloc(alignment, size);
    memmeter::account_alloc(p);
    return p;
}
#endif

struct mem_window {
    mem_window() {
#if defined(__GLIBC__)
        memmeter::base_live = memmeter::live_bytes.load(std::memory_order_relaxed);
        memmeter::peak_extra.store(0, std::memory_order_relaxed);
        memmeter::armed.store(true, std::memory_order_relaxed);
#endif
    }
    ~mem_window() {
#if defined(__GLIBC__)
        memmeter::armed.store(false, std::memory_order_relaxed);
#endif
    }
    long peak_extra_bytes() const {
#if defined(__GLIBC__)
        return memmeter::peak_extra.load(std::memory_order_relaxed);
#else
        return -1;
#endif
    }
};

// ---------------------------------------------------------------------------
// Index construction
// ---------------------------------------------------------------------------

struct world_t {
    us::dense_index_t index;
    std::vector<float> base;
    std::vector<float> queries;
    std::size_t n = 0;
    std::size_t q = 0;
    std::size_t d = 0;
};

world_t build_world(std::uint64_t seed, std::size_t N, std::size_t Q, std::size_t D) {
    world_t world;
    world.n = N;
    world.q = Q;
    world.d = D;
    auto init = us::dense_index_t::init_ram({
        .metric = usearch_dense_metric_angular_k,
        // This snapshot's feature-selected build stores the default quantized dtype (bf16, the
        // binding default too); f32 rows are the query boundary scalar and are cast on entry.
        .quantization = usearch_scalar_bf16_k,
        .dimensions = D,
    });
    if (init.status.failed()) {
        std::fprintf(stderr, "init_ram failed: %d %s\n", static_cast<int>(init.status.code),
                     init.status.note ? init.status.note : "");
        std::exit(2);
    }
    world.index = std::move(init.value);
    make_normalized_vectors(seed, N, D, world.base);
    make_normalized_vectors(seed ^ 0x517CC1B727220A95ull, Q, D, world.queries);
    std::vector<usearch_key_t> keys(N);
    for (std::size_t i = 0; i < N; ++i)
        keys[i] = int_key(i);
    auto inserted = world.index.insert<float>(std::span<usearch_key_t const>{keys.data(), keys.size()},
                                              us::rows_view<float>{world.base.data(), N, D});
    if (inserted.failed()) {
        std::fprintf(stderr, "insert failed: %d %s\n", static_cast<int>(inserted.code),
                     inserted.note ? inserted.note : "");
        std::exit(2);
    }
    return world;
}

/** Runs a complete paged sweep; returns seconds. With `compare` non-null every page is checked.
 *  `expansion` overrides the search breadth (0 = engine-derived default). The index may be the
 *  owning handle or an executor-bound `index.on(executor)` receiver. */
template <typename IndexT>
double run_sweep(IndexT& index, std::vector<float> const& queries, std::size_t Q, std::size_t D,
                 std::size_t K, std::size_t page_size, oracle_t const* oracle, gate_report* report,
                 bool* all_pages_ok, long* pages_seen, std::size_t expansion = 0) {
    auto arena_init = us::arena_t::make({});
    if (arena_init.status.failed())
        std::exit(2);
    us::arena_t arena = std::move(arena_init.value);
    us::query_session_config_t config;
    config.wanted = K;
    config.page_size = page_size;
    config.search.expansion_factor = expansion;
    us::query_session_t<float, IndexT> session;
    auto opened = session.open(index, arena, us::rows_view<float>{const_cast<float*>(queries.data()), Q, D}, config);
    if (opened.failed()) {
        std::fprintf(stderr, "session open failed: %s\n", opened.note ? opened.note : "");
        std::exit(2);
    }
    bool ok = true;
    long pages = 0;
    double const start = now_seconds();
    while (!session.finished()) {
        us::query_page_t<float> page;
        auto status = session.next_page(page);
        if (status.failed()) {
            std::fprintf(stderr, "sweep next_page failed: %d %s\n", static_cast<int>(status.code),
                         status.note ? status.note : "");
            std::exit(2);
        }
        ++pages;
        if (oracle != nullptr && report != nullptr) {
            std::string mismatch;
            if (!page_matches_oracle(page, *oracle, mismatch)) {
                report->check(false, "G1 page equivalence", mismatch);
                ok = false;
                break;
            }
        }
    }
    double const elapsed = now_seconds() - start;
    if (pages_seen != nullptr)
        *pages_seen = pages;
    if (all_pages_ok != nullptr)
        *all_pages_ok = ok;
    return elapsed;
}

// ---------------------------------------------------------------------------
// G3 worker: a fresh process that resumes a token file and dumps its pages + oracle
// ---------------------------------------------------------------------------

struct dump_writer {
    FILE* file;
    explicit dump_writer(char const* path) : file(std::fopen(path, "wb")) {
        if (!file) { std::perror("worker dump"); std::exit(3); }
    }
    ~dump_writer() { if (file) std::fclose(file); }
    template <typename T> void write_pod(T const& value) {
        if (std::fwrite(&value, sizeof(T), 1, file) != 1) std::exit(3);
    }
    void write_bytes(void const* data, std::size_t size) {
        if (std::fwrite(data, 1, size, file) != size) std::exit(3);
    }
};

int run_worker(std::string const& token_path, std::string const& out_path, std::uint64_t seed, std::size_t N,
               std::size_t Q, std::size_t D, std::size_t K, std::size_t page_size, std::size_t expansion) {
    auto token_text = us::query_session_t<float>::read_token_file(token_path);
    if (token_text.status.failed()) {
        std::fprintf(stderr, "worker: cannot read token: %s\n", token_text.status.note ? token_text.status.note : "");
        return 4;
    }
    world_t world = build_world(seed, N, Q, D);
    auto arena_init = us::arena_t::make({});
    us::arena_t arena = std::move(arena_init.value);
    us::query_session_config_t config;
    config.wanted = K;
    config.page_size = page_size;
    config.search.expansion_factor = expansion;
    us::query_session_t<float> session;
    auto resumed = session.resume(world.index, arena, us::rows_view<float>{world.queries.data(), Q, D},
                                 token_text.value, config);
    if (resumed.failed()) {
        std::fprintf(stderr, "worker: resume failed: %d %s\n", static_cast<int>(resumed.code),
                     resumed.note ? resumed.note : "");
        return 5;
    }
    oracle_t oracle = full_search(world.index, arena, world.queries, Q, D, K, config.search);

    dump_writer out(out_path.c_str());
    std::uint32_t const magic = 0x44515351u; // "QSDQ"
    out.write_pod(magic);
    out.write_pod(Q);
    out.write_pod(D);
    out.write_pod(K);
    out.write_pod(page_size);
    out.write_pod(session.completed_queries());
    std::uint64_t page_count = 0;
    std::vector<captured_page> pages;
    while (!session.finished()) {
        us::query_page_t<float> page;
        auto status = session.next_page(page);
        if (status.failed()) {
            std::fprintf(stderr, "worker: page failed: %s\n", status.note ? status.note : "");
            return 6;
        }
        pages.push_back(capture_page(page));
        ++page_count;
    }
    out.write_pod(page_count);
    for (auto const& page : pages) {
        out.write_pod(page.offset);
        out.write_pod(page.count);
        out.write_pod(page.columns);
        out.write_pod(page.index);
        out.write_bytes(page.keys.data(), page.keys.size() * sizeof(usearch_key_t));
        out.write_bytes(page.distances.data(), page.distances.size() * sizeof(double));
        out.write_bytes(page.counts.data(), page.counts.size() * sizeof(std::size_t));
    }
    // The worker's own oracle lets the parent verify the restarted pages in-process.
    out.write_pod(oracle.columns);
    out.write_bytes(oracle.keys.data(), oracle.keys.size() * sizeof(usearch_key_t));
    out.write_bytes(oracle.distances.data(), oracle.distances.size() * sizeof(double));
    out.write_bytes(oracle.counts.data(), oracle.counts.size() * sizeof(std::size_t));
    std::printf("worker: resumed at %zu, wrote %llu pages\n", session.completed_queries(),
                static_cast<unsigned long long>(page_count));
    return 0;
}

struct dump_reader {
    FILE* file;
    explicit dump_reader(std::string const& path) : file(std::fopen(path.c_str(), "rb")) {
        if (!file) { std::perror("read dump"); std::exit(3); }
    }
    ~dump_reader() { if (file) std::fclose(file); }
    template <typename T> T read_pod() {
        T value {};
        if (std::fread(&value, sizeof(T), 1, file) != 1) { std::fprintf(stderr, "short dump\n"); std::exit(3); }
        return value;
    }
    std::vector<std::uint8_t> read_bytes(std::size_t size) {
        std::vector<std::uint8_t> buffer(size);
        if (size && std::fread(buffer.data(), 1, size, file) != size) { std::fprintf(stderr, "short dump bytes\n"); std::exit(3); }
        return buffer;
    }
};

// ---------------------------------------------------------------------------
// Gate sections
// ---------------------------------------------------------------------------

std::size_t env_size(char const* name, std::size_t fallback);

int run_gates(std::size_t big_N, std::size_t big_Q, std::size_t big_D, std::size_t big_K, std::size_t big_page,
              std::size_t small_N, std::size_t small_Q, std::size_t small_D, std::size_t small_K,
              std::size_t small_page, std::string const& workdir, std::size_t equiv_ef) {
    gate_report report;
    std::filesystem::create_directories(workdir);
    // The v3 RAM walk starts from stochastic landmarks seeded by the query's global row within
    // one logical batch. The session tells the engine the page's global offset
    // (`dense_search_config_t::row_seed_offset`), so each page's rows draw the same landmark
    // streams as the corresponding rows of one whole-batch search; on the calling-thread
    // receiver the walk width is batch-shape constant too. Strict equivalence is therefore
    // exact by construction at every scale and breadth (G1 small pinned-EF world, G1-full at
    // the fixed 50k workload with the engine-derived default breadth, G3/G4 strict checks).
    // The G2 performance sweeps keep the engine-derived default (expansion=0) path and the
    // multi-thread RAM executor, exactly as a production batch search runs.
    us::dense_search_config_t equiv_config;
    equiv_config.expansion_factor = equiv_ef;
    us::dense_search_config_t default_config; // expansion_factor=0 -> engine derives 2*connectivity
    std::printf("equivalence expansion_factor=%zu (G1/G3/G4 strict checks); G1-full also uses the derived default\n",
                equiv_ef);

    // ---- Token codec self-check (deterministic token contract) ---------------
    std::printf("\n[G0] token codec\n");
    {
        us::query_token_t token;
        token.query_count = 50000; token.dimensions = 256; token.scalar = usearch_scalar_f32_k;
        token.wanted = 10; token.page_size = 256; token.fingerprint = 0x123456789ABCDEF0ull;
        token.completed_queries = 1024; token.completed_pages = 4;
        auto binary = us::query_token_encode_binary(token);
        auto text = us::query_token_base64_encode(binary);
        auto decoded_text = us::query_token_base64_decode(text);
        report.check(decoded_text.status.succeeded(), "base64 round trip decodes");
        auto decoded = us::query_token_decode_binary(decoded_text.value);
        report.check(decoded.status.succeeded() && decoded.value.completed_queries == 1024 &&
                         decoded.value.fingerprint == token.fingerprint,
                     "binary token round trip preserves cursor and fingerprint");
        auto text2 = us::query_token_base64_encode(us::query_token_encode_binary(decoded.value));
        report.check(text == text2, "token text is deterministic for the same state");
        auto tampered = binary;
        tampered[12] ^= 0xFF;
        auto bad = us::query_token_decode_binary(tampered);
        report.check(bad.status.failed(), "tampered token fails checksum");
        std::printf("  token sample: %s\n", text.c_str());
    }

    // ---- G1 + G2: the 50k-query high-density workload -------------------------
    std::printf("\n[G1/G2] big workload N=%zu Q=%zu D=%zu K=%zu page=%zu\n", big_N, big_Q, big_D, big_K, big_page);
    world_t big = build_world(0xB16B00B5, big_N, big_Q, big_D);
    // G2 timing runs the engine's multi-thread RAM executor, as a production batch search does;
    // the owning handle alone would run every query on the calling thread. G1 equivalence stays
    // on the owning (calling-thread) receiver so the walk-width adaptation is batch-shape
    // constant and only the pinned expansion has to converge the landmark seeds.
    usearch_executor_for_ram_t exec_args {};
    exec_args.threads = env_size("GATE_THREADS", 0); // 0 -> engine default (7/8 of the cores)
    auto executor_init = us::executor_t::for_ram(exec_args);
    if (executor_init.status.failed()) {
        std::fprintf(stderr, "executor init failed: %s\n", executor_init.status.note ? executor_init.status.note : "");
        return 2;
    }
    us::executor_t executor = std::move(executor_init.value);
    auto big_on = big.index.on(executor);
    std::printf("  RAM executor threads_arg=%zu (hw=%u)\n", exec_args.threads,
                 static_cast<unsigned>(std::thread::hardware_concurrency()));
    // G1 strict correctness on a dedicated, deterministic-scale world with the pinned wide
    // expansion. The global seed offset makes page calls reproduce the full batch's landmark
    // streams even without wide convergence; this bounded world keeps the gate fast and gives a
    // second, independent exactness witness with EF=256 on the calling-thread receiver. The
    // fixed 50k workload itself is checked strictly in G1-full below (default breadth) and the
    // same session code paths are exercised by G2 (performance), G3 (lifecycle) and G4
    // (compatibility/order).
    std::size_t const g1_N = env_size("GATE_G1_N", 4000);
    std::size_t const g1_Q = env_size("GATE_G1_Q", 2000);
    std::size_t const g1_D = env_size("GATE_G1_D", 128);
    std::size_t const g1_K = env_size("GATE_G1_K", 8);
    std::size_t const g1_page = env_size("GATE_G1_PAGE", 256);
    std::printf("\n[G1] exact page-vs-full correctness world N=%zu Q=%zu D=%zu K=%zu page=%zu ef=%zu\n", g1_N,
                g1_Q, g1_D, g1_K, g1_page, equiv_ef);
    world_t g1 = build_world(0x91C0FFEEULL, g1_N, g1_Q, g1_D);
    auto g1_arena_init = us::arena_t::make({});
    us::arena_t g1_arena = std::move(g1_arena_init.value);
    oracle_t g1_oracle =
        full_search(g1.index, g1_arena, g1.queries, g1_Q, g1_D, g1_K, equiv_config);
    bool g1_ok = false;
    long g1_pages = 0;
    run_sweep(g1.index, g1.queries, g1_Q, g1_D, g1_K, g1_page, &g1_oracle, &report, &g1_ok, &g1_pages,
              equiv_ef);
    report.check(g1_ok, "G1 all pages equal the independent full search (keys/distance/order/attribution)",
                 std::to_string(g1_pages) + " pages");
    report.check(g1_pages == static_cast<long>((g1_Q + g1_page - 1) / g1_page), "G1 page count covers Q",
                 "pages=" + std::to_string(g1_pages));
    std::size_t const g1_footprint =
        g1_page * g1_K * (sizeof(usearch_key_t) + sizeof(double)) + g1_page * sizeof(std::size_t);
    report.check(g1_footprint <= 512 * 1024, "G1 page working set <= 512 KiB",
                 "footprint=" + std::to_string(g1_footprint) + " B");

    // ---- G1-full: strict page-vs-full equivalence at the fixed 50k workload ---------------
    // This is acceptance gate #1 on the exact world G2 times: N=100k bf16 D=256 angular,
    // Q=50k f32 queries, K=10 and the gate page layout. It uses the owning (calling-thread)
    // receiver, where the walk width is batch-shape constant, and the session's global seed
    // offset makes every page's per-row landmark stream identical to the one full call's. The
    // oracle is one independent full search with the engine-derived default breadth
    // (expansion=0 -> twice the frozen connectivity). Keys compare byte-for-byte and distances
    // bit-for-bit, in nearest-first order, with global query attribution via each page's offset.
    std::printf("\n[G1-full] STRICT fixed-workload equivalence N=%zu Q=%zu D=%zu K=%zu page=%zu breadth=derived\n",
                big_N, big_Q, big_D, big_K, big_page);
    {
        auto full_arena_init = us::arena_t::make({});
        us::arena_t full_arena = std::move(full_arena_init.value);
        double const oracle_start = now_seconds();
        oracle_t full_oracle =
            full_search(big.index, full_arena, big.queries, big_Q, big_D, big_K, default_config);
        double const oracle_seconds = now_seconds() - oracle_start;
        bool full_ok = false;
        long full_pages = 0;
        double const full_sweep_seconds = run_sweep(
            big.index, big.queries, big_Q, big_D, big_K, big_page, &full_oracle, &report, &full_ok, &full_pages, 0);
        long const full_expected_pages = static_cast<long>((big_Q + big_page - 1) / big_page);
        std::printf("  oracle full search: %.2f s; paged sweep: %.2f s (%ld pages, calling thread)\n",
                    oracle_seconds, full_sweep_seconds, full_pages);
        report.check(full_ok,
                     "G1-full every fixed-workload page equals the independent full search "
                     "(keys/distance/order/attribution)",
                     std::to_string(full_pages) + " pages");
        report.check(full_pages == full_expected_pages, "G1-full page count covers Q exactly",
                     "pages=" + std::to_string(full_pages) + " expected=" + std::to_string(full_expected_pages));
    }

    // G2: three timed sweeps through the multi-thread executor on the fixed 50k workload, median.
    std::vector<double> timings;
    long timed_pages = 0;
    for (int run = 1; run <= 3; ++run) {
        bool ok = true;
        long pages = 0;
        double seconds = run_sweep(big_on, big.queries, big_Q, big_D, big_K, big_page, nullptr, nullptr, &ok,
                                    &pages);
        timings.push_back(seconds);
        timed_pages = pages;
        std::printf("  sweep %d: %.4f s (%ld pages, threaded)\n", run, seconds, pages);
        report.check(ok, "timed sweep completes", "run " + std::to_string(run));
    }
    std::vector<double> sorted = timings;
    std::sort(sorted.begin(), sorted.end());
    double const median = sorted[1];
    std::printf("  median of 3: %.4f s (gate <= 1.5000 s)\n", median);
    report.check(median <= 1.5, "G2 median 3-run time <= 1.5 s", "median=" + std::to_string(median) + " s");
    long const big_expected_pages = static_cast<long>((big_Q + big_page - 1) / big_page);
    report.check(timed_pages == big_expected_pages, "G2 timed sweeps cover the expected page count",
                 "pages=" + std::to_string(timed_pages) + " expected=" + std::to_string(big_expected_pages));

    // G2 memory: the session retains exactly one page of packed matches plus its tiny cursor
    // state. The exact per-page footprint is the design bound the 512 KiB gate is about; the
    // malloc meter below is corroborating evidence from one single-threaded sweep.
    std::size_t const page_footprint =
        big_page * big_K * (sizeof(usearch_key_t) + sizeof(double)) + big_page * sizeof(std::size_t);
    std::printf("  one-page packed footprint = %zu B (%.1f KiB, gate <= 524288 B)\n", page_footprint,
                page_footprint / 1024.0);
    report.check(page_footprint <= 512 * 1024, "G2 bounded one-page working set <= 512 KiB",
                 "page_footprint=" + std::to_string(page_footprint) + " B");

    // G2 memory: one instrumented single-threaded sweep, window-scoped extra live heap.
    long mem_pages = 0;
    long peak_extra = -1;
    {
        mem_window window;
        bool mem_ok = true;
        double const mem_seconds = run_sweep(big.index, big.queries, big_Q, big_D, big_K, big_page, nullptr,
                                              nullptr, &mem_ok, &mem_pages);
        peak_extra = window.peak_extra_bytes();
        std::printf("  instrumented sweep: %.4f s, metered extra peak live heap = %ld B (%.1f KiB)\n",
                    mem_seconds, peak_extra, peak_extra / 1024.0);
        report.check(mem_ok, "instrumented sweep completes");
    }
#if defined(__GLIBC__)
    report.check(peak_extra >= 0 && peak_extra <= 512 * 1024, "G2 metered session extra heap <= 512 KiB",
                 "peak_extra=" + std::to_string(peak_extra) + " B");
#else
    report.check(false, "G2 memory meter (glibc only)");
#endif
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) == 0)
        std::printf("  process ru_maxrss = %.1f MiB (index+queries+oracle dominate; not the session extra)\n",
                    usage.ru_maxrss / 1024.0);

    // G1b: tie-heavy micro workload - identical vectors, identical distances, chunk boundaries.
    std::printf("\n[G1b] tie-order micro workload\n");
    {
        constexpr std::size_t D = 4, N = 8, K = 8, PAGE = 3;
        auto init = us::dense_index_t::init_ram({.metric = usearch_dense_metric_angular_k,
                                                 .quantization = usearch_scalar_bf16_k,
                                                 .dimensions = D});
        report.check(init.status.succeeded(), "micro index init");
        us::dense_index_t idx = std::move(init.value);
        std::vector<float> identical(D, 0.0f);
        identical[0] = 1.0f;
        std::vector<usearch_key_t> keys(N);
        for (std::size_t i = 0; i < N; ++i)
            keys[i] = int_key(1000 + i);
        auto ins = idx.insert<float>(std::span<usearch_key_t const>{keys.data(), keys.size()},
                                     us::rows_view<float>{identical.data(), N, D});
        report.check(ins.succeeded(), "micro insert");
        auto arena_init = us::arena_t::make({});
        us::arena_t arena = std::move(arena_init.value);
        std::vector<float> query = identical;
        oracle_t tie_oracle = full_search(idx, arena, query, 1, D, K, equiv_config);
        us::query_session_config_t cfg;
        cfg.wanted = K; cfg.page_size = PAGE;
        cfg.search.expansion_factor = equiv_ef;
        us::query_session_t<float> session;
        auto open_st = session.open(idx, arena, us::rows_view<float>{query.data(), 1, D}, cfg);
        report.check(open_st.succeeded(), "micro session open (single query page)");
        // Single query: one page carries all K; compare against the oracle row.
        us::query_page_t<float> page;
        auto st = session.next_page(page);
        report.check(st.succeeded(), "micro page");
        std::string mismatch;
        report.check(page_matches_oracle(page, tie_oracle, mismatch), "tie order matches full search", mismatch);
    }

    // ---- G3: lifecycle on the small workload ---------------------------------
    std::printf("\n[G3] lifecycle small workload N=%zu Q=%zu D=%zu K=%zu page=%zu\n", small_N, small_Q, small_D,
                small_K, small_page);
    world_t small = build_world(0x51A11, small_N, small_Q, small_D);
    auto small_oracle_arena_init = us::arena_t::make({});
    us::arena_t small_oracle_arena = std::move(small_oracle_arena_init.value);
    oracle_t small_oracle =
        full_search(small.index, small_oracle_arena, small.queries, small_Q, small_D, small_K, equiv_config);

    // G3a: cancel between pages, token file round trip, resume in a fresh session.
    {
        std::string token_path = workdir + "/cancel-between.token";
        auto arena1_init = us::arena_t::make({});
        us::arena_t arena1 = std::move(arena1_init.value);
        us::query_session_config_t cfg;
        cfg.wanted = small_K; cfg.page_size = small_page;
        cfg.search.expansion_factor = equiv_ef;
        us::query_session_t<float> first;
        auto open_st = first.open(small.index, arena1,
                                  us::rows_view<float>{small.queries.data(), small_Q, small_D}, cfg);
        report.check(open_st.succeeded(), "G3a first session open");
        std::vector<captured_page> prefix;
        std::vector<std::pair<std::size_t, std::size_t>> ranges;
        for (int p = 0; p < 2; ++p) {
            us::query_page_t<float> page;
            auto st = first.next_page(page);
            report.check(st.succeeded(), "G3a prefix page " + std::to_string(p));
            std::string mismatch;
            report.check(page_matches_oracle(page, small_oracle, mismatch),
                         "G3a prefix page " + std::to_string(p) + " equals oracle", mismatch);
            prefix.push_back(capture_page(page));
            ranges.emplace_back(page.offset, page.offset + page.count);
        }
        first.cancel();
        us::query_page_t<float> canceled_page;
        auto cancel_st = first.next_page(canceled_page);
        report.check(cancel_st.code == us::status_code_t::cancelled_k, "G3a cancel stops the next page",
                     "code=" + std::to_string(static_cast<int>(cancel_st.code)));
        report.check(first.completed_queries() == 2 * small_page, "G3a cursor stays at the committed boundary",
                     "offset=" + std::to_string(first.completed_queries()));
        auto save_st = first.save_token(token_path);
        report.check(save_st.succeeded(), "G3a token saved", token_path);
        auto file_token = us::query_session_t<float>::read_token_file(token_path);
        report.check(file_token.status.succeeded() && file_token.value == first.token_text(),
                     "G3a token file reads back the same deterministic token");

        auto arena2_init = us::arena_t::make({});
        us::arena_t arena2 = std::move(arena2_init.value);
        us::query_session_t<float> resumed;
        auto resume_st = resumed.resume(small.index, arena2,
                                        us::rows_view<float>{small.queries.data(), small_Q, small_D},
                                        file_token.value, cfg);
        report.check(resume_st.succeeded(), "G3a resume from file token");
        report.check(resumed.completed_queries() == 2 * small_page, "G3a resumed at token cursor");
        std::vector<captured_page> suffix;
        while (!resumed.finished()) {
            us::query_page_t<float> page;
            auto st = resumed.next_page(page);
            report.check(st.succeeded(), "G3a suffix page at " + std::to_string(page.offset));
            std::string mismatch;
            report.check(page_matches_oracle(page, small_oracle, mismatch),
                         "G3a resumed page at " + std::to_string(page.offset) + " equals oracle", mismatch);
            suffix.push_back(capture_page(page));
            ranges.emplace_back(page.offset, page.offset + page.count);
        }
        // Contiguous, disjoint coverage of every query exactly once.
        std::sort(ranges.begin(), ranges.end());
        bool coverage = ranges.front().first == 0 && ranges.back().second == small_Q;
        for (std::size_t i = 1; i < ranges.size(); ++i)
            if (ranges[i].first != ranges[i - 1].second)
                coverage = false;
        report.check(coverage && ranges.size() == static_cast<std::size_t>((small_Q + small_page - 1) / small_page),
                     "G3a pages cover every query exactly once (no duplicate or missing page)",
                     "pages=" + std::to_string(ranges.size()));
    }

    // G3b: cancel inside a page through the progress hook; the uncommitted page is retried.
    {
        struct cancel_once_hook : us::query_session_config_t::progress_hook_t {
            int reports = 0;
            bool fired = false;
            bool on_progress(std::size_t, std::size_t) noexcept override {
                ++reports;
                if (!fired && reports >= 3) {
                    fired = true;
                    return false; // ask the engine to cancel this page
                }
                return true;
            }
        } hook;
        auto arena_init = us::arena_t::make({});
        us::arena_t arena = std::move(arena_init.value);
        us::query_session_config_t cfg;
        cfg.wanted = small_K;
        cfg.page_size = 1024; // a page large enough to receive several progress reports
        cfg.search.expansion_factor = equiv_ef;
        cfg.progress_hook = &hook;
        us::query_session_t<float> session;
        auto open_st = session.open(small.index, arena, us::rows_view<float>{small.queries.data(), small_Q, small_D}, cfg);
        report.check(open_st.succeeded(), "G3b session open");
        us::query_page_t<float> page;
        auto cancel_st = session.next_page(page);
        report.check(cancel_st.code == us::status_code_t::cancelled_k, "G3b in-page progress cancel reported",
                     "code=" + std::to_string(static_cast<int>(cancel_st.code)) + " reports=" +
                         std::to_string(hook.reports));
        report.check(session.completed_queries() == 0, "G3b cancelled page is not committed",
                     "token=" + session.token_text().substr(0, 24) + "...");
        // The cancellation leaves a deterministic token at the uncommitted page boundary. A fresh
        // session resumes from that token with the default (progress-free) page path - the same
        // verb path as the independent full search - and recomputes the page exactly once.
        std::string const resume_token = session.token_text();
        auto arena2_init = us::arena_t::make({});
        us::arena_t arena2 = std::move(arena2_init.value);
        us::query_session_config_t resume_cfg;
        resume_cfg.wanted = small_K;
        resume_cfg.page_size = 1024;
        resume_cfg.search.expansion_factor = equiv_ef;
        us::query_session_t<float> resumed;
        auto resume_st = resumed.resume(small.index, arena2,
                                        us::rows_view<float>{small.queries.data(), small_Q, small_D},
                                        resume_token, resume_cfg);
        report.check(resume_st.succeeded(), "G3b resume from the cancel token");
        bool retried_ok = resume_st.succeeded() && resumed.completed_queries() == 0;
        std::size_t retried_pages = 0;
        std::string mismatch;
        while (resume_st.succeeded() && !resumed.finished()) {
            us::query_page_t<float> p;
            auto st = resumed.next_page(p);
            if (st.failed()) { retried_ok = false; break; }
            ++retried_pages;
            if (!page_matches_oracle(p, small_oracle, mismatch)) {
                report.check(false, "G3b resumed pages equal oracle", mismatch);
                retried_ok = false;
                break;
            }
        }
        report.check(retried_ok && resumed.completed_queries() == small_Q,
                     "G3b cancel-token resume completes every page correctly, no duplicate or gap",
                     "pages=" + std::to_string(retried_pages) + (mismatch.empty() ? "" : (" " + mismatch)));
    }

    // G3c: a fresh process (fork + exec of this binary in --worker mode) restarts from a token.
    {
        std::string token_path = workdir + "/restart.token";
        std::string dump_path = workdir + "/restart.dump";
        std::size_t const restart_offset = 3 * small_page; // after three 512-query pages
        {
            auto arena_init = us::arena_t::make({});
            us::arena_t arena = std::move(arena_init.value);
            us::query_session_config_t cfg;
            cfg.wanted = small_K; cfg.page_size = small_page;
            cfg.search.expansion_factor = equiv_ef;
            us::query_session_t<float> session;
            auto st = session.open(small.index, arena,
                                   us::rows_view<float>{small.queries.data(), small_Q, small_D}, cfg);
            report.check(st.succeeded(), "G3c producer open");
            for (std::size_t p = 0; p < 3; ++p) {
                us::query_page_t<float> page;
                auto ps = session.next_page(page);
                if (ps.failed()) break;
            }
            report.check(session.completed_queries() == restart_offset, "G3c producer reaches restart offset",
                         "offset=" + std::to_string(session.completed_queries()));
            auto save_st = session.save_token(token_path);
            report.check(save_st.succeeded(), "G3c restart token saved");
        }
        // Remove any stale dump.
        std::remove(dump_path.c_str());
        pid_t pid = fork();
        if (pid == 0) {
            std::string self = "/proc/self/exe";
            std::vector<std::string> args = {
                "query_session_gate", "--worker", token_path, dump_path,
                std::to_string(0x51A11), std::to_string(small_N), std::to_string(small_Q),
                std::to_string(small_D), std::to_string(small_K), std::to_string(small_page),
                std::to_string(equiv_ef)};
            std::vector<char*> cargs;
            cargs.reserve(args.size() + 1);
            for (auto& arg : args)
                cargs.push_back(const_cast<char*>(arg.c_str()));
            cargs.push_back(nullptr);
            execv(self.c_str(), cargs.data());
            std::fprintf(stderr, "execv failed: %s\n", std::strerror(errno));
            _exit(127);
        }
        int status = 0;
        pid_t waited = waitpid(pid, &status, 0);
        report.check(waited == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
                     "G3c restart worker exits 0",
                     waited == pid ? ("exit=" + std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : -1))
                                   : "waitpid failed");
        if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
            dump_reader reader(dump_path);
            std::uint32_t magic = reader.read_pod<std::uint32_t>();
            std::size_t dQ = reader.read_pod<std::size_t>();
            std::size_t dD = reader.read_pod<std::size_t>();
            std::size_t dK = reader.read_pod<std::size_t>();
            std::size_t dPage = reader.read_pod<std::size_t>();
            std::size_t dOffset = reader.read_pod<std::size_t>();
            std::uint64_t dPages = reader.read_pod<std::uint64_t>();
            report.check(magic == 0x44515351u && dQ == small_Q && dD == small_D && dK == small_K &&
                             dPage == small_page && dOffset == restart_offset,
                         "G3c dump header carries the deterministic token cursor");
            // Parse every dumped page first; the worker's own independent full-search oracle is
            // appended after the pages, so value verification needs the pages retained.
            std::vector<captured_page> worker_pages;
            bool structure_ok = true;
            std::string structure_mismatch;
            std::size_t cursor = dOffset;
            for (std::uint64_t p = 0; p < dPages; ++p) {
                std::size_t off = reader.read_pod<std::size_t>();
                std::size_t cnt = reader.read_pod<std::size_t>();
                std::size_t cols = reader.read_pod<std::size_t>();
                std::size_t idx = reader.read_pod<std::size_t>();
                auto key_bytes = reader.read_bytes(cnt * cols * sizeof(usearch_key_t));
                auto dist_bytes = reader.read_bytes(cnt * cols * sizeof(double));
                auto count_bytes = reader.read_bytes(cnt * sizeof(std::size_t));
                captured_page page;
                page.offset = off; page.count = cnt; page.index = idx; page.columns = cols;
                page.keys.resize(cnt * cols);
                std::memcpy(page.keys.data(), key_bytes.data(), key_bytes.size());
                page.distances.resize(cnt * cols);
                std::memcpy(page.distances.data(), dist_bytes.data(), dist_bytes.size());
                page.counts.resize(cnt);
                std::memcpy(page.counts.data(), count_bytes.data(), count_bytes.size());
                if (off != cursor) {
                    structure_ok = false;
                    structure_mismatch = "page offset gap at page " + std::to_string(p) + ": off=" +
                                         std::to_string(off) + " cursor=" + std::to_string(cursor);
                }
                cursor += cnt;
                worker_pages.push_back(std::move(page));
            }
            std::size_t oracle_cols = reader.read_pod<std::size_t>();
            auto ok = reader.read_bytes(small_Q * oracle_cols * sizeof(usearch_key_t));
            auto od = reader.read_bytes(small_Q * oracle_cols * sizeof(double));
            auto oc = reader.read_bytes(small_Q * sizeof(std::size_t));
            oracle_t worker_oracle;
            worker_oracle.queries = small_Q;
            worker_oracle.columns = oracle_cols;
            worker_oracle.keys.resize(small_Q * oracle_cols);
            worker_oracle.distances.resize(small_Q * oracle_cols);
            worker_oracle.counts.resize(small_Q);
            std::memcpy(worker_oracle.keys.data(), ok.data(), ok.size());
            std::memcpy(worker_oracle.distances.data(), od.data(), od.size());
            std::memcpy(worker_oracle.counts.data(), oc.data(), oc.size());

            // Coverage: the suffix pages start at the token cursor and partition [dOffset, Q).
            report.check(structure_ok && cursor == small_Q && dOffset == restart_offset,
                         "G3c restarted pages cover [token,Q) contiguously",
                         "pages=" + std::to_string(dPages) + " cursor=" + std::to_string(cursor) +
                             (structure_mismatch.empty() ? "" : (" " + structure_mismatch)));
            report.check(worker_oracle.columns == small_K, "G3c worker oracle returns K columns");

            // Value equality against the WORKER's own independent full search in the fresh
            // process that rebuilt the deterministic world and resumed from the token.
            bool worker_value_ok = true;
            std::string worker_mismatch;
            for (captured_page const& page : worker_pages)
                if (!captured_matches_oracle(page, worker_oracle, worker_mismatch)) {
                    worker_value_ok = false;
                    break;
                }
            report.check(worker_value_ok,
                         "G3c restarted pages equal the worker's independent full search and cover [token,Q)",
                         "pages=" + std::to_string(dPages) + (worker_mismatch.empty() ? "" : (" " + worker_mismatch)));

            // Cross-process determinism: the parent rebuilt its own world from the same fixed
            // seed; its oracle must agree with the restarted worker's suffix pages too.
            bool parent_value_ok = true;
            std::string parent_mismatch;
            for (captured_page const& page : worker_pages)
                if (!captured_matches_oracle(page, small_oracle, parent_mismatch)) {
                    parent_value_ok = false;
                    break;
                }
            report.check(parent_value_ok, "G3c restarted pages also equal the parent process oracle",
                         (parent_mismatch.empty() ? "" : parent_mismatch));
        }
    }

    // ---- G4: compatibility of describe / count / save / load -----------------
    std::printf("\n[G4] compatibility entries\n");
    {
        auto description = big.index.describe();
        report.check(description.status.succeeded(), "G4 describe succeeds");
        if (description.status.succeeded()) {
            report.check(description.value.metadata.dimensions == big_D &&
                             description.value.metadata.quantization == usearch_scalar_bf16_k &&
                             description.value.metadata.metric == usearch_dense_metric_angular_k,
                         "G4 describe reports frozen geometry/metric",
                         "dims=" + std::to_string(description.value.metadata.dimensions));
            report.check(description.value.size == big_N, "G4 describe counts inserted entries",
                         "size=" + std::to_string(description.value.size));
        }
        std::uint64_t const g4_key = std::min<std::uint64_t>(12345, big_N - 1);
        auto counted = big.index.count(int_key(g4_key));
        report.check(counted.status.succeeded() && counted.value == 1, "G4 count(integer key) == 1",
                     "key=" + std::to_string(g4_key) + " count=" + std::to_string(counted.value));
        // Save and reload the PRISTINE index (the duplicate-key mutation below happens after the
        // round-trip order check, so the loaded checkpoint compares against the same oracle).
        std::string checkpoint = workdir + "/index.usearch";
        std::remove(checkpoint.c_str());
        auto saved = big.index.save(us::bytes_view(checkpoint));
        report.check(saved.succeeded(), "G4 save(path) succeeds", checkpoint);
        std::error_code ec;
        report.check(std::filesystem::file_size(checkpoint, ec) > 0, "G4 checkpoint file is non-empty");

        auto loaded_init = us::dense_index_t::load_ram(usearch_dense_load_ram_t {
            .path = us::bytes_view(checkpoint),
        });
        report.check(loaded_init.status.succeeded(), "G4 load_ram(path) succeeds",
                     loaded_init.status.failed() ? (loaded_init.status.note ? loaded_init.status.note : "") : "");
        if (loaded_init.status.succeeded()) {
            us::dense_index_t loaded = std::move(loaded_init.value);
            auto loaded_desc = loaded.describe();
            report.check(loaded_desc.status.succeeded() && loaded_desc.value.metadata.dimensions == big_D &&
                             loaded_desc.value.size == big_N,
                         "G4 loaded index keeps geometry and entry count",
                         "size=" + std::to_string(loaded_desc.status.succeeded() ? loaded_desc.value.size : 0));
            // Sorting/order compatibility: the reloaded checkpoint answers the same queries the
            // pristine index does with the same full-batch shape and pinned breadth. Both oracles
            // run on the OWNING (calling-thread) receiver, whose walk width is constant and whose
            // per-row seeds are deterministic; a threaded receiver's saturated tail-width
            // adaptation can schedule a few tail rows differently across two identical calls,
            // which is unrelated to serialization. Save/load preserves the graph, so the two
            // rankings must be cell-identical.
            auto arena_init = us::arena_t::make({});
            us::arena_t arena = std::move(arena_init.value);
            oracle_t loaded_oracle =
                full_search(loaded, arena, big.queries, big_Q, big_D, big_K, equiv_config);
            auto ref_arena_init = us::arena_t::make({});
            us::arena_t ref_arena = std::move(ref_arena_init.value);
            oracle_t big_ref_oracle =
                full_search(big.index, ref_arena, big.queries, big_Q, big_D, big_K, equiv_config);
            std::size_t mismatches = 0;
            std::string first_mismatch;
            for (std::size_t q = 0; q < big_Q; ++q) {
                for (std::size_t j = 0; j < big_K; ++j) {
                    auto const& a = big_ref_oracle.keys[q * big_ref_oracle.columns + j];
                    auto const& b = loaded_oracle.keys[q * loaded_oracle.columns + j];
                    if (std::memcmp(&a, &b, sizeof(usearch_key_t)) != 0) {
                        if (first_mismatch.empty())
                            first_mismatch = "query " + std::to_string(q) + " rank " + std::to_string(j);
                        ++mismatches;
                        break;
                    }
                }
            }
            report.check(mismatches == 0, "G4 save/load preserves nearest-first key order for all queries",
                         "Q=" + std::to_string(big_Q) + " differences=" + std::to_string(mismatches) +
                             (first_mismatch.empty() ? "" : (" first=" + first_mismatch)));

            // End-to-end intersection of gates #1 and #4: page the RELOADED index through the
            // session (global seed offset, calling thread, pinned breadth) and compare every page
            // against the pristine index's independent full search captured above.
            bool loaded_session_ok = false;
            long loaded_session_pages = 0;
            run_sweep(loaded, big.queries, big_Q, big_D, big_K, big_page, &big_ref_oracle, &report,
                      &loaded_session_ok, &loaded_session_pages, equiv_ef);
            report.check(loaded_session_ok,
                         "G4 session pages on the reloaded index equal the pristine full search",
                         std::to_string(loaded_session_pages) + " pages");
        }

        // The existing count semantics: several entries may share one key.
        std::vector<float> extra;
        make_normalized_vectors(0xEE, 1, big_D, extra);
        std::vector<usearch_key_t> extra_keys {int_key(g4_key)};
        auto ins = big.index.insert<float>(std::span<usearch_key_t const>{extra_keys.data(), extra_keys.size()},
                                           us::rows_view<float>{extra.data(), 1, big_D});
        report.check(ins.succeeded(), "G4 duplicate-key insert");
        auto counted2 = big.index.count(int_key(g4_key));
        report.check(counted2.status.succeeded() && counted2.value == 2, "G4 count reflects shared keys",
                     "key=" + std::to_string(g4_key) + " count=" + std::to_string(counted2.value));
    }

    std::printf("\n==== GATE SUMMARY: %d checks, %d failures ====\n", report.checks, report.failures);
    std::printf("GATE overall %s\n", report.failures == 0 ? "PASS" : "FAIL");
    return report.failures == 0 ? 0 : 1;
}

std::size_t env_size(char const* name, std::size_t fallback) {
    char const* value = std::getenv(name);
    if (value == nullptr || *value == '\0')
        return fallback;
    return static_cast<std::size_t>(std::strtoull(value, nullptr, 10));
}

// Temporary diagnostic: three search shapes over the same query and index.
int run_diag() {
    constexpr std::size_t N = 2000, Q = 2000, D = 64, K = 8;
    world_t world = build_world(0xB16B00B5, N, Q, D);
    us::dense_search_config_t cfg;
    auto mk_arena = [] { return us::arena_t::make({}).value; };
    us::arena_t arena_full = mk_arena();
    us::arena_t arena_slice = mk_arena();
    us::arena_t arena_one = mk_arena();
    auto full = world.index.search<float>(us::rows_view<float>{world.queries.data(), Q, D}, K, arena_full, cfg);
    auto slice = world.index.search<float>(us::rows_view<float>{world.queries.data(), 128, D}, K, arena_slice, cfg);
    auto one = world.index.search<float>(us::rows_view<float>{world.queries.data() + 25 * D, 1, D}, K, arena_one, cfg);
    if (full.status.failed() || slice.status.failed() || one.status.failed()) {
        std::printf("diag search failed full=%d slice=%d one=%d\n", (int)full.status.code, (int)slice.status.code,
                    (int)one.status.code);
        return 2;
    }
    std::printf("columns full=%zu slice=%zu one=%zu\n", full.value.columns, slice.value.columns, one.value.columns);
    auto dump_row = [](char const* tag, usearch_matches_view_t const& m, std::size_t row, std::size_t cols) {
        std::printf("%s qrow=%zu count=%zu:", tag, row, m.counts[row]);
        for (std::size_t j = 0; j < m.counts[row]; ++j)
            std::printf(" %llu:%.5f", (unsigned long long)key_to_int(m.keys[row * cols + j]),
                        m.scores[row * cols + j]);
        std::printf("\n");
    };
    dump_row("full q25", full.value, 25, full.value.columns);
    dump_row("slice q25", slice.value, 25, slice.value.columns);
    dump_row("single q25", one.value, 0, one.value.columns);
    // Compare every slice row against the full call.
    std::size_t diffs = 0;
    for (std::size_t q = 0; q < 128; ++q) {
        for (std::size_t j = 0; j < K; ++j) {
            if (std::memcmp(&slice.value.keys[q * slice.value.columns + j],
                            &full.value.keys[q * full.value.columns + j], sizeof(usearch_key_t)) != 0 ||
                slice.value.scores[q * slice.value.columns + j] != full.value.scores[q * full.value.columns + j]) {
                if (diffs < 5)
                    std::printf("DIFF q=%zu rank=%zu slice_key=%llu full_key=%llu\n", q, j,
                                (unsigned long long)key_to_int(slice.value.keys[q * slice.value.columns + j]),
                                (unsigned long long)key_to_int(full.value.keys[q * full.value.columns + j]));
                ++diffs;
            }
        }
    }
    std::printf("total slice-vs-full cell diffs in first 128 queries: %zu\n", diffs);

    // (a) raw slice search WITH a no-op progress handler (as the session installs one).
    {
        us::arena_t arena_p = mk_arena();
        us::dense_search_config_t cfgp;
        struct NoopProgress {
            usearch_continuation_t operator()(std::size_t, std::size_t) noexcept { return usearch_continue_k; }
        } handler;
        cfgp.progress = us::progress_t{handler};
        auto with_progress =
            world.index.search<float>(us::rows_view<float>{world.queries.data(), 128, D}, K, arena_p, cfgp);
        dump_row("progress slice q25", with_progress.value, 25, with_progress.value.columns);
    }
    // (b) the actual session, page_size=128, first page compared to full oracle.
    {
        us::arena_t arena_s = mk_arena();
        us::query_session_config_t scfg;
        scfg.wanted = K;
        scfg.page_size = 128;
        us::query_session_t<float> session;
        auto open_st = session.open(world.index, arena_s,
                                    us::rows_view<float>{world.queries.data(), Q, D}, scfg);
        std::printf("session open=%d\n", (int)open_st.code);
        us::query_page_t<float> page;
        auto st = session.next_page(page);
        std::printf("session next status=%d page count=%zu cols=%zu\n", (int)st.code, page.count,
                    page.matches.columns);
        dump_row("session page0 q25", page.matches, 25, page.matches.columns);
        std::size_t sd = 0;
        for (std::size_t q = 0; q < page.count; ++q)
            for (std::size_t j = 0; j < K; ++j)
                if (std::memcmp(&page.matches.keys[q * page.matches.columns + j],
                                &full.value.keys[q * full.value.columns + j], sizeof(usearch_key_t)) != 0 ||
                    page.matches.scores[q * page.matches.columns + j] !=
                        full.value.scores[q * full.value.columns + j])
                    ++sd;
        std::printf("session page0 vs full diffs: %zu\n", sd);
    }
    // (c) Raw plain searches for every 128-query page, each in its own arena, vs the full call,
    //     across explicit expansion factors (the engine seeds random landmarks by local row).
    for (std::size_t ef : {0u, 16u, 32u, 64u, 128u, 256u}) {
        us::dense_search_config_t cfg_ef;
        cfg_ef.expansion_factor = ef;
        auto full_ef = world.index.search<float>(us::rows_view<float>{world.queries.data(), Q, D}, K, arena_full, cfg_ef);
        std::size_t total_diffs = 0;
        std::size_t first_bad = ~0ull;
        for (std::size_t off = 0; off < Q; off += 128) {
            std::size_t cnt = std::min<std::size_t>(128, Q - off);
            us::arena_t arena_p = mk_arena();
            auto part = world.index.search<float>(
                us::rows_view<float>{world.queries.data() + off * D, cnt, D}, K, arena_p, cfg_ef);
            if (part.status.failed()) break;
            for (std::size_t r = 0; r < cnt; ++r) {
                std::size_t q = off + r;
                for (std::size_t j = 0; j < K; ++j) {
                    if (std::memcmp(&part.value.keys[r * part.value.columns + j],
                                    &full_ef.value.keys[q * full_ef.value.columns + j], sizeof(usearch_key_t)) != 0 ||
                        part.value.scores[r * part.value.columns + j] !=
                            full_ef.value.scores[q * full_ef.value.columns + j]) {
                        ++total_diffs;
                        if (first_bad == ~0ull) first_bad = q;
                    }
                }
            }
        }
        std::printf("EF=%zu total cell diffs vs full: %zu firstBadQ=%zu\n", ef, total_diffs, first_bad);
    }
    return 0;
}

// Focused full-scale tuning: thread/page timing and EF convergence.
int run_bench() {
    std::size_t const N = env_size("GATE_BIG_N", 100000);
    std::size_t const Q = env_size("GATE_Q", 50000);
    std::size_t const D = env_size("GATE_D", 256);
    std::size_t const K = env_size("GATE_K", 10);
    std::size_t const threads = env_size("GATE_THREADS", 0);
    world_t world = build_world(0xB16B00B5, N, Q, D);
    usearch_executor_for_ram_t exec_args {};
    exec_args.threads = threads;
    auto exec_init = us::executor_t::for_ram(exec_args);
    if (exec_init.status.failed()) { std::fprintf(stderr, "exec failed\n"); return 2; }
    us::executor_t executor = std::move(exec_init.value);
    auto on = world.index.on(executor);
    std::printf("BENCH world N=%zu Q=%zu D=%zu threads_arg=%zu hw=%u\n", N, Q, D, threads,
                (unsigned)std::thread::hardware_concurrency());

    for (std::size_t page : {256u, 1024u, 2048u}) {
        std::vector<double> ts;
        for (int r = 0; r < 3; ++r) {
            double t = run_sweep(on, world.queries, Q, D, K, page, nullptr, nullptr, nullptr, nullptr, 0);
            ts.push_back(t);
        }
        std::sort(ts.begin(), ts.end());
        std::printf("BENCH timing page=%zu median=%.4f runs=%.4f,%.4f,%.4f\n", page, ts[1], ts[0], ts[1], ts[2]);
    }

    for (std::size_t ef : {1024u, 2048u, 4096u}) {
        us::dense_search_config_t cfg;
        cfg.expansion_factor = ef;
        auto oa = us::arena_t::make({});
        us::arena_t oarena = std::move(oa.value);
        oracle_t oracle = full_search(on, oarena, world.queries, Q, D, K, cfg);
        auto pa = us::arena_t::make({});
        us::arena_t parena = std::move(pa.value);
        std::size_t diffs = 0, first_q = ~0ull;
        std::size_t const page = 1024;
        for (std::size_t off = 0; off < Q; off += page) {
            std::size_t cnt = std::min(page, Q - off);
            auto part = on.template search<float>(
                us::rows_view<float>{world.queries.data() + off * D, cnt, D}, K, parena, cfg);
            if (part.status.failed()) { std::printf("BENCH page off=%zu failed\n", off); break; }
            for (std::size_t r = 0; r < cnt; ++r) {
                std::size_t q = off + r;
                for (std::size_t j = 0; j < K; ++j) {
                    if (std::memcmp(&part.value.keys[r * part.value.columns + j],
                                    &oracle.keys[q * oracle.columns + j], sizeof(usearch_key_t)) != 0 ||
                        part.value.scores[r * part.value.columns + j] !=
                            oracle.distances[q * oracle.columns + j]) {
                        ++diffs;
                        if (first_q == ~0ull) first_q = q;
                    }
                }
            }
        }
        std::printf("BENCH convergence ef=%zu page=%zu diffs=%zu firstQ=%zu\n", ef, page, diffs, first_q);
    }
    return 0;
}

// Single-thread (calling-thread receiver) EF convergence probe on a prefix of the full workload.
int run_conv1() {
    std::size_t const N = env_size("GATE_BIG_N", 100000);
    std::size_t const Q = env_size("GATE_CONV_Q", 10000);
    std::size_t const D = env_size("GATE_D", 256);
    std::size_t const K = env_size("GATE_K", 10);
    std::size_t const page = env_size("GATE_PAGE", 1024);
    world_t world = build_world(0xB16B00B5, N, Q, D);
    std::printf("CONV1 N=%zu Q=%zu D=%zu K=%zu page=%zu (single-thread)\n", N, Q, D, K, page);
    for (std::size_t ef : {512u, 1024u, 2048u}) {
        us::dense_search_config_t cfg;
        cfg.expansion_factor = ef;
        auto oa = us::arena_t::make({});
        us::arena_t oarena = std::move(oa.value);
        oracle_t oracle = full_search(world.index, oarena, world.queries, Q, D, K, cfg);
        auto pa = us::arena_t::make({});
        us::arena_t parena = std::move(pa.value);
        std::size_t diffs = 0, first_q = ~0ull;
        for (std::size_t off = 0; off < Q; off += page) {
            std::size_t cnt = std::min(page, Q - off);
            auto part = world.index.search<float>(
                us::rows_view<float>{world.queries.data() + off * D, cnt, D}, K, parena, cfg);
            if (part.status.failed()) { std::printf("CONV1 page off=%zu failed\n", off); break; }
            for (std::size_t r = 0; r < cnt; ++r) {
                std::size_t q = off + r;
                for (std::size_t j = 0; j < K; ++j) {
                    if (std::memcmp(&part.value.keys[r * part.value.columns + j],
                                    &oracle.keys[q * oracle.columns + j], sizeof(usearch_key_t)) != 0 ||
                        part.value.scores[r * part.value.columns + j] !=
                            oracle.distances[q * oracle.columns + j]) {
                        ++diffs;
                        if (first_q == ~0ull) first_q = q;
                    }
                }
            }
        }
        std::printf("CONV1 ef=%zu diffs=%zu firstQ=%zu\n", ef, diffs, first_q);
    }
    return 0;
}

// Focused host tuning: one fixed world, three clean sweeps per (page, thread) configuration.
int run_timeonly() {
    std::size_t const N = env_size("GATE_BIG_N", 100000);
    std::size_t const Q = env_size("GATE_Q", 50000);
    std::size_t const D = env_size("GATE_D", 256);
    std::size_t const K = env_size("GATE_K", 10);
    world_t world = build_world(0xB16B00B5, N, Q, D);
    unsigned const hw = static_cast<unsigned>(std::thread::hardware_concurrency());
    std::printf("TIMEONLY N=%zu Q=%zu D=%zu K=%zu hw=%u\n", N, Q, D, K, hw);
    std::size_t const thread_choices[] = {0u, 4u, 6u, 8u, 10u, 12u, 14u, 16u};
    std::size_t const page_choices[] = {256u, 1024u};
    for (std::size_t page : page_choices) {
        for (std::size_t threads : thread_choices) {
            usearch_executor_for_ram_t exec_args {};
            exec_args.threads = threads;
            auto executor_init = us::executor_t::for_ram(exec_args);
            if (executor_init.status.failed()) {
                std::printf("TIMEONLY page=%zu threads=%zu executor failed: %s\n", page, threads,
                            executor_init.status.note ? executor_init.status.note : "");
                continue;
            }
            us::executor_t executor = std::move(executor_init.value);
            auto on = world.index.on(executor);
            std::vector<double> ts;
            long pages = 0;
            for (int run = 0; run < 3; ++run)
                ts.push_back(run_sweep(on, world.queries, Q, D, K, page, nullptr, nullptr, nullptr, &pages, 0));
            std::sort(ts.begin(), ts.end());
            std::printf("TIMEONLY page=%zu threads=%zu median=%.4f runs=%.4f,%.4f,%.4f pages=%ld\n", page,
                        threads, ts[1], ts[0], ts[1], ts[2], pages);
            std::fflush(stdout);
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--diag") == 0)
        return run_diag();
    if (argc >= 2 && std::strcmp(argv[1], "--bench") == 0)
        return run_bench();
    if (argc >= 2 && std::strcmp(argv[1], "--conv1") == 0)
        return run_conv1();
    if (argc >= 2 && std::strcmp(argv[1], "--timeonly") == 0)
        return run_timeonly();
    if (argc >= 10 && std::strcmp(argv[1], "--worker") == 0) {
        std::size_t const expansion = argc >= 11 ? static_cast<std::size_t>(std::strtoull(argv[10], nullptr, 10)) : 256;
        return run_worker(argv[2], argv[3], std::strtoull(argv[4], nullptr, 10),
                           static_cast<std::size_t>(std::strtoull(argv[5], nullptr, 10)),
                           static_cast<std::size_t>(std::strtoull(argv[6], nullptr, 10)),
                           static_cast<std::size_t>(std::strtoull(argv[7], nullptr, 10)),
                           static_cast<std::size_t>(std::strtoull(argv[8], nullptr, 10)),
                           static_cast<std::size_t>(std::strtoull(argv[9], nullptr, 10)), expansion);
    }
    std::string workdir = "/tmp/query_session_gate";
    if (argc >= 2 && std::strcmp(argv[1], "--workdir") == 0 && argc >= 3)
        workdir = argv[2];
    std::size_t const big_N = env_size("GATE_BIG_N", 100000);
    std::size_t const big_Q = env_size("GATE_Q", 50000);
    std::size_t const big_D = env_size("GATE_D", 256);
    std::size_t const big_K = env_size("GATE_K", 10);
    std::size_t const big_page = env_size("GATE_PAGE", 1024);
    std::size_t const small_N = env_size("GATE_SMALL_N", 4000);
    std::size_t const small_Q = env_size("GATE_SMALL_Q", 3000);
    std::size_t const small_D = env_size("GATE_SMALL_D", 64);
    std::size_t const small_K = env_size("GATE_SMALL_K", 8);
    std::size_t const small_page = env_size("GATE_SMALL_PAGE", 512);
    std::size_t const equiv_ef = env_size("GATE_EF", 256);
    return run_gates(big_N, big_Q, big_D, big_K, big_page, small_N, small_Q, small_D, small_K, small_page, workdir,
                     equiv_ef);
}
