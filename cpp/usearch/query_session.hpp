/**
 *  @file cpp/usearch/query_session.hpp
 *  @author Feedback UID 10
 *  @date December 2026
 *  @brief A bounded, resumable session that pages one batch of dense queries through `search`.
 *
 *  A plain `dense_index::search` answers every query row of a batch at once and packs all of
 *  their matches into one arena, so a large batch keeps the whole result tape resident and a
 *  cancellation leaves no cursor the caller can continue from. `query_session_t` cuts the query
 *  matrix into fixed-size pages along its batch axis and answers one page per `next_page` call,
 *  delegating each page to the same `search` verb with the same knobs an independent full search
 *  would use. The session sets `dense_search_config_t::row_seed_offset` to the page's global
 *  cursor, so the engine seeds every page row's stochastic landmarks exactly as the corresponding
 *  row of one whole-batch call; on the calling-thread receiver the walk width is batch-shape
 *  constant, and pages therefore match a full search key for key, distance for distance and in
 *  the same nearest-first order, while every row keeps its global query attribution through the
 *  page's `offset`. (A caller driving a multi-thread executor should compare strict equivalence
 *  on the calling-thread receiver; the threaded saturated tail-width scheduling is a separate,
 *  engine-level near-determinism property and the performance path this session pages through.)
 *
 *  The session retains no results between pages: one reusable `arena_t` holds the current page
 *  and is rewound by the next search. Its only durable state is a deterministic token - a
 *  versioned, checksummed record of the geometry, the query batch's fingerprint, the search knobs
 *  and the committed cursor - encoded as URL-safe Base64. A token produced before a cancellation,
 *  a `save_token`/`load_token` round trip or a process restart resumes at the first query of the
 *  page that was not delivered, so pages are neither repeated nor skipped. A page interrupted
 *  inside its search is never committed: the cursor stays at that page's first query and the page
 *  is recomputed once on resume (search is read-only, so recomputation is safe).
 *
 *  The session is additive: `describe`, `search`, `count`, `save` and `load_ram` keep their
 *  signatures and ordering semantics. It is a C++23 SDK header consumed through `usearch::cpp`,
 *  exactly like `dense_index.hpp`.
 *
 *  @code{.cpp}
 *  namespace us = unum::usearch;
 *  auto [index, st] = us::dense_index_t::init_ram({
 *      .metric = usearch_dense_metric_angular_k,
 *      .quantization = usearch_scalar_bf16_k,
 *      .dimensions = 256});
 *  auto [arena, as] = us::arena_t::make({});
 *  us::query_session_config_t config;
 *  config.wanted = 10;
 *  config.page_size = 256;
 *  us::query_session_t<float> session;
 *  if (auto st = session.open(index, arena, {queries.data(), queries.size(), 256}, config); st.failed())
 *      return st;
 *  while (!session.finished()) {
 *      us::query_page_t<float> page;
 *      if (auto st = session.next_page(page); st.failed()) {
 *          if (st.code == us::status_code_t::cancelled_k)
 *              std::cout << "canceled at " << session.token_text() << "\n";
 *          break;
 *      }
 *      for (std::size_t q = 0; q < page.count; ++q)
 *          for (std::size_t j = 0; j < page.matches.counts[q]; ++j)
 *              use(page.global_query(q), page.key(q, j), page.distance(q, j));
 *  }
 *  // Later, in another process:
 *  auto token = us::query_session_t<float>::read_token_file("session.token").value;
 *  us::query_session_t<float> resumed;
 *  resumed.resume(index, arena, {queries.data(), queries.size(), 256}, token, config);
 *  @endcode
 */
#pragma once

#include <atomic>     // `std::atomic` - the cooperative cancel flag
#include <cstddef>    // `std::size_t`
#include <cstdint>    // fixed-width token fields
#include <cstdio>     // `std::fopen` and friends for token files
#include <cstring>    // `std::memcpy`
#include <string>     // token text and file paths
#include <string_view>
#include <utility>    // `std::move`
#include <vector>     // the serialized token record

#include "usearch/dense_index.hpp" // `dense_index_t`, `dense_search_config_t`, `arena_t`, `rows_view`

namespace unum::usearch {

#pragma region Token codec

/** Magic prefix of a serialized query token: "UQST" (USearch Query Session Token). */
inline constexpr std::uint32_t query_token_magic_k = 0x54535155u;
/** Token record version this header reads and writes. */
inline constexpr std::uint16_t query_token_version_k = 1u;
/** The token text alphabet is URL-safe Base64 without padding. */
inline constexpr char query_token_alphabet_k[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

/** The deterministic, position-only state a query session can be resumed from. */
struct query_token_t {
    std::uint64_t query_count = 0;       ///< Total query rows in the batch.
    std::uint64_t dimensions = 0;        ///< Values per query row.
    std::uint32_t scalar = usearch_scalar_unknown_k; ///< `usearch_scalar_t` of the query rows.
    std::uint32_t wanted = 0;            ///< Matches kept per query (`k`).
    std::uint32_t page_size = 0;         ///< Query rows per page.
    std::uint32_t expansion_factor = 0;  ///< Walk breadth; zero lets the engine derive it.
    std::int32_t traversal = static_cast<std::int32_t>(usearch_traversal_unknown_k); ///< `usearch_traversal_t`.
    std::uint64_t fingerprint = 0;       ///< Deterministic checksum of the query bytes.
    std::uint64_t completed_queries = 0; ///< Cursor: the first query of the next page.
    std::uint64_t completed_pages = 0;   ///< Pages already delivered.
};

/** IEEE CRC-32 of a byte range, used to detect a truncated or hand-edited token. */
inline std::uint32_t query_token_crc32_(std::uint8_t const* data, std::size_t size) noexcept {
    std::uint32_t crc = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < size; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (0xEDB88320u & static_cast<std::uint32_t>(-static_cast<std::int32_t>(crc & 1u)));
    }
    return crc ^ 0xFFFFFFFFu;
}

/** Appends a little-endian fixed-width value to a token byte vector. */
template <typename integer_type_>
inline void query_token_append_le_(std::vector<std::uint8_t>& out, integer_type_ value) noexcept {
    for (std::size_t byte = 0; byte < sizeof(integer_type_); ++byte)
        out.push_back(static_cast<std::uint8_t>((static_cast<std::uint64_t>(value) >> (8 * byte)) & 0xFFu));
}

/** Reads a little-endian fixed-width value from a token record at @p offset. */
template <typename integer_type_>
inline bool query_token_read_le_(std::vector<std::uint8_t> const& bytes, std::size_t& offset, integer_type_& value) noexcept {
    if (offset + sizeof(integer_type_) > bytes.size())
        return false;
    std::uint64_t assembled = 0;
    for (std::size_t byte = 0; byte < sizeof(integer_type_); ++byte)
        assembled |= static_cast<std::uint64_t>(bytes[offset + byte]) << (8 * byte);
    value = static_cast<integer_type_>(assembled);
    offset += sizeof(integer_type_);
    return true;
}

/**
 *  @brief Encodes a token record into its versioned binary form.
 *
 *  The layout is fixed-width and little-endian, with a magic, a version, the record length and a
 *  trailing CRC-32, so the encoding is identical on every little-endian host the platform runs.
 */
inline std::vector<std::uint8_t> query_token_encode_binary(query_token_t const& token) {
    std::vector<std::uint8_t> bytes;
    bytes.reserve(72);
    query_token_append_le_<std::uint32_t>(bytes, query_token_magic_k);
    query_token_append_le_<std::uint16_t>(bytes, query_token_version_k);
    auto const length_field_offset = bytes.size();
    query_token_append_le_<std::uint16_t>(bytes, 0u); // record length, patched once the body is written
    query_token_append_le_<std::uint64_t>(bytes, token.query_count);
    query_token_append_le_<std::uint64_t>(bytes, token.dimensions);
    query_token_append_le_<std::uint32_t>(bytes, token.scalar);
    query_token_append_le_<std::uint32_t>(bytes, token.wanted);
    query_token_append_le_<std::uint32_t>(bytes, token.page_size);
    query_token_append_le_<std::uint32_t>(bytes, token.expansion_factor);
    query_token_append_le_<std::int32_t>(bytes, token.traversal);
    query_token_append_le_<std::uint64_t>(bytes, token.fingerprint);
    query_token_append_le_<std::uint64_t>(bytes, token.completed_queries);
    query_token_append_le_<std::uint64_t>(bytes, token.completed_pages);
    // The record ends with one CRC-32 over every preceding byte, so its length is the body plus
    // the four CRC bytes; patch the length field before computing the checksum.
    auto const record_length = static_cast<std::uint16_t>(bytes.size() + sizeof(std::uint32_t));
    bytes[length_field_offset + 0] = static_cast<std::uint8_t>(record_length & 0xFFu);
    bytes[length_field_offset + 1] = static_cast<std::uint8_t>((record_length >> 8) & 0xFFu);
    query_token_append_le_<std::uint32_t>(bytes, query_token_crc32_(bytes.data(), bytes.size()));
    return bytes;
}

/** Decodes and checksum-validates a binary token; returns `malformed_k` on any inconsistency. */
inline expected<query_token_t> query_token_decode_binary(std::vector<std::uint8_t> const& bytes) noexcept {
    std::size_t offset = 0;
    std::uint32_t magic = 0;
    std::uint16_t version = 0;
    std::uint16_t record_length = 0;
    if (!query_token_read_le_(bytes, offset, magic) || magic != query_token_magic_k)
        return {{}, {status_code_t::malformed_k, "query token: bad magic"}};
    if (!query_token_read_le_(bytes, offset, version) || version != query_token_version_k)
        return {{}, {status_code_t::unsupported_k, "query token: unsupported version"}};
    if (!query_token_read_le_(bytes, offset, record_length) || record_length != bytes.size() || record_length < 40)
        return {{}, {status_code_t::malformed_k, "query token: bad record length"}};
    auto const crc_offset = bytes.size() - sizeof(std::uint32_t);
    std::uint32_t stored_crc = 0;
    std::size_t crc_read_offset = crc_offset;
    if (!query_token_read_le_(bytes, crc_read_offset, stored_crc))
        return {{}, {status_code_t::malformed_k, "query token: missing crc"}};
    if (query_token_crc32_(bytes.data(), crc_offset) != stored_crc)
        return {{}, {status_code_t::malformed_k, "query token: checksum mismatch"}};
    query_token_t token;
    if (!query_token_read_le_(bytes, offset, token.query_count) ||
        !query_token_read_le_(bytes, offset, token.dimensions) ||
        !query_token_read_le_(bytes, offset, token.scalar) ||
        !query_token_read_le_(bytes, offset, token.wanted) ||
        !query_token_read_le_(bytes, offset, token.page_size) ||
        !query_token_read_le_(bytes, offset, token.expansion_factor) ||
        !query_token_read_le_(bytes, offset, token.traversal) ||
        !query_token_read_le_(bytes, offset, token.fingerprint) ||
        !query_token_read_le_(bytes, offset, token.completed_queries) ||
        !query_token_read_le_(bytes, offset, token.completed_pages))
        return {{}, {status_code_t::malformed_k, "query token: truncated fields"}};
    if (token.page_size == 0 || token.wanted == 0 || token.dimensions == 0 ||
        token.completed_queries > token.query_count)
        return {{}, {status_code_t::malformed_k, "query token: inconsistent cursor"}};
    return {token, {}};
}

/** Encodes binary token bytes as unpadded URL-safe Base64 text. */
inline std::string query_token_base64_encode(std::vector<std::uint8_t> const& bytes) {
    std::string text;
    text.reserve(((bytes.size() + 2) / 3) * 4);
    for (std::size_t i = 0; i < bytes.size(); i += 3) {
        std::uint32_t chunk = static_cast<std::uint32_t>(bytes[i]) << 16;
        std::size_t remaining = bytes.size() - i;
        if (remaining > 1)
            chunk |= static_cast<std::uint32_t>(bytes[i + 1]) << 8;
        if (remaining > 2)
            chunk |= bytes[i + 2];
        text.push_back(query_token_alphabet_k[(chunk >> 18) & 0x3F]);
        text.push_back(query_token_alphabet_k[(chunk >> 12) & 0x3F]);
        if (remaining > 1)
            text.push_back(query_token_alphabet_k[(chunk >> 6) & 0x3F]);
        if (remaining > 2)
            text.push_back(query_token_alphabet_k[chunk & 0x3F]);
    }
    return text;
}

/** Decodes unpadded URL-safe Base64 text back into binary token bytes. */
inline expected<std::vector<std::uint8_t>> query_token_base64_decode(std::string_view text) noexcept {
    auto value_of = [](char c) noexcept -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '-') return 62;
        if (c == '_') return 63;
        if (c == '=') return -2; // padding
        return -1;
    };
    std::vector<std::uint8_t> bytes;
    bytes.reserve((text.size() * 3) / 4);
    std::uint32_t accumulator = 0;
    int bits = 0;
    for (char c : text) {
        int const value = value_of(c);
        if (value == -2)
            break; // padding ends the payload
        if (value < 0)
            return {{}, {status_code_t::malformed_k, "query token: bad base64 character"}};
        accumulator = (accumulator << 6) | static_cast<std::uint32_t>(value);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            bytes.push_back(static_cast<std::uint8_t>((accumulator >> bits) & 0xFFu));
            accumulator &= (1u << bits) - 1u;
        }
    }
    return {std::move(bytes), {}};
}

/** Hashes the addressed query bytes with a fixed-seed 64-bit mixer; deterministic across runs. */
inline std::uint64_t query_fingerprint64_(std::uint8_t const* data, std::size_t bytes) noexcept {
    // xxHash-style avalanche over little-endian lanes, followed by the length and a fixed seed.
    constexpr std::uint64_t prime1 = 0x9E3779B185EBCA87ull;
    constexpr std::uint64_t prime2 = 0xC2B2AE3D27D4EB4Full;
    std::uint64_t hash = prime1 ^ static_cast<std::uint64_t>(bytes);
    std::size_t lanes = bytes / 8;
    for (std::size_t lane = 0; lane < lanes; ++lane) {
        std::uint64_t word = 0;
        for (int byte = 0; byte < 8; ++byte)
            word |= static_cast<std::uint64_t>(data[lane * 8 + byte]) << (8 * byte);
        word *= prime2;
        word ^= word >> 31;
        word *= prime1;
        hash ^= word;
        hash = (hash << 23) | (hash >> 41);
        hash += prime2;
    }
    for (std::size_t tail = lanes * 8; tail < bytes; ++tail) {
        hash ^= static_cast<std::uint64_t>(data[tail]) * prime1;
        hash = (hash << 11) | (hash >> 53);
        hash *= prime2;
    }
    hash ^= hash >> 33;
    hash *= prime2;
    hash ^= hash >> 29;
    hash *= prime1;
    hash ^= hash >> 32;
    return hash;
}

#pragma endregion Token codec

#pragma region Session config and page

/**
 *  @brief Knobs of a query session: how many queries one page carries, how many matches each
 *  query keeps, and the search knobs every page shares with an independent full search.
 */
struct query_session_config_t {
    /** Matches kept per query (`k`); must be positive and is copied into every page's search. */
    std::size_t wanted = 10;

    /** Query rows per page; the bounded working set scales with this, not with the batch. */
    std::size_t page_size = 256;

    /**
     *  Search knobs shared by every page. `progress` is replaced by the session's cancel handler
     *  (chained to `progress_hook`); the other fields - breadth, traversal, predicate and stats -
     *  pass through unchanged, so pages use exactly the semantics a full search would.
     */
    dense_search_config_t search {};

    /**
     *  Optional caller-owned progress observer for the current page. Its `operator()` hears
     *  `(completed, total)` query counts inside the page and returns false to cancel that page;
     *  the session cursor is then left at the page's first query. The pointer must outlive every
     *  `next_page` call that names it through this config copy.
     */
    struct progress_hook_t {
        virtual ~progress_hook_t() = default;
        virtual bool on_progress(std::size_t completed, std::size_t total) noexcept = 0;
    }* progress_hook = nullptr;
};

/** One delivered page: the packed matches of `count` consecutive queries starting at `offset`. */
template <an_element element_type_>
struct query_page_t {
    /** The page's matches, packed exactly as `dense_index::search` writes them in the arena. */
    usearch_matches_view_t matches {};

    /** Global index of this page's first query in the caller's batch. */
    std::size_t offset = 0;

    /** Query rows this page answers (the last page may be shorter than `page_size`). */
    std::size_t count = 0;

    /** Zero-based page ordinal. */
    std::size_t index = 0;

    /** True when this page ends the batch. */
    bool last = false;

    /** The global query index of row @p row within this page. */
    std::size_t global_query(std::size_t row) const noexcept { return offset + row; }

    /** Key of match @p match of page row @p row; `match` is below `matches.counts[row]`. */
    usearch_key_t const& key(std::size_t row, std::size_t match) const noexcept {
        return matches.keys[row * matches.columns + match];
    }

    /** Distance of match @p match of page row @p row, nearest-first. */
    usearch_distance_t distance(std::size_t row, std::size_t match) const noexcept {
        return matches.scores[row * matches.columns + match];
    }
};

#pragma endregion Session config and page

/**
 *  @brief A bounded, recoverable pagination session over one dense index and one query matrix.
 *
 *  The session is a lightweight cursor: it names the index receiver and arena it searches through,
 *  holds a non-owning view of the caller's query rows, and stores the committed offset and the
 *  token state. It never accumulates match results. One session may be driven from a single thread;
 *  `cancel` is atomic and may be called from another thread while a page is in flight (the flag is
 *  observed at page boundaries, and inside a page when a `progress_hook` is installed).
 *
 *  @p index_type_ is the index receiver the verbs run through: the owning @c dense_index_t blocks
 *  on the calling thread, while `dense_index_t::on(executor)` returns a caller-owned receiver whose
 *  verbs fan out over that executor's threads. Both answer the same blocking `search` shape.
 *
 *  Lifecycle states: `open`/`resume` place the cursor at a token's offset; successful
 *  `next_page` calls commit the page by advancing the cursor; a cancelled or failed page leaves
 *  the cursor unchanged. `token_text`/`save_token` serialize the cursor at any point, and
 *  `resume` on a fresh session validates the re-supplied batch against the token before
 *  continuing.
 */
template <an_element element_type_, typename index_type_ = dense_index_t>
class query_session_t {
  public:
    using element_t = element_type_;
    using page_t = query_page_t<element_type_>;

    query_session_t() noexcept = default;

    /** Opens a fresh session over all rows of @p queries, starting at query zero. */
    status_t open(index_type_& index, arena_t& arena, rows_view<element_type_> queries,
                  query_session_config_t const& config = {}) noexcept {
        if (auto status = validate_config_(config); status.failed())
            return status;
        if (queries.count == 0 || queries.columns == 0 || queries.first_row == nullptr)
            return {status_code_t::invalid_argument_k, "query session: empty query matrix"};
        index_ = &index;
        arena_ = &arena;
        queries_ = queries;
        config_ = config;
        fingerprint_ = query_fingerprint64_(reinterpret_cast<std::uint8_t const*>(queries.first_row),
                                          queries.count * queries.stride);
        offset_ = 0;
        pages_ = 0;
        cancel_.store(false, std::memory_order_relaxed);
        state_ = state_running_;
        return {};
    }

    /**
     *  @brief Continues from @p token_text (URL-safe Base64 of a token from `token_text` or a
     *  token file).
     *
     *  The re-supplied @p queries must match the token's count, width, scalar and fingerprint;
     *  otherwise the call returns `config_mismatch_k`/`malformed_k` and the session stays closed.
     *  The config's `wanted` and `page_size` must equal the token's.
     */
    status_t resume(index_type_& index, arena_t& arena, rows_view<element_type_> queries,
                   std::string_view token_text, query_session_config_t const& config = {}) noexcept {
        auto decoded_text = query_token_base64_decode(token_text);
        if (decoded_text.status.failed())
            return decoded_text.status;
        auto decoded = query_token_decode_binary(decoded_text.value);
        if (decoded.status.failed())
            return decoded.status;
        query_token_t const& token = decoded.value;
        if (auto status = validate_config_(config); status.failed())
            return status;
        if (token.wanted != config.wanted || token.page_size != config.page_size)
            return {status_code_t::config_mismatch_k, "query session: token k/page_size differ from config"};
        if (token.scalar != static_cast<std::uint32_t>(scalar_of<element_type_>))
            return {status_code_t::config_mismatch_k, "query session: token scalar differs from query type"};
        if (token.query_count != queries.count || token.dimensions != queries.columns ||
            queries.first_row == nullptr)
            return {status_code_t::config_mismatch_k, "query session: query shape differs from token"};
        auto const fingerprint = query_fingerprint64_(
            reinterpret_cast<std::uint8_t const*>(queries.first_row), queries.count * queries.stride);
        if (fingerprint != token.fingerprint)
            return {status_code_t::config_mismatch_k, "query session: query batch fingerprint differs from token"};
        if (token.expansion_factor != config.search.expansion_factor ||
            static_cast<std::int32_t>(config.search.traversal) != token.traversal)
            return {status_code_t::config_mismatch_k, "query session: search knobs differ from token"};
        index_ = &index;
        arena_ = &arena;
        queries_ = queries;
        config_ = config;
        fingerprint_ = fingerprint;
        offset_ = token.completed_queries;
        pages_ = token.completed_pages;
        cancel_.store(false, std::memory_order_relaxed);
        state_ = offset_ >= queries_.count ? state_finished_ : state_running_;
        return {};
    }

    /**
     *  @brief Answers the next page into @p page.
     *
     *  On success @p page names matches inside the session's arena, valid until the next search
     *  call on that arena (the following `next_page` rewinds it). On cancellation or failure the
     *  cursor is unchanged and the returned status carries the reason; a cancelled session keeps
     *  its token at the uncommitted page and can be retried with `resume` (or `clear_cancel` +
     *  `next_page` on the same object).
     */
    status_t next_page(page_t& page) noexcept {
        page = {};
        if (index_ == nullptr || arena_ == nullptr)
            return {status_code_t::uninitialized_k, "query session: open or resume first"};
        if (state_ == state_finished_ || offset_ >= queries_.count) {
            state_ = state_finished_;
            return {};
        }
        if (cancel_.load(std::memory_order_relaxed)) {
            state_ = state_cancelled_;
            return {status_code_t::cancelled_k, "query session: cancelled before the page started"};
        }

        std::size_t const begin = offset_;
        std::size_t const remaining = queries_.count - begin;
        std::size_t const count = remaining < config_.page_size ? remaining : config_.page_size;
        auto slice = slice_rows_(queries_, begin, count);

        dense_search_config_t search_config = config_.search;
        // The engine seeds each row's stochastic landmarks from its LOCAL row inside this search
        // call (`seeded_stream(row + 1)`). A page is a slice of the caller's logical batch, so
        // name its first row's global offset: page row `r` then seeds `begin + r + 1`, exactly
        // the seed the independent whole-batch search gives global query `begin + r`. On the
        // calling-thread receiver the walk width is batch-shape constant (one), so with identical
        // knobs every page is bit-identical to the corresponding rows of that full search at any
        // scale and expansion. The offset is cursor-derived, never part of the resumable token's
        // knob fingerprint.
        search_config.row_seed_offset = begin;
        // A progress handler makes the engine split the call into per-step chunks and take its
        // stepped walk, which can rank a few boundary queries differently from one whole-batch
        // call. The default page path therefore installs no handler and is the same verb call an
        // independent full search makes on the slice (with the global seed offset above), so pages
        // match it exactly. The handler is chained only when the caller opts into in-page
        // observation/cancellation via `progress_hook`; page-boundary cancellation through
        // `cancel()` needs no handler.
        if (config_.progress_hook != nullptr)
            search_config.progress = progress_t{*this};

        auto answer = index_->template search<element_type_>(slice, config_.wanted, *arena_, search_config);
        if (answer.status.failed()) {
            if (answer.status.code == status_code_t::cancelled_k)
                state_ = state_cancelled_;
            return answer.status;
        }

        page.matches = answer.value;
        page.offset = begin;
        page.count = count;
        page.index = pages_;
        page.last = begin + count >= queries_.count;

        // Commit point: the page is fully written and its arena output is complete.
        offset_ = begin + count;
        ++pages_;
        state_ = page.last ? state_finished_ : state_running_;
        return {};
    }

    /** Requests cancellation of the in-flight page, or of the next page when called between them. */
    void cancel() noexcept { cancel_.store(true, std::memory_order_relaxed); }

    /** Clears a latched cancellation so the same session can retry its uncommitted page. */
    void clear_cancel() noexcept { cancel_.store(false, std::memory_order_relaxed); }

    bool cancel_requested() const noexcept { return cancel_.load(std::memory_order_relaxed); }
    bool cancelled() const noexcept { return state_ == state_cancelled_; }
    bool finished() const noexcept { return state_ == state_finished_ || offset_ >= queries_.count; }

    /** The deterministic token record at the current committed cursor. */
    query_token_t token() const noexcept {
        query_token_t token;
        token.query_count = queries_.count;
        token.dimensions = queries_.columns;
        token.scalar = static_cast<std::uint32_t>(scalar_of<element_type_>);
        token.wanted = config_.wanted;
        token.page_size = config_.page_size;
        token.expansion_factor = config_.search.expansion_factor;
        token.traversal = static_cast<std::int32_t>(config_.search.traversal);
        token.fingerprint = fingerprint_;
        token.completed_queries = offset_;
        token.completed_pages = pages_;
        return token;
    }

    /** The token as URL-safe Base64 text, the form callers pass to `resume` and store. */
    std::string token_text() const { return query_token_base64_encode(query_token_encode_binary(token())); }

    /** Writes the Base64 token plus a trailing newline to @p path (atomic-ish overwrite). */
    status_t save_token(std::string_view path) const noexcept {
        std::string const text = token_text();
        return write_file_(path, text + "\n");
    }

    /** Reads a token file written by `save_token`; surrounding whitespace is trimmed. */
    static expected<std::string> read_token_file(std::string_view path) noexcept {
        auto bytes = read_file_(path);
        if (bytes.status.failed())
            return {{}, bytes.status};
        std::string text(reinterpret_cast<char const*>(bytes.value.data()), bytes.value.size());
        auto const first = text.find_first_not_of(" \t\r\n");
        auto const last = text.find_last_not_of(" \t\r\n");
        if (first == std::string::npos)
            return {{}, {status_code_t::malformed_k, "query token file is empty"}};
        return {text.substr(first, last - first + 1), {}};
    }

    std::size_t completed_queries() const noexcept { return offset_; }
    std::size_t completed_pages() const noexcept { return pages_; }
    std::size_t total_queries() const noexcept { return queries_.count; }
    std::size_t page_size() const noexcept { return config_.page_size; }

    /** Progress callback target for `progress_t{*this}`: chains the caller hook and the cancel flag. */
    usearch_continuation_t operator()(std::size_t completed, std::size_t total) noexcept {
        if (config_.progress_hook != nullptr && !config_.progress_hook->on_progress(completed, total))
            cancel_.store(true, std::memory_order_relaxed);
        return cancel_.load(std::memory_order_relaxed) ? usearch_cancel_k : usearch_continue_k;
    }

  private:
    enum state_t : std::uint8_t { state_closed_ = 0, state_running_, state_cancelled_, state_finished_ };

    static status_t validate_config_(query_session_config_t const& config) noexcept {
        if (config.wanted == 0)
            return {status_code_t::invalid_argument_k, "query session: wanted (k) must be positive"};
        if (config.page_size == 0)
            return {status_code_t::invalid_argument_k, "query session: page_size must be positive"};
        if (config.page_size > 1u << 24)
            return {status_code_t::invalid_argument_k, "query session: page_size is unreasonably large"};
        return {};
    }

    static rows_view<element_type_> slice_rows_(rows_view<element_type_> view, std::size_t begin,
                                                std::size_t count) noexcept {
        auto const row_elements = view.stride / sizeof(element_type_);
        return rows_view<element_type_>{view.first_row + begin * row_elements, count, view.columns, view.stride};
    }

    static status_t write_file_(std::string_view path, std::string const& content) noexcept {
        FILE* file = std::fopen(std::string(path).c_str(), "wb");
        if (file == nullptr)
            return {status_code_t::io_k, "query session: cannot open token file for writing"};
        auto const written = std::fwrite(content.data(), 1, content.size(), file);
        auto const closed = std::fclose(file);
        if (written != content.size() || closed != 0)
            return {status_code_t::io_k, "query session: failed writing token file"};
        return {};
    }

    static expected<std::vector<std::uint8_t>> read_file_(std::string_view path) noexcept {
        FILE* file = std::fopen(std::string(path).c_str(), "rb");
        if (file == nullptr)
            return {{}, {status_code_t::io_k, "query session: cannot open token file for reading"}};
        if (std::fseek(file, 0, SEEK_END) != 0) {
            std::fclose(file);
            return {{}, {status_code_t::io_k, "query session: cannot seek token file"}};
        }
        auto const size = static_cast<std::size_t>(std::ftell(file));
        if (std::fseek(file, 0, SEEK_SET) != 0) {
            std::fclose(file);
            return {{}, {status_code_t::io_k, "query session: cannot rewind token file"}};
        }
        std::vector<std::uint8_t> bytes(size);
        auto const read = std::fread(bytes.data(), 1, size, file);
        std::fclose(file);
        if (read != size)
            return {{}, {status_code_t::io_k, "query session: short read of token file"}};
        return {std::move(bytes), {}};
    }

    index_type_* index_ = nullptr;
    arena_t* arena_ = nullptr;
    rows_view<element_type_> queries_ {};
    query_session_config_t config_ {};
    std::uint64_t fingerprint_ = 0;
    std::size_t offset_ = 0;
    std::size_t pages_ = 0;
    std::atomic<bool> cancel_ {false};
    state_t state_ = state_closed_;
};

} // namespace unum::usearch
