// KV events from the block manager: which records reach the ring when a block
// is announced, loses its hash, or the prefix cache is reset.
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "csrc/core/block_manager.h"
#include "csrc/core/kv_event_ring.h"

namespace tnd {
namespace {

struct Seen {
    KvEventKind kind;
    uint64_t hash;
    bool has_parent;
    uint64_t parent;
    std::vector<int32_t> tokens;
};

std::vector<Seen> drain_all(KvEventRing& ring) {
    std::vector<Seen> out;
    ring.drain(1u << 20, [&](const KvEventRecord& r, const int32_t* t) {
        Seen s{r.kind, r.hash, r.has_parent != 0, r.parent, {}};
        if (t != nullptr) s.tokens.assign(t, t + ring.block_size());
        out.push_back(std::move(s));
    });
    return out;
}

constexpr int32_t kB = 4;  // tokens per block

// Give request `req` `n_blocks` full blocks, register them under hashes
// lo[0..n) and announce them with tokens 100*req + position.
void store(BlockManager& m, int32_t req, const std::vector<uint64_t>& lo) {
    const int32_t n = static_cast<int32_t>(lo.size());
    std::vector<int32_t> out(n);
    ASSERT_TRUE(m.allocate_slots(req, 0, n * kB, nullptr, nullptr, 0, out.data()).success);
    std::vector<uint64_t> hi(n, 7);
    m.cache_full_blocks(req, lo.data(), hi.data(), 0, n);
    std::vector<int32_t> tokens(static_cast<size_t>(n) * kB);
    for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = 100 * req + static_cast<int32_t>(i);
    m.publish_stored_blocks(req, lo.data(), 0, n, tokens.data(), false, 0);
}

TEST(KvEventRing, KeepsOrderAndCountsWhatItDrops) {
    KvEventRing ring(4, 2);
    const int32_t t[2] = {5, 6};
    EXPECT_EQ(ring.capacity(), 4u);
    EXPECT_TRUE(ring.push_stored(11, false, 0, t));
    EXPECT_TRUE(ring.push_stored(12, true, 11, t));
    EXPECT_TRUE(ring.push_removed(11));
    EXPECT_TRUE(ring.push_cleared());
    EXPECT_FALSE(ring.push_removed(12));  // full: dropped, not blocked
    EXPECT_EQ(ring.dropped(), 1u);
    const auto seen = drain_all(ring);
    ASSERT_EQ(seen.size(), 4u);
    EXPECT_EQ(seen[0].kind, KvEventKind::kStored);
    EXPECT_FALSE(seen[0].has_parent);
    EXPECT_EQ(seen[1].parent, 11u);
    EXPECT_EQ(seen[1].tokens, (std::vector<int32_t>{5, 6}));
    EXPECT_EQ(seen[2].kind, KvEventKind::kRemoved);
    EXPECT_EQ(seen[3].kind, KvEventKind::kCleared);
    EXPECT_TRUE(ring.push_removed(12));  // room again after the drain
}

TEST(BlockManagerKvEvents, NoRingWritesNothingAndCostsNoState) {
    BlockManager m(8, kB, 8, /*enable_caching=*/true);
    EXPECT_FALSE(m.kv_events_on());
    store(m, 0, {21, 22});  // publish_stored_blocks is a no-op without a ring
    m.free_request(0);
    m.reset_prefix_cache();
}

TEST(BlockManagerKvEvents, StoredCarriesTheBlocksTokensAndItsParent) {
    BlockManager m(8, kB, 8, true);
    KvEventRing ring(64, kB);
    m.set_kv_event_ring(&ring);
    store(m, 1, {21, 22});
    const auto seen = drain_all(ring);
    ASSERT_EQ(seen.size(), 2u);
    EXPECT_EQ(seen[0].kind, KvEventKind::kStored);
    EXPECT_EQ(seen[0].hash, 21u);
    EXPECT_FALSE(seen[0].has_parent);
    EXPECT_EQ(seen[0].tokens, (std::vector<int32_t>{100, 101, 102, 103}));
    EXPECT_EQ(seen[1].hash, 22u);
    EXPECT_TRUE(seen[1].has_parent);
    EXPECT_EQ(seen[1].parent, 21u);
    EXPECT_EQ(seen[1].tokens, (std::vector<int32_t>{104, 105, 106, 107}));

    // Announcing the same blocks again writes nothing: one stored per block.
    const uint64_t lo[2] = {21, 22};
    const int32_t tokens[2 * kB] = {};
    m.publish_stored_blocks(1, lo, 0, 2, tokens, false, 0);
    EXPECT_TRUE(drain_all(ring).empty());
}

TEST(BlockManagerKvEvents, AFreedBlockStaysStoredUntilItIsReused) {
    BlockManager m(2, kB, 8, true);
    KvEventRing ring(64, kB);
    m.set_kv_event_ring(&ring);
    store(m, 1, {31, 32});
    drain_all(ring);
    m.free_request(1);  // still cached and findable: not a removal
    EXPECT_TRUE(drain_all(ring).empty());

    // A new request takes both blocks: each loses its hash, one removed each.
    std::vector<int32_t> out(2);
    ASSERT_TRUE(m.allocate_slots(2, 0, 2 * kB, nullptr, nullptr, 0, out.data()).success);
    const auto seen = drain_all(ring);
    ASSERT_EQ(seen.size(), 2u);
    uint64_t sum = 0;
    for (const auto& s : seen) {
        EXPECT_EQ(s.kind, KvEventKind::kRemoved);
        sum += s.hash;
    }
    EXPECT_EQ(sum, 31u + 32u);
    EXPECT_EQ(m.kv_evictions(), 2u);
}

TEST(BlockManagerKvEvents, ABlockThatWasNeverAnnouncedIsNeverRemoved) {
    BlockManager m(1, kB, 8, true);
    KvEventRing ring(64, kB);
    m.set_kv_event_ring(&ring);
    // Registered but not announced: what the scheduler does for a request with a cache key.
    std::vector<int32_t> out(1);
    ASSERT_TRUE(m.allocate_slots(1, 0, kB, nullptr, nullptr, 0, out.data()).success);
    const uint64_t lo = 41, hi = 7;
    m.cache_full_blocks(1, &lo, &hi, 0, 1);
    m.free_request(1);
    ASSERT_TRUE(m.allocate_slots(2, 0, kB, nullptr, nullptr, 0, out.data()).success);  // evicts it
    EXPECT_EQ(m.kv_evictions(), 1u);
    EXPECT_TRUE(drain_all(ring).empty());
}

TEST(BlockManagerKvEvents, TwoBlocksWithOneHashGiveOneRemovedForTheLast) {
    BlockManager m(2, kB, 8, true);
    KvEventRing ring(64, kB);
    m.set_kv_event_ring(&ring);
    store(m, 1, {51});
    store(m, 2, {51});  // the same content in a second block
    drain_all(ring);
    m.free_request(1);
    m.free_request(2);
    std::vector<int32_t> out(1);
    ASSERT_TRUE(m.allocate_slots(3, 0, kB, nullptr, nullptr, 0, out.data()).success);
    EXPECT_TRUE(drain_all(ring).empty()) << "the hash is still served from the other block";
    ASSERT_TRUE(m.allocate_slots(4, 0, kB, nullptr, nullptr, 0, out.data()).success);
    const auto seen = drain_all(ring);
    ASSERT_EQ(seen.size(), 1u);
    EXPECT_EQ(seen[0].kind, KvEventKind::kRemoved);
    EXPECT_EQ(seen[0].hash, 51u);
}

TEST(BlockManagerKvEvents, ResetWritesOneClearedAndNoRemovedAfterIt) {
    BlockManager m(2, kB, 8, true);
    KvEventRing ring(64, kB);
    m.set_kv_event_ring(&ring);
    store(m, 1, {61, 62});
    m.free_request(1);
    drain_all(ring);
    m.reset_prefix_cache();
    auto seen = drain_all(ring);
    ASSERT_EQ(seen.size(), 1u);
    EXPECT_EQ(seen[0].kind, KvEventKind::kCleared);
    std::vector<int32_t> out(2);
    ASSERT_TRUE(m.allocate_slots(2, 0, 2 * kB, nullptr, nullptr, 0, out.data()).success);
    EXPECT_TRUE(drain_all(ring).empty());
}

}  // namespace

// A stored record carries the tag the caller passes; a removed record has none.
// The record did not grow: the tag sits in what was padding.
TEST(BlockManagerKvEvents, AStoredRecordCarriesTheSessionTag) {
    static_assert(sizeof(KvEventRecord) == 24, "the session tag must fit the record's padding");
    BlockManager m(2, kB, 8, true);
    KvEventRing ring(64, kB);
    m.set_kv_event_ring(&ring);
    std::vector<int32_t> out(2);
    ASSERT_TRUE(m.allocate_slots(1, 0, 2 * kB, nullptr, nullptr, 0, out.data()).success);
    const uint64_t lo[2] = {51, 52}, hi[2] = {7, 7};
    m.cache_full_blocks(1, lo, hi, 0, 2);
    const int32_t tokens[2 * kB] = {};
    m.publish_stored_blocks(1, lo, 0, 2, tokens, false, 0, /*session_tag=*/9);
    m.free_request(1);
    ASSERT_TRUE(m.allocate_slots(2, 0, kB, nullptr, nullptr, 0, out.data()).success);  // evicts one
    std::vector<std::pair<KvEventKind, uint32_t>> seen;
    ring.drain(64, [&](const KvEventRecord& r, const int32_t*) { seen.emplace_back(r.kind, r.session); });
    ASSERT_EQ(seen.size(), 3u);
    EXPECT_EQ(seen[0], std::make_pair(KvEventKind::kStored, 9u));
    EXPECT_EQ(seen[1], std::make_pair(KvEventKind::kStored, 9u));
    EXPECT_EQ(seen[2], std::make_pair(KvEventKind::kRemoved, 0u));
}

}  // namespace tnd
