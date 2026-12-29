#pragma once

// KvEventRing: the lossy ring between the engine and the KV event publisher.
//
// A router that sends a request to the copy that already holds its prefix
// (llm-d's precise prefix scorer, Dynamo's KV router) learns what each engine
// caches from three events: a block was stored, a block was removed, every
// block was cleared. The engine writes one fixed record per event here; a
// publisher thread (csrc/server/kv_events.h) drains the ring, encodes the
// records in vLLM's wire format and sends them. Nothing is encoded or sent on
// the thread that runs a step.
//
// Threads. One producer at a time and one consumer. Every producer holds the
// engine lock (EngineCore::engine_mu_): the driver thread inside a step, and an
// admin thread inside reset_prefix_cache. The lock orders them, so the ring
// needs no producer-side atomics beyond the published tail.
//
// A full ring drops the record and counts it. The ring never grows and a
// producer never waits. A drop leaves the reader's picture wrong in an unknown
// place, so the consumer reads dropped() and tells its subscribers to forget
// everything (csrc/server/kv_events.cpp).
//
// A stored record carries the block's token ids, because llm-d computes its own
// keys from the tokens and uses the engine's hash only as a name for a later
// removal. The tokens sit in a second array, block_size ids per slot, so a
// record stays fixed-size and a push allocates nothing.

#include <atomic>
#include <cstdint>
#include <cstring>
#include <vector>

namespace tnd {

enum class KvEventKind : uint8_t { kStored = 1, kRemoved = 2, kCleared = 3 };

struct KvEventRecord {
    uint64_t hash = 0;    // the low 64 bits of the block's 128-bit chain hash
    uint64_t parent = 0;  // the same of the block before it; read only when has_parent
    // The session tag of the request that stored the block, or 0 for none. The
    // engine only carries it: the server gives a tag its string
    // (KvSessionTable, csrc/server/kv_events.h). It sits in the record's padding.
    uint32_t session = 0;
    KvEventKind kind = KvEventKind::kCleared;
    uint8_t has_parent = 0;
};

class KvEventRing {
public:
    // `capacity` is rounded up to a power of two, at least 2. `block_size` is
    // the number of token ids a stored record carries.
    KvEventRing(size_t capacity, int32_t block_size)
        : block_size_(block_size > 0 ? block_size : 1) {
        size_t cap = 2;
        while (cap < capacity) cap <<= 1;
        mask_ = cap - 1;
        records_.resize(cap);
        tokens_.resize(cap * static_cast<size_t>(block_size_));
    }

    int32_t block_size() const { return block_size_; }
    size_t capacity() const { return mask_ + 1; }

    // Producer side. False when the ring was full and the record was dropped.
    bool push_stored(uint64_t hash, bool has_parent, uint64_t parent, const int32_t* tokens,
                     uint32_t session = 0) {
        return push(KvEventKind::kStored, hash, has_parent, parent, tokens, session);
    }
    bool push_removed(uint64_t hash) {
        return push(KvEventKind::kRemoved, hash, false, 0, nullptr, 0);
    }
    bool push_cleared() { return push(KvEventKind::kCleared, 0, false, 0, nullptr, 0); }

    // Consumer side. Calls fn(record, tokens) for each waiting record, oldest
    // first, at most `max` of them; `tokens` points at block_size() ids for a
    // stored record and is null otherwise. Returns the number delivered.
    template <typename Fn>
    size_t drain(size_t max, Fn&& fn) {
        const uint64_t tail = tail_.load(std::memory_order_acquire);
        uint64_t head = head_.load(std::memory_order_relaxed);
        size_t n = 0;
        for (; head != tail && n < max; ++head, ++n) {
            const size_t slot = static_cast<size_t>(head) & mask_;
            const KvEventRecord& r = records_[slot];
            fn(r, r.kind == KvEventKind::kStored
                      ? tokens_.data() + slot * static_cast<size_t>(block_size_)
                      : nullptr);
        }
        head_.store(head, std::memory_order_release);
        return n;
    }

    // Records dropped because the ring was full, since construction.
    uint64_t dropped() const { return dropped_.load(std::memory_order_relaxed); }
    // Records pushed and kept, since construction.
    uint64_t pushed() const { return tail_.load(std::memory_order_relaxed); }

private:
    bool push(KvEventKind kind, uint64_t hash, bool has_parent, uint64_t parent,
              const int32_t* tokens, uint32_t session) {
        const uint64_t tail = tail_.load(std::memory_order_relaxed);
        if (tail - head_.load(std::memory_order_acquire) > mask_) {
            dropped_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        const size_t slot = static_cast<size_t>(tail) & mask_;
        KvEventRecord& r = records_[slot];
        r.hash = hash;
        r.parent = parent;
        r.session = session;
        r.kind = kind;
        r.has_parent = has_parent ? 1 : 0;
        if (tokens != nullptr)
            std::memcpy(tokens_.data() + slot * static_cast<size_t>(block_size_), tokens,
                        static_cast<size_t>(block_size_) * sizeof(int32_t));
        tail_.store(tail + 1, std::memory_order_release);
        return true;
    }

    int32_t block_size_;
    size_t mask_ = 0;
    std::vector<KvEventRecord> records_;
    std::vector<int32_t> tokens_;
    std::atomic<uint64_t> head_{0};  // next record the consumer reads
    std::atomic<uint64_t> tail_{0};  // next slot the producer writes
    std::atomic<uint64_t> dropped_{0};
};

}  // namespace tnd
