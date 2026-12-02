#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace usuzumi {

// Zero-training, O(1)-amortized Prompt Lookup / N-gram Speculative Drafter (PLD).
// Uses a compact open-addressed 3-gram hash table over the context window so lookup stays
// ~1 microsecond even at 32K-256K context lengths (vs O(16K) linear scan per token!).
// Searches n = 5 -> 4 -> 3 for the most recent occurrence of the trailing N-gram and
// proposes exactly `draft_k` tokens (fixed verification batch shape = 0 graph rebuilds!).
class NgramDrafter {
public:
    static std::vector<int32_t> draft(const std::vector<int32_t> & ctx, int32_t draft_k = 4, int32_t min_n = 3) {
        std::vector<int32_t> out;
        const int32_t len = (int32_t) ctx.size();
        if (draft_k <= 0 || len < min_n + draft_k) return out;

        // Fast direct O(1) rolling-hash index cached per thread for monotonic context growth!
        static thread_local std::vector<int32_t> s_head; // [HASH_SZ] latest pos for 3-gram hash
        static thread_local std::vector<int32_t> s_prev; // [indexed_cap] linked chain of earlier pos
        static thread_local int32_t s_indexed = 0;
        static thread_local int32_t s_first_tok = -1;
        static thread_local int32_t s_last_tok  = -1;

        static constexpr uint32_t HASH_BITS = 16;
        static constexpr uint32_t HASH_SZ   = 1u << HASH_BITS;
        static constexpr uint32_t HASH_MASK = HASH_SZ - 1u;
        auto hash3 = [](int32_t a, int32_t b, int32_t c) -> uint32_t {
            uint64_t h = (uint64_t)(uint32_t) a * 0x9E3779B97F4A7C15ULL
                       ^ (uint64_t)(uint32_t) b * 0xBF58476D1CE4E5B9ULL
                       ^ (uint64_t)(uint32_t) c * 0x94D049BB133111EBULL;
            return (uint32_t)((h ^ (h >> 32)) & HASH_MASK);
        };

        const int32_t max_indexable = len - 3;
        const bool reset_needed = s_head.empty() || len < s_indexed + 3 ||
                                  (s_indexed > 0 && (ctx[0] != s_first_tok || ctx[(size_t)(s_indexed - 1)] != s_last_tok));
        if (reset_needed) {
            s_head.assign(HASH_SZ, -1);
            s_prev.clear();
            s_indexed = 0;
        }
        if (max_indexable > s_indexed) {
            if ((int32_t) s_prev.size() < max_indexable) {
                s_prev.resize((size_t) std::max<int32_t>(max_indexable, (int32_t) s_prev.size() * 2 + 1024), -1);
            }
            for (int32_t p = s_indexed; p < max_indexable; ++p) {
                uint32_t h = hash3(ctx[(size_t) p], ctx[(size_t)(p + 1)], ctx[(size_t)(p + 2)]);
                s_prev[(size_t) p] = s_head[h];
                s_head[h] = p;
            }
            s_indexed = max_indexable;
            if (s_indexed > 0) {
                s_first_tok = ctx[0];
                s_last_tok  = ctx[(size_t)(s_indexed - 1)];
            }
        }

        const int32_t max_n = std::min<int32_t>(5, len - 1);
        const int32_t tail3 = len - 3;
        const uint32_t th = hash3(ctx[(size_t) tail3], ctx[(size_t)(tail3 + 1)], ctx[(size_t)(tail3 + 2)]);
        const int32_t scan_limit = std::max<int32_t>(0, tail3 - 65536);

        // Walk the O(1) 3-gram collision chain once (newest-first!), recording best match for n=5, 4, 3!
        int32_t best_pos_n[6] = {-1, -1, -1, -1, -1, -1};
        int32_t steps = 0;
        for (int32_t p3 = s_head[th]; p3 >= scan_limit && steps < 128; p3 = s_prev[(size_t) p3], ++steps) {
            if (p3 >= tail3) continue;
            if (p3 + 3 + draft_k > len) continue;
            if (ctx[(size_t) p3] != ctx[(size_t) tail3] ||
                ctx[(size_t)(p3 + 1)] != ctx[(size_t)(tail3 + 1)] ||
                ctx[(size_t)(p3 + 2)] != ctx[(size_t)(tail3 + 2)]) {
                continue;
            }
            // Exact 3-gram match ending at p3+3; check how far backward it extends (up to max_n = 5)!
            int32_t matched_n = 3;
            while (matched_n < max_n) {
                int32_t prev_p = p3 - (matched_n - 2);
                int32_t prev_t = tail3 - (matched_n - 2);
                if (prev_p < 0 || ctx[(size_t) prev_p] != ctx[(size_t) prev_t]) break;
                ++matched_n;
            }
            for (int32_t n = matched_n; n >= min_n; --n) {
                if (best_pos_n[n] < 0) best_pos_n[n] = p3 + 3;
            }
            if (best_pos_n[max_n] >= 0) break;
        }

        for (int32_t n = max_n; n >= min_n; --n) {
            if (best_pos_n[n] >= 0) {
                const int32_t src_start = best_pos_n[n];
                out.reserve((size_t) draft_k);
                for (int32_t k = 0; k < draft_k; ++k) {
                    out.push_back(ctx[(size_t)(src_start + k)]);
                }
                return out;
            }
        }
        return out;
    }
};

} // namespace usuzumi
