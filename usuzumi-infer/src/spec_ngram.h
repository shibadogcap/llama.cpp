#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace usuzumi {

// Zero-training, zero-extra-memory Prompt Lookup / N-gram Speculative Drafter (PLD).
// Searches the existing token context (prompt + generated tokens so far) for the most recent
// occurrence of the trailing N-gram (n = 5 -> 4 -> 3) and proposes exactly `draft_k` tokens.
// Using exact length `draft_k` keeps the verification graph shape fixed (0 graph rebuilds!)
// and min_n = 3 prevents false triggers during open-ended thinking (0% slowdown on non-repetitive text!).
class NgramDrafter {
public:
    static std::vector<int32_t> draft(const std::vector<int32_t> & ctx, int32_t draft_k = 4, int32_t min_n = 3) {
        std::vector<int32_t> out;
        const int32_t len = (int32_t) ctx.size();
        if (draft_k <= 0 || len < min_n + draft_k) return out;

        const int32_t max_n = std::min<int32_t>(5, len - 1);
        for (int32_t n = max_n; n >= min_n; --n) {
            const int32_t tail_start = len - n;
            const int32_t scan_limit = std::max<int32_t>(0, tail_start - 16384);
            // Require at least `draft_k` tokens available after the match so verification batch size stays constant!
            const int32_t start_pos = std::min<int32_t>(tail_start - 1, len - n - draft_k);
            for (int32_t pos = start_pos; pos >= scan_limit; --pos) {
                bool match = true;
                for (int32_t j = 0; j < n; ++j) {
                    if (ctx[(size_t)(pos + j)] != ctx[(size_t)(tail_start + j)]) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    const int32_t src_start = pos + n;
                    out.reserve((size_t) draft_k);
                    for (int32_t k = 0; k < draft_k; ++k) {
                        out.push_back(ctx[(size_t)(src_start + k)]);
                    }
                    return out;
                }
            }
        }
        return out;
    }
};

} // namespace usuzumi
