#pragma once

#include "gguf_model.h"
#include "platform_io.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace usuzumi {

struct CacheStats {
    uint64_t total_lookups   = 0;
    uint64_t tier1_vram_hits = 0;
    uint64_t tier2_ram_hits  = 0;
    uint64_t tier3_nvme_hits = 0;
    uint64_t prefetch_queued = 0;
    uint64_t prefetch_useful = 0;
    uint64_t skipped_ced     = 0;
    uint64_t evictions_vram  = 0;
    uint64_t nvme_bytes_read = 0;
    double   vram_hit_pct() const { return total_lookups ? 100.0 * tier1_vram_hits / total_lookups : 0.0; }
    double   ram_plus_vram_pct() const { return total_lookups ? 100.0 * (tier1_vram_hits + tier2_ram_hits) / total_lookups : 0.0; }
};

struct ExpertSliceDevicePtrs {
    void * gate_up = nullptr;
    void * down    = nullptr;
};

// Portable 2-Bucket Variable-Size 3-Tier Asynchronous MoE Expert Cache (Linux/macOS/Windows, CUDA/CPU/Vulkan/Metal):
//   - Bucket 0 (Compact): fits ~95% of layers without tail waste (+30-38% more experts in the same MiB!)
//   - Bucket 1 (Large):   fits wider-quant outlier layers (e.g. blk.16 IQ3_XXS+IQ4_NL)
//   - Tier 1: Hot Pool (CUDA VRAM, or zero-copy fixed RAM pool in CPU mode!) with Core-12L 3x LFU + 8-slot scratch
//   - Tier 2: Fixed Pinned RAM Warm Pool (CUDA DMA) — skipped (zero-copy) in CPU mode
//   - Tier 3: Multi-threaded Async NVMe pread/OVERLAPPED Pool + optional drop_os_pagecache
class ThreeTierExpertCache {
public:
    ThreeTierExpertCache() = default;
    ~ThreeTierExpertCache();

    ThreeTierExpertCache(const ThreeTierExpertCache &) = delete;
    ThreeTierExpertCache & operator=(const ThreeTierExpertCache &) = delete;

    bool init(const InklingModel * model,
              bool use_cuda,
              int32_t tier1_mib,
              int32_t tier2_ram_mib,
              int32_t io_threads = 4,
              bool drop_os_pagecache = false);

    // Non-blocking hint: asynchronously prefetch (phys_layer, expert_id)
    void prefetch_async(int32_t phys_layer, int32_t expert_id);

    // Quick check whether (phys_layer, expert_id) is already resident in Tier-1 (for hit-first prefill ordering)
    bool is_in_tier1(int32_t phys_layer, int32_t expert_id);

    // Resolve k_exec experts onto target device pointers (VRAM in CUDA mode, aligned RAM in CPU mode).
    // Sentinel expert_id < 0 is skipped with ZERO disk I/O, ZERO DMA, and ZERO eviction!
    // When allow_evict_promote == false (Prefill), hits use Tier-1 zero-copy while misses use scratch
    // without evicting hot Decode experts from Tier-1 (eliminates Prefill Cold-Start Cache Pollution!).
    void resolve_experts(int32_t phys_layer,
                         const int32_t * expert_ids,
                         int32_t k_exec,
                         void * cuda_stream,
                         ExpertSliceDevicePtrs * out_ptrs,
                         bool allow_evict_promote = true);

    // Hybrid GPU+CPU miss execution (Strata-style zero-eviction host compute for cold experts on 4-8 GB GPUs!):
    // Resolves Tier-1 VRAM hits into `out_gpu_ptrs`, and Tier-1 misses into HOST RAM pointers `out_cpu_ptrs`
    // (promoting only when freq >= 2 or free slots exist, eliminating PCIe 2.5 MiB DMA & VRAM thrashing on 1-hit cold misses!).
    void resolve_experts_hybrid(int32_t phys_layer,
                                const int32_t * expert_ids,
                                int32_t k_exec,
                                ExpertSliceDevicePtrs * out_gpu_ptrs,
                                ExpertSliceDevicePtrs * out_cpu_ptrs);

    void reset_stats();
    const CacheStats & stats() const { return stats_; }
    void print_stats() const;

    int32_t total_tier1_slots() const { return buckets_[0].n_t1 + buckets_[1].n_t1; }
    int32_t total_tier2_slots() const { return buckets_[0].n_t2 + buckets_[1].n_t2; }

private:
    static constexpr int32_t N_SCRATCH_SLOTS = 8;

    static inline uint64_t make_key(int32_t phys_layer, int32_t expert_id) {
        return ((uint64_t)(uint32_t)phys_layer << 32) | (uint32_t)expert_id;
    }

    struct SlotMeta {
        uint64_t key      = UINT64_MAX;
        uint64_t last_use = 0;
        uint32_t score    = 0;
        uint32_t pin_cnt  = 0;
        bool     valid    = false;
    };

    struct Bucket {
        size_t down_offset = 0;
        size_t slot_stride = 0;

        // Tier 1 (VRAM in CUDA mode; primary fixed RAM Hot Pool in CPU mode!)
        int32_t   n_t1     = 0;
        uint8_t * t1_pool  = nullptr;
        std::vector<SlotMeta> t1_meta;
        std::unordered_map<uint64_t, int32_t> t1_map;

        // Tier 2 (Pinned RAM Warm Pool in CUDA mode; unused/0 in CPU mode for zero-copy!)
        int32_t   n_t2     = 0;
        uint8_t * t2_pool  = nullptr;
        bool      t2_cuda_pinned = false;
        std::vector<SlotMeta> t2_meta;
        std::unordered_map<uint64_t, int32_t> t2_map;
    };

    const InklingModel * model_ = nullptr;
    bool use_cuda_ = false;
    bool drop_os_pagecache_ = false;

    int32_t n_buckets_ = 1;
    std::vector<int32_t> layer_bucket_; // [n_phys] -> 0 (Compact) or 1 (Large)
    Bucket buckets_[2];

    // Shared anti-thrashing scratch slots (sized to max bucket stride)
    size_t    scratch_down_offset_ = 0;
    size_t    scratch_stride_      = 0;
    uint8_t * t1_scratch_          = nullptr;

    std::unordered_map<uint64_t, uint32_t> global_freq_;
    uint64_t tick_ = 0;

    // Tier 3: Async NVMe worker pool
    std::mutex io_mu_;
    std::condition_variable io_cv_;
    std::condition_variable io_done_cv_;
    std::deque<uint64_t> prefetch_q_;
    std::unordered_set<uint64_t> inflight_;
    std::vector<std::thread> workers_;
    std::atomic<bool> stop_workers_{false};

    CacheStats stats_;

    bool read_expert_from_disk(int32_t phys_layer, int32_t expert_id, uint8_t * dst_slot, size_t down_off);
    int32_t alloc_slot_locked(std::vector<SlotMeta> & meta, std::unordered_map<uint64_t, int32_t> & mp,
                              bool count_vram_evict);
    void worker_loop();
};

} // namespace usuzumi
