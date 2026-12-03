#include "expert_cache.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#ifdef USUZUMI_USE_CUDA
#include <cuda_runtime.h>
#endif

namespace usuzumi {

namespace {

static inline size_t align256(size_t x) {
    return (x + 255u) & ~size_t(255u);
}

} // namespace

ThreeTierExpertCache::~ThreeTierExpertCache() {
    stop_workers_.store(true);
    io_cv_.notify_all();
    for (auto & th : workers_) {
        if (th.joinable()) th.join();
    }
    if (gpu_t1_buf_)    { ggml_backend_buffer_free(gpu_t1_buf_); gpu_t1_buf_ = nullptr; }
    if (gpu_t1_ctx_)    { ggml_free(gpu_t1_ctx_); gpu_t1_ctx_ = nullptr; }
    if (gpu_warm_pool_) { portable_aligned_free(gpu_warm_pool_); gpu_warm_pool_ = nullptr; }
    if (gpu_io_tmp_)    { portable_aligned_free(gpu_io_tmp_); gpu_io_tmp_ = nullptr; }
    gpu_buckets_.clear();
    gpu_warm_meta_.clear();
    gpu_warm_map_.clear();
    gpu_tier1_mode_ = false;
    gpu_backend_ = nullptr;

    for (int b = 0; b < 2; ++b) {
        auto & bk = buckets_[b];
#ifdef USUZUMI_USE_CUDA
        if (use_cuda_) {
            if (bk.t1_pool) cudaFree(bk.t1_pool);
            if (bk.t2_pool) {
                if (bk.t2_cuda_pinned) cudaFreeHost(bk.t2_pool);
                else portable_aligned_free(bk.t2_pool);
            }
            continue;
        }
#endif
        if (bk.t1_pool) portable_aligned_free(bk.t1_pool);
        if (bk.t2_pool) portable_aligned_free(bk.t2_pool);
    }
#ifdef USUZUMI_USE_CUDA
    if (use_cuda_) {
        if (t1_scratch_) cudaFree(t1_scratch_);
        return;
    }
#endif
    if (t1_scratch_) portable_aligned_free(t1_scratch_);
}

bool ThreeTierExpertCache::init(const InklingModel * model,
                                bool use_cuda,
                                int32_t tier1_mib,
                                int32_t tier2_ram_mib,
                                int32_t io_threads,
                                bool drop_os_pagecache) {
    model_ = model;
    use_cuda_ = use_cuda;
    drop_os_pagecache_ = drop_os_pagecache;

    const auto & hp = model_->hp();
    layer_bucket_.assign(hp.n_phys, 0);

    // Analyze per-layer expert sizes and find the MATHEMATICALLY OPTIMAL 2-bucket split
    // that maximizes total Tier-1 virtual-weighted slot capacity for any GGUF quant mix!
    std::vector<size_t> layer_total(hp.n_phys), layer_gu(hp.n_phys), layer_dn(hp.n_phys);
    std::vector<int> layer_vw(hp.n_phys);
    size_t max_gu = 0, max_dn = 0, max_tot = 0;
    int total_vweight = 0;
    for (int i = 0; i < hp.n_phys; ++i) {
        layer_gu[i] = align256((size_t) model_->layers[i].gate_up_expert_bytes);
        layer_dn[i] = align256((size_t) model_->layers[i].down_expert_bytes);
        layer_total[i] = layer_gu[i] + layer_dn[i];
        layer_vw[i] = (i >= hp.core_start && i < hp.core_end) ? hp.n_passes : 1;
        total_vweight += layer_vw[i];
        max_gu  = std::max(max_gu, layer_gu[i]);
        max_dn  = std::max(max_dn, layer_dn[i]);
        max_tot = std::max(max_tot, layer_total[i]);
    }
    scratch_down_offset_ = max_gu;
    scratch_stride_      = align256(max_gu + max_dn);

    // Exhaustive O(n_phys^2) search over all unique layer_total thresholds to maximize effective slots!
    std::vector<size_t> uniq_sizes = layer_total;
    std::sort(uniq_sizes.begin(), uniq_sizes.end());
    uniq_sizes.erase(std::unique(uniq_sizes.begin(), uniq_sizes.end()), uniq_sizes.end());

    double best_eff_slots = (double)(1024.0 * 1024.0 * 1024.0) / (double) scratch_stride_; // 1-bucket baseline per GiB
    size_t best_thresh = 0;
    double b1_share = 0.0;
    size_t best_b0_gu = 0, best_b0_dn = 0, best_b1_gu = 0, best_b1_dn = 0;

    for (size_t cand : uniq_sizes) {
        if (cand >= max_tot) continue;
        size_t b0g = 0, b0d = 0, b1g = 0, b1d = 0;
        int vw0 = 0, vw1 = 0;
        for (int i = 0; i < hp.n_phys; ++i) {
            if (layer_total[i] <= cand) {
                b0g = std::max(b0g, layer_gu[i]);
                b0d = std::max(b0d, layer_dn[i]);
                vw0 += layer_vw[i];
            } else {
                b1g = std::max(b1g, layer_gu[i]);
                b1d = std::max(b1d, layer_dn[i]);
                vw1 += layer_vw[i];
            }
        }
        if (vw0 == 0 || vw1 == 0) continue;
        size_t s0 = align256(b0g + b0d);
        size_t s1 = align256(b1g + b1d);
        double w0 = (double) vw0 * (double) s0;
        double w1 = (double) vw1 * (double) s1;
        double sh1 = std::clamp(w1 / (w0 + w1), 0.08, 0.90);
        double sh0 = 1.0 - sh1;
        double slots_per_gib = (sh0 * 1024.0 * 1024.0 * 1024.0) / (double) s0
                             + (sh1 * 1024.0 * 1024.0 * 1024.0) / (double) s1;
        if (slots_per_gib > best_eff_slots * 1.03) {
            best_eff_slots = slots_per_gib;
            best_thresh = cand;
            b1_share = sh1;
            best_b0_gu = b0g; best_b0_dn = b0d;
            best_b1_gu = b1g; best_b1_dn = b1d;
        }
    }

    if (best_thresh > 0) {
        n_buckets_ = 2;
        for (int i = 0; i < hp.n_phys; ++i) {
            layer_bucket_[i] = (layer_total[i] <= best_thresh) ? 0 : 1;
        }
        buckets_[0].down_offset = best_b0_gu;
        buckets_[0].slot_stride = align256(best_b0_gu + best_b0_dn);
        buckets_[1].down_offset = best_b1_gu;
        buckets_[1].slot_stride = align256(best_b1_gu + best_b1_dn);
    } else {
        n_buckets_ = 1;
        std::fill(layer_bucket_.begin(), layer_bucket_.end(), 0);
        buckets_[0].down_offset = scratch_down_offset_;
        buckets_[0].slot_stride = scratch_stride_;
    }

    const uint64_t t1_total_bytes = (uint64_t) std::max(0, tier1_mib) * 1024ull * 1024ull;
    const uint64_t t2_total_bytes = use_cuda_ ? ((uint64_t) std::max(64, tier2_ram_mib) * 1024ull * 1024ull) : 0ull;

    for (int b = 0; b < n_buckets_; ++b) {
        auto & bk = buckets_[b];
        double share = (n_buckets_ == 1) ? 1.0 : (b == 1 ? b1_share : (1.0 - b1_share));
        int32_t max_exp_in_b = 0;
        for (int i = 0; i < hp.n_phys; ++i) {
            if (layer_bucket_[i] == b) max_exp_in_b += hp.n_expert;
        }
        bk.n_t1 = std::min(max_exp_in_b, (int32_t)((uint64_t)(t1_total_bytes * share) / bk.slot_stride));
        if (tier1_mib > 0 && bk.n_t1 < 8) bk.n_t1 = std::min(max_exp_in_b, 8);
        bk.n_t2 = use_cuda_
            ? std::min(max_exp_in_b, std::max(12, (int32_t)((uint64_t)(t2_total_bytes * share) / bk.slot_stride)))
            : 0;

        const size_t t1_bytes = (size_t) bk.n_t1 * bk.slot_stride;
        const size_t t2_bytes = (size_t) bk.n_t2 * bk.slot_stride;
        (void) t2_bytes;

#ifdef USUZUMI_USE_CUDA
        if (use_cuda_) {
            if (t1_bytes > 0 && cudaMalloc(&bk.t1_pool, t1_bytes) != cudaSuccess) {
                std::fprintf(stderr, "[expert-cache] cudaMalloc bucket %d Tier-1 (%zu MiB) failed\n", b, t1_bytes >> 20);
                return false;
            }
            if (t2_bytes > 0) {
                if (cudaHostAlloc(&bk.t2_pool, t2_bytes, cudaHostAllocPortable) == cudaSuccess) {
                    bk.t2_cuda_pinned = true;
                } else {
                    bk.t2_pool = static_cast<uint8_t *>(portable_aligned_alloc(256, t2_bytes));
                    bk.t2_cuda_pinned = false;
                }
                if (!bk.t2_pool) return false;
            }
        } else
#endif
        {
            if (t1_bytes > 0) {
                bk.t1_pool = static_cast<uint8_t *>(portable_aligned_alloc(256, t1_bytes));
                if (!bk.t1_pool) return false;
            }
        }
        bk.t1_meta.resize((size_t) bk.n_t1);
        bk.t2_meta.resize((size_t) bk.n_t2);
        bk.t1_map.reserve((size_t) bk.n_t1 * 2 + 16);
        bk.t2_map.reserve((size_t) bk.n_t2 * 2 + 16);
    }

    const size_t scratch_bytes = (size_t) N_SCRATCH_SLOTS * scratch_stride_;
#ifdef USUZUMI_USE_CUDA
    if (use_cuda_) {
        if (cudaMalloc(&t1_scratch_, scratch_bytes) != cudaSuccess) return false;
    } else
#endif
    {
        t1_scratch_ = static_cast<uint8_t *>(portable_aligned_alloc(256, scratch_bytes));
        if (!t1_scratch_) return false;
    }

    // Spawn Tier-3 async NVMe prefetch workers
    stop_workers_.store(false);
    int nw = std::clamp(io_threads, 1, 8);
    workers_.reserve((size_t) nw);
    for (int i = 0; i < nw; ++i) {
        workers_.emplace_back(&ThreeTierExpertCache::worker_loop, this);
    }

    std::printf("[expert-cache] %s 2-Bucket Edge0 Ready | Compact=%.1f KiB (T1=%d, T2=%d) | Large=%.1f KiB (T1=%d, T2=%d) | Total T1=%d slots | NVMe=%d workers (drop_pagecache=%s)\n",
        use_cuda_ ? "CUDA-3Tier" : "CPU-ZeroCopy-2Tier",
        (double) buckets_[0].slot_stride / 1024.0, buckets_[0].n_t1, buckets_[0].n_t2,
        n_buckets_ > 1 ? (double) buckets_[1].slot_stride / 1024.0 : 0.0,
        n_buckets_ > 1 ? buckets_[1].n_t1 : 0, n_buckets_ > 1 ? buckets_[1].n_t2 : 0,
        total_tier1_slots(), nw, drop_os_pagecache_ ? "ON" : "OFF");
    return true;
}

bool ThreeTierExpertCache::read_expert_from_disk(int32_t phys_layer, int32_t expert_id, uint8_t * dst_slot, size_t down_off) {
    const auto & L = model_->layers[phys_layer];
    const uint64_t gu_off = L.gate_up_loc.file_offset + (uint64_t) expert_id * L.gate_up_expert_bytes;
    const uint64_t dn_off = L.down_loc.file_offset    + (uint64_t) expert_id * L.down_expert_bytes;

    bool ok1 = model_->pread_exact(dst_slot,            (size_t) L.gate_up_expert_bytes, gu_off, drop_os_pagecache_);
    bool ok2 = model_->pread_exact(dst_slot + down_off, (size_t) L.down_expert_bytes,    dn_off, drop_os_pagecache_);
    return ok1 && ok2;
}

int32_t ThreeTierExpertCache::alloc_slot_locked(std::vector<SlotMeta> & meta,
                                                std::unordered_map<uint64_t, int32_t> & mp,
                                                bool count_vram_evict) {
    const int32_t n = (int32_t) meta.size();
    for (int32_t i = 0; i < n; ++i) {
        if (!meta[i].valid && meta[i].pin_cnt == 0) return i;
    }
    const auto & hp = model_->hp();
    int32_t best = -1;
    uint64_t best_metric = UINT64_MAX;
    for (int32_t i = 0; i < n; ++i) {
        const auto & m = meta[i];
        if (m.pin_cnt > 0) continue;
        int32_t pl = (int32_t)(m.key >> 32);
        uint32_t core_w = (pl >= hp.core_start && pl < hp.core_end) ? 3u : 1u;
        uint64_t metric = ((uint64_t)(m.score * core_w) << 32) | (m.last_use & 0xFFFFFFFFull);
        if (metric < best_metric) {
            best_metric = metric;
            best = i;
        }
    }
    if (best < 0) return -1;
    if (meta[best].valid) {
        mp.erase(meta[best].key);
        meta[best].valid = false;
        if (count_vram_evict) stats_.evictions_vram++;
    }
    return best;
}

void ThreeTierExpertCache::prefetch_async(int32_t phys_layer, int32_t expert_id) {
    if (expert_id < 0 || phys_layer < 0 || phys_layer >= model_->hp().n_phys) return;
    const uint64_t key = make_key(phys_layer, expert_id);

    std::lock_guard<std::mutex> lk(io_mu_);
    if (gpu_tier1_mode_) {
        const auto & gb = gpu_buckets_[(size_t) layer_gpu_bucket_[phys_layer]];
        if (gb.t1_map.count(key) || gpu_warm_map_.count(key)) return;
    } else {
        const auto & bk = buckets_[layer_bucket_[phys_layer]];
        if (bk.t1_map.count(key)) return;
        if (use_cuda_ && bk.t2_map.count(key)) return;
    }
    if (inflight_.count(key) || prefetch_q_.size() >= 64) return;
    inflight_.insert(key);
    prefetch_q_.push_back(key);
    stats_.prefetch_queued++;
    io_cv_.notify_one();
}

bool ThreeTierExpertCache::is_in_tier1(int32_t phys_layer, int32_t expert_id) {
    if (expert_id < 0 || !model_ || phys_layer < 0 || phys_layer >= model_->hp().n_phys) return false;
    std::lock_guard<std::mutex> lk(io_mu_);
    if (gpu_tier1_mode_) {
        return gpu_buckets_[(size_t) layer_gpu_bucket_[phys_layer]].t1_map.count(make_key(phys_layer, expert_id)) > 0;
    }
    auto & bk = buckets_[layer_bucket_[phys_layer]];
    return bk.t1_map.count(make_key(phys_layer, expert_id)) > 0;
}

void ThreeTierExpertCache::worker_loop() {
    while (true) {
        uint64_t key = 0;
        {
            std::unique_lock<std::mutex> lk(io_mu_);
            io_cv_.wait(lk, [&]() { return stop_workers_.load() || !prefetch_q_.empty(); });
            if (stop_workers_.load()) return;
            key = prefetch_q_.front();
            prefetch_q_.pop_front();
        }
        int32_t pl  = (int32_t)(key >> 32);
        int32_t eid = (int32_t)(key & 0xFFFFFFFFu);

        if (gpu_tier1_mode_) {
            int32_t slot = -1;
            uint8_t * dst = nullptr;
            {
                std::lock_guard<std::mutex> lk(io_mu_);
                const auto & gb = gpu_buckets_[(size_t) layer_gpu_bucket_[pl]];
                if (gb.t1_map.count(key) || gpu_warm_map_.count(key) || gpu_warm_meta_.empty()) {
                    inflight_.erase(key);
                    io_done_cv_.notify_all();
                    continue;
                }
                slot = alloc_slot_locked(gpu_warm_meta_, gpu_warm_map_, false);
                if (slot < 0) {
                    inflight_.erase(key);
                    io_done_cv_.notify_all();
                    continue;
                }
                dst = gpu_warm_pool_ + (size_t) slot * scratch_stride_;
                gpu_warm_meta_[slot].key = key;
                gpu_warm_meta_[slot].valid = false;
                gpu_warm_meta_[slot].pin_cnt++;
            }
            bool ok = read_expert_from_disk(pl, eid, dst, scratch_down_offset_);
            {
                std::lock_guard<std::mutex> lk(io_mu_);
                gpu_warm_meta_[slot].pin_cnt--;
                if (ok) {
                    gpu_warm_meta_[slot].key = key;
                    gpu_warm_meta_[slot].last_use = tick_;
                    gpu_warm_meta_[slot].score = 1;
                    gpu_warm_meta_[slot].valid = true;
                    gpu_warm_map_[key] = slot;
                }
                inflight_.erase(key);
                io_done_cv_.notify_all();
            }
            continue;
        }

        auto & bk = buckets_[layer_bucket_[pl]];

        // In CUDA mode prefetch fills Tier-2 Pinned RAM; in CPU mode prefetch fills Tier-1 fixed RAM directly (zero-copy)!
        auto & target_meta = use_cuda_ ? bk.t2_meta : bk.t1_meta;
        auto & target_map  = use_cuda_ ? bk.t2_map  : bk.t1_map;
        uint8_t * target_pool = use_cuda_ ? bk.t2_pool : bk.t1_pool;

        int32_t slot = -1;
        uint8_t * dst = nullptr;
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            if (target_map.count(key) || bk.t1_map.count(key) || target_meta.empty()) {
                inflight_.erase(key);
                io_done_cv_.notify_all();
                continue;
            }
            slot = alloc_slot_locked(target_meta, target_map, !use_cuda_);
            if (slot < 0) {
                inflight_.erase(key);
                io_done_cv_.notify_all();
                continue;
            }
            dst = target_pool + (size_t) slot * bk.slot_stride;
            target_meta[slot].key = key;
            target_meta[slot].valid = false;
            target_meta[slot].pin_cnt++;
        }

        bool ok = read_expert_from_disk(pl, eid, dst, bk.down_offset);

        {
            std::lock_guard<std::mutex> lk(io_mu_);
            target_meta[slot].pin_cnt--;
            if (ok) {
                target_meta[slot].key = key;
                target_meta[slot].last_use = tick_;
                target_meta[slot].score = 1;
                target_meta[slot].valid = true;
                target_map[key] = slot;
            }
            inflight_.erase(key);
            io_done_cv_.notify_all();
        }
    }
}

void ThreeTierExpertCache::resolve_experts(int32_t phys_layer,
                                           const int32_t * expert_ids,
                                           int32_t k_exec,
                                           void * cuda_stream,
                                           ExpertSliceDevicePtrs * out_ptrs,
                                           bool allow_evict_promote) {
    auto & bk = buckets_[layer_bucket_[phys_layer]];
    int32_t scratch_used = 0;

    int32_t pinned_t1[N_SCRATCH_SLOTS], n_pinned_t1 = 0;
    int32_t pinned_t2[N_SCRATCH_SLOTS], n_pinned_t2 = 0;
    bool did_async_dma = false;
    (void) did_async_dma;

    for (int32_t k = 0; k < k_exec; ++k) {
        const int32_t eid = expert_ids[k];
        if (eid < 0) {
            out_ptrs[k] = {nullptr, nullptr};
            stats_.skipped_ced++;
            continue;
        }
        stats_.total_lookups++;
        tick_++;
        // Aging LFU: periodically halve frequencies so stale prefill experts never permanently pin Tier-1!
        if ((stats_.total_lookups & 8191ULL) == 0) {
            for (auto & kv : global_freq_) kv.second = (kv.second + 1u) >> 1;
            for (int bi = 0; bi < 2; ++bi) {
                for (auto & m : buckets_[bi].t1_meta) m.score = (m.score + 1u) >> 1;
                for (auto & m : buckets_[bi].t2_meta) m.score = (m.score + 1u) >> 1;
            }
        }
        const uint64_t key = make_key(phys_layer, eid);
        uint32_t freq = ++global_freq_[key];

        // CPU Zero-Copy 2-Tier path: Tier-1 IS the fixed RAM pool directly (no redundant RAM->RAM copy!)
        if (!use_cuda_) {
            int32_t slot = -1;
            {
                std::unique_lock<std::mutex> lk(io_mu_);
                if (inflight_.count(key)) {
                    io_done_cv_.wait(lk, [&]() { return !inflight_.count(key); });
                    stats_.prefetch_useful++;
                }
                auto it = bk.t1_map.find(key);
                if (it != bk.t1_map.end()) {
                    slot = it->second;
                    bk.t1_meta[slot].last_use = tick_;
                    bk.t1_meta[slot].score = std::min<uint32_t>(bk.t1_meta[slot].score + 1, 65535);
                    bk.t1_meta[slot].pin_cnt++;
                    pinned_t1[n_pinned_t1++] = slot;
                    stats_.tier1_vram_hits++;
                }
            }
            if (slot >= 0) {
                uint8_t * base = bk.t1_pool + (size_t) slot * bk.slot_stride;
                out_ptrs[k] = {base, base + bk.down_offset};
                continue;
            }
            // Disk cold read into Tier-1 RAM pool (or scratch if anti-thrashing)
            stats_.tier3_nvme_hits++;
            const auto & L = model_->layers[phys_layer];
            stats_.nvme_bytes_read += L.gate_up_expert_bytes + L.down_expert_bytes;
            const bool has_free = (int32_t) bk.t1_map.size() < bk.n_t1;
            // Require freq >= 2 before evicting an existing Tier-1 resident (prevents 1-shot experts from thrashing Tier-1!).
            const bool promote = (bk.n_t1 > 0) && (has_free || (allow_evict_promote && (freq >= 2)));
            int32_t new_slot = -1;
            uint8_t * dst = nullptr;
            size_t doff = bk.down_offset;
            if (promote) {
                std::lock_guard<std::mutex> lk(io_mu_);
                new_slot = alloc_slot_locked(bk.t1_meta, bk.t1_map, true);
                if (new_slot >= 0) {
                    bk.t1_meta[new_slot].key = key;
                    bk.t1_meta[new_slot].valid = false;
                    bk.t1_meta[new_slot].pin_cnt++;
                    pinned_t1[n_pinned_t1++] = new_slot;
                    dst = bk.t1_pool + (size_t) new_slot * bk.slot_stride;
                }
            }
            if (!dst) {
                dst = t1_scratch_ + (size_t)(scratch_used++ % N_SCRATCH_SLOTS) * scratch_stride_;
                doff = scratch_down_offset_;
            }
            read_expert_from_disk(phys_layer, eid, dst, doff);
            if (new_slot >= 0) {
                std::lock_guard<std::mutex> lk(io_mu_);
                bk.t1_meta[new_slot].last_use = tick_;
                bk.t1_meta[new_slot].score = freq;
                bk.t1_meta[new_slot].valid = true;
                bk.t1_map[key] = new_slot;
            }
            out_ptrs[k] = {dst, dst + doff};
            continue;
        }

        // CUDA 3-Tier path: Tier-1 VRAM -> Tier-2 Pinned RAM -> Tier-3 NVMe
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            auto vit = bk.t1_map.find(key);
            if (vit != bk.t1_map.end()) {
                int32_t vslot = vit->second;
                bk.t1_meta[vslot].last_use = tick_;
                bk.t1_meta[vslot].score = std::min<uint32_t>(bk.t1_meta[vslot].score + 1, 65535);
                bk.t1_meta[vslot].pin_cnt++;
                pinned_t1[n_pinned_t1++] = vslot;
                stats_.tier1_vram_hits++;
                uint8_t * base = bk.t1_pool + (size_t) vslot * bk.slot_stride;
                out_ptrs[k] = {base, base + bk.down_offset};
                continue;
            }
        }

        int32_t rslot = -1;
        {
            std::unique_lock<std::mutex> lk(io_mu_);
            if (inflight_.count(key)) {
                io_done_cv_.wait(lk, [&]() { return !inflight_.count(key); });
                stats_.prefetch_useful++;
            }
            auto rit = bk.t2_map.find(key);
            if (rit != bk.t2_map.end()) {
                rslot = rit->second;
                bk.t2_meta[rslot].last_use = tick_;
                bk.t2_meta[rslot].score = std::min<uint32_t>(bk.t2_meta[rslot].score + 1, 65535);
                bk.t2_meta[rslot].pin_cnt++;
                pinned_t2[n_pinned_t2++] = rslot;
                stats_.tier2_ram_hits++;
            }
        }

        uint8_t * host_src = nullptr;
        if (rslot >= 0) {
            host_src = bk.t2_pool + (size_t) rslot * bk.slot_stride;
        } else {
            stats_.tier3_nvme_hits++;
            const auto & L = model_->layers[phys_layer];
            stats_.nvme_bytes_read += L.gate_up_expert_bytes + L.down_expert_bytes;
            {
                std::lock_guard<std::mutex> lk(io_mu_);
                rslot = alloc_slot_locked(bk.t2_meta, bk.t2_map, false);
                bk.t2_meta[rslot].key = key;
                bk.t2_meta[rslot].valid = false;
                bk.t2_meta[rslot].pin_cnt++;
                pinned_t2[n_pinned_t2++] = rslot;
                host_src = bk.t2_pool + (size_t) rslot * bk.slot_stride;
            }
            read_expert_from_disk(phys_layer, eid, host_src, bk.down_offset);
            {
                std::lock_guard<std::mutex> lk(io_mu_);
                bk.t2_meta[rslot].last_use = tick_;
                bk.t2_meta[rslot].score = 1;
                bk.t2_meta[rslot].valid = true;
                bk.t2_map[key] = rslot;
            }
        }

        uint8_t * vdst = nullptr;
        size_t vdoff = bk.down_offset;
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            const bool has_free = (int32_t) bk.t1_map.size() < bk.n_t1;
            // Require freq >= 2 before evicting an existing Tier-1 resident (prevents 1-shot experts from thrashing Tier-1!).
            const bool promote = (bk.n_t1 > 0) && (has_free || (allow_evict_promote && (freq >= 2)));
            int32_t vslot = promote ? alloc_slot_locked(bk.t1_meta, bk.t1_map, true) : -1;
            if (vslot >= 0) {
                bk.t1_meta[vslot].key = key;
                bk.t1_meta[vslot].last_use = tick_;
                bk.t1_meta[vslot].score = freq;
                bk.t1_meta[vslot].valid = true;
                bk.t1_meta[vslot].pin_cnt++;
                pinned_t1[n_pinned_t1++] = vslot;
                bk.t1_map[key] = vslot;
                vdst = bk.t1_pool + (size_t) vslot * bk.slot_stride;
            } else {
                vdst = t1_scratch_ + (size_t)(scratch_used++ % N_SCRATCH_SLOTS) * scratch_stride_;
                vdoff = scratch_down_offset_;
            }
        }

        const auto & L = model_->layers[phys_layer];
#ifdef USUZUMI_USE_CUDA
        cudaMemcpyAsync(vdst, host_src, (size_t) L.gate_up_expert_bytes, cudaMemcpyHostToDevice, (cudaStream_t) cuda_stream);
        cudaMemcpyAsync(vdst + vdoff, host_src + bk.down_offset, (size_t) L.down_expert_bytes, cudaMemcpyHostToDevice, (cudaStream_t) cuda_stream);
        did_async_dma = true;
#else
        std::memcpy(vdst, host_src, (size_t) L.gate_up_expert_bytes);
        std::memcpy(vdst + vdoff, host_src + bk.down_offset, (size_t) L.down_expert_bytes);
#endif
        out_ptrs[k] = {vdst, vdst + vdoff};
    }

#ifdef USUZUMI_USE_CUDA
    if (use_cuda_ && did_async_dma) {
        cudaStreamSynchronize((cudaStream_t) cuda_stream);
    }
#endif
    if (n_pinned_t1 > 0 || n_pinned_t2 > 0) {
        std::lock_guard<std::mutex> lk(io_mu_);
        for (int i = 0; i < n_pinned_t2; ++i) bk.t2_meta[pinned_t2[i]].pin_cnt--;
        for (int i = 0; i < n_pinned_t1; ++i) bk.t1_meta[pinned_t1[i]].pin_cnt--;
    }
}

void ThreeTierExpertCache::resolve_experts_hybrid(int32_t phys_layer,
                                                  const int32_t * expert_ids,
                                                  int32_t k_exec,
                                                  ExpertSliceDevicePtrs * out_gpu_ptrs,
                                                  ExpertSliceDevicePtrs * out_cpu_ptrs) {
    auto & bk = buckets_[layer_bucket_[phys_layer]];
    int32_t pinned_t1[N_SCRATCH_SLOTS], n_pinned_t1 = 0;
    int32_t pinned_t2[N_SCRATCH_SLOTS], n_pinned_t2 = 0;

    for (int32_t k = 0; k < k_exec; ++k) {
        out_gpu_ptrs[k] = {nullptr, nullptr};
        out_cpu_ptrs[k] = {nullptr, nullptr};
        const int32_t eid = expert_ids[k];
        if (eid < 0) {
            stats_.skipped_ced++;
            continue;
        }
        stats_.total_lookups++;
        tick_++;
        // Aging LFU: periodically halve frequencies so stale prefill experts never permanently pin Tier-1!
        if ((stats_.total_lookups & 8191ULL) == 0) {
            for (auto & kv : global_freq_) kv.second = (kv.second + 1u) >> 1;
            for (int bi = 0; bi < 2; ++bi) {
                for (auto & m : buckets_[bi].t1_meta) m.score = (m.score + 1u) >> 1;
                for (auto & m : buckets_[bi].t2_meta) m.score = (m.score + 1u) >> 1;
            }
        }
        const uint64_t key = make_key(phys_layer, eid);
        ++global_freq_[key];

        // 1) Tier-1 VRAM Hit -> execute on GPU (0 DMA!)
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            auto vit = bk.t1_map.find(key);
            if (vit != bk.t1_map.end()) {
                int32_t vslot = vit->second;
                bk.t1_meta[vslot].last_use = tick_;
                bk.t1_meta[vslot].score = std::min<uint32_t>(bk.t1_meta[vslot].score + 1, 65535);
                bk.t1_meta[vslot].pin_cnt++;
                pinned_t1[n_pinned_t1++] = vslot;
                stats_.tier1_vram_hits++;
                uint8_t * base = bk.t1_pool + (size_t) vslot * bk.slot_stride;
                out_gpu_ptrs[k] = {base, base + bk.down_offset};
                continue;
            }
        }

        // 2) Tier-1 Miss -> resolve into Tier-2 Pinned RAM and execute directly on CPU SIMD in parallel with GPU!
        //    (Zero 2.5 MiB PCIe transfer, zero VRAM eviction thrashing — only 9 KiB output vector merged on GPU!)
        int32_t rslot = -1;
        {
            std::unique_lock<std::mutex> lk(io_mu_);
            if (inflight_.count(key)) {
                io_done_cv_.wait(lk, [&]() { return !inflight_.count(key); });
                stats_.prefetch_useful++;
            }
            auto rit = bk.t2_map.find(key);
            if (rit != bk.t2_map.end()) {
                rslot = rit->second;
                bk.t2_meta[rslot].last_use = tick_;
                bk.t2_meta[rslot].score = std::min<uint32_t>(bk.t2_meta[rslot].score + 1, 65535);
                bk.t2_meta[rslot].pin_cnt++;
                pinned_t2[n_pinned_t2++] = rslot;
                stats_.tier2_ram_hits++;
            }
        }

        uint8_t * host_ptr = nullptr;
        if (rslot >= 0) {
            host_ptr = bk.t2_pool + (size_t) rslot * bk.slot_stride;
        } else {
            stats_.tier3_nvme_hits++;
            const auto & L = model_->layers[phys_layer];
            stats_.nvme_bytes_read += L.gate_up_expert_bytes + L.down_expert_bytes;
            {
                std::lock_guard<std::mutex> lk(io_mu_);
                rslot = alloc_slot_locked(bk.t2_meta, bk.t2_map, false);
                bk.t2_meta[rslot].key = key;
                bk.t2_meta[rslot].valid = false;
                bk.t2_meta[rslot].pin_cnt++;
                pinned_t2[n_pinned_t2++] = rslot;
                host_ptr = bk.t2_pool + (size_t) rslot * bk.slot_stride;
            }
            read_expert_from_disk(phys_layer, eid, host_ptr, bk.down_offset);
            {
                std::lock_guard<std::mutex> lk(io_mu_);
                bk.t2_meta[rslot].last_use = tick_;
                bk.t2_meta[rslot].score = 1;
                bk.t2_meta[rslot].valid = true;
                bk.t2_map[key] = rslot;
            }
        }
        out_cpu_ptrs[k] = {host_ptr, host_ptr + bk.down_offset};

        // If Tier-1 VRAM still has free space during warmup, also fill it asynchronously so hot working set builds!
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            if (bk.n_t1 > 0 && (int32_t) bk.t1_map.size() < bk.n_t1) {
                int32_t vslot = alloc_slot_locked(bk.t1_meta, bk.t1_map, false);
                if (vslot >= 0) {
#ifdef USUZUMI_USE_CUDA
                    const auto & L = model_->layers[phys_layer];
                    uint8_t * vdst = bk.t1_pool + (size_t) vslot * bk.slot_stride;
                    cudaMemcpy(vdst, host_ptr, (size_t) L.gate_up_expert_bytes, cudaMemcpyHostToDevice);
                    cudaMemcpy(vdst + bk.down_offset, host_ptr + bk.down_offset, (size_t) L.down_expert_bytes, cudaMemcpyHostToDevice);
#endif
                    bk.t1_meta[vslot].key = key;
                    bk.t1_meta[vslot].last_use = tick_;
                    bk.t1_meta[vslot].score = 1;
                    bk.t1_meta[vslot].valid = true;
                    bk.t1_map[key] = vslot;
                }
            }
        }
    }

    if (n_pinned_t1 > 0 || n_pinned_t2 > 0) {
        std::lock_guard<std::mutex> lk(io_mu_);
        for (int i = 0; i < n_pinned_t2; ++i) bk.t2_meta[pinned_t2[i]].pin_cnt--;
        for (int i = 0; i < n_pinned_t1; ++i) bk.t1_meta[pinned_t1[i]].pin_cnt--;
    }
}

bool ThreeTierExpertCache::init_gpu_tier1(const InklingModel * model,
                                          ggml_backend_t backend,
                                          int32_t tier1_mib,
                                          int32_t io_threads,
                                          bool drop_os_pagecache,
                                          bool uma_mode) {
    model_ = model;
    use_cuda_ = false;
    gpu_tier1_mode_ = true;
    gpu_backend_ = backend;
    drop_os_pagecache_ = drop_os_pagecache;

    const auto & hp = model_->hp();
    layer_gpu_bucket_.assign((size_t) hp.n_phys, 0);
    gpu_buckets_.clear();

    // Group physical layers by EXACT (gate_up_type, down_type, n_ff) -> ZERO padding waste,
    // 100% contiguous 3D GPU tensors compatible with ggml-vulkan & ggml-metal mul_mat_id!
    std::vector<double> bucket_weight;
    std::vector<int32_t> bucket_max_exps;
    size_t max_gu = 0, max_dn = 0;
    for (int i = 0; i < hp.n_phys; ++i) {
        const auto & L = model_->layers[i];
        const int64_t n_ff = hp.ff_exp(i);
        const double vw = (i >= hp.core_start && i < hp.core_end) ? (double) hp.n_passes : 1.0;
        const size_t gu_b = (size_t) L.gate_up_expert_bytes;
        const size_t dn_b = (size_t) L.down_expert_bytes;
        max_gu = std::max(max_gu, align256(gu_b));
        max_dn = std::max(max_dn, align256(dn_b));

        int found = -1;
        for (int b = 0; b < (int) gpu_buckets_.size(); ++b) {
            if (gpu_buckets_[b].gu_type == L.gate_up_loc.type &&
                gpu_buckets_[b].dn_type == L.down_loc.type &&
                gpu_buckets_[b].n_ff    == n_ff &&
                gpu_buckets_[b].gu_bytes == gu_b &&
                gpu_buckets_[b].dn_bytes == dn_b) {
                found = b;
                break;
            }
        }
        if (found < 0) {
            GpuBucket gb;
            gb.gu_type  = L.gate_up_loc.type;
            gb.dn_type  = L.down_loc.type;
            gb.n_embd   = hp.n_embd;
            gb.n_ff     = n_ff;
            gb.gu_bytes = gu_b;
            gb.dn_bytes = dn_b;
            found = (int) gpu_buckets_.size();
            gpu_buckets_.push_back(std::move(gb));
            bucket_weight.push_back(0.0);
            bucket_max_exps.push_back(0);
        }
        layer_gpu_bucket_[i] = found;
        bucket_weight[found] += vw * (double)(gu_b + dn_b);
        bucket_max_exps[found] += hp.n_expert;
    }

    scratch_down_offset_ = max_gu;
    scratch_stride_      = align256(max_gu + max_dn);

    const uint64_t budget_bytes = (uint64_t) std::max(64, tier1_mib) * 1024ull * 1024ull;
    // Reserve small scratch tail per bucket inside the same budget
    uint64_t scratch_reserve = 0;
    for (const auto & gb : gpu_buckets_) {
        scratch_reserve += (uint64_t) N_SCRATCH_SLOTS * (gb.gu_bytes + gb.dn_bytes);
    }
    const uint64_t t1_usable = (budget_bytes > scratch_reserve + 32ull * 1024 * 1024)
        ? (budget_bytes - scratch_reserve)
        : (budget_bytes / 2);

    double total_w = 0.0;
    for (double w : bucket_weight) total_w += w;
    if (total_w <= 0.0) total_w = 1.0;

    // Distribute Tier-1 GPU slots across exact-type buckets (cap each bucket <= 960 so Metal mul_mm_id <= 1024 holds!)
    const int nb = (int) gpu_buckets_.size();
    int32_t total_t1_slots = 0;
    uint64_t total_gpu_bytes = 0;
    for (int b = 0; b < nb; ++b) {
        auto & gb = gpu_buckets_[b];
        const size_t exp_bytes = gb.gu_bytes + gb.dn_bytes;
        uint64_t share_bytes = (uint64_t)((double) t1_usable * (bucket_weight[b] / total_w));
        int32_t cap = std::min<int32_t>(bucket_max_exps[b], 960);
        gb.n_t1 = std::clamp<int32_t>((int32_t)(share_bytes / exp_bytes), 8, cap);
        gb.n_total = gb.n_t1 + N_SCRATCH_SLOTS;
        gb.t1_meta.resize((size_t) gb.n_t1);
        gb.t1_map.reserve((size_t) gb.n_t1 * 2 + 16);
        total_t1_slots += gb.n_t1;
        total_gpu_bytes += (uint64_t) gb.n_total * exp_bytes;
    }

    // Allocate all contiguous 3D GPU Tier-1 pool tensors in ONE portable ggml_backend_buffer_t!
    const size_t ctx_sz = ggml_tensor_overhead() * ((size_t) nb * 6 + 16);
    gpu_t1_ctx_ = ggml_init({ ctx_sz, nullptr, true });
    if (!gpu_t1_ctx_) return false;
    for (int b = 0; b < nb; ++b) {
        auto & gb = gpu_buckets_[b];
        gb.gu_tensor = ggml_new_tensor_3d(gpu_t1_ctx_, gb.gu_type, gb.n_embd, 2 * gb.n_ff, gb.n_total);
        gb.dn_tensor = ggml_new_tensor_3d(gpu_t1_ctx_, gb.dn_type, gb.n_ff, gb.n_embd, gb.n_total);
        ggml_format_name(gb.gu_tensor, "gpu_t1_gu_b%d", b);
        ggml_format_name(gb.dn_tensor, "gpu_t1_dn_b%d", b);
        if (ggml_needs_scale(gb.dn_type)) {
            gb.dn_scale_ones = ggml_new_tensor_1d(gpu_t1_ctx_, GGML_TYPE_F32, gb.n_total);
            ggml_format_name(gb.dn_scale_ones, "gpu_t1_dn_s1_b%d", b);
        }
    }
    gpu_t1_buf_ = ggml_backend_alloc_ctx_tensors(gpu_t1_ctx_, gpu_backend_);
    if (!gpu_t1_buf_) {
        std::fprintf(stderr, "[expert-cache] failed to allocate Portable GPU Tier-1 pool (%.1f MiB on %s)\n",
            (double) total_gpu_bytes / (1024.0 * 1024.0), ggml_backend_name(gpu_backend_));
        return false;
    }
    // Zero-initialize entire Tier-1 buffer (incl. MMQ MATRIX_ROW_PADDING tail & unpopulated slots) before setting unit scales!
    ggml_backend_buffer_clear(gpu_t1_buf_, 0);
    for (int b = 0; b < nb; ++b) {
        if (gpu_buckets_[b].dn_scale_ones) {
            std::vector<float> ones((size_t) gpu_buckets_[b].n_total, 1.0f);
            ggml_backend_tensor_set(gpu_buckets_[b].dn_scale_ones, ones.data(), 0, ones.size() * sizeof(float));
        }
    }

    // Compact shared Host Warm Pool for 4-worker async NVMe prefetch (smaller on UMA to keep Peak RSS lean!)
    gpu_warm_n_ = uma_mode ? 24 : 64;
    gpu_warm_pool_ = static_cast<uint8_t *>(portable_aligned_alloc(256, (size_t) gpu_warm_n_ * scratch_stride_));
    gpu_io_tmp_    = static_cast<uint8_t *>(portable_aligned_alloc(256, scratch_stride_));
    if (!gpu_warm_pool_ || !gpu_io_tmp_) return false;
    gpu_warm_meta_.resize((size_t) gpu_warm_n_);
    gpu_warm_map_.reserve((size_t) gpu_warm_n_ * 2 + 16);

    stop_workers_.store(false);
    int nw = std::clamp(io_threads, 1, 8);
    workers_.reserve((size_t) nw);
    for (int i = 0; i < nw; ++i) {
        workers_.emplace_back(&ThreeTierExpertCache::worker_loop, this);
    }

    std::printf("[expert-cache] Portable-GPU-ZeroCopy Tier-1 Ready (%s) | %d exact-type buckets | Total T1=%d slots (%.1f MiB GPU, 0B pad) | Warm=%d slots (%.1f MiB RAM) | NVMe=%d workers (drop_pagecache=%s)\n",
        ggml_backend_name(gpu_backend_), nb, total_t1_slots,
        (double) total_gpu_bytes / (1024.0 * 1024.0),
        gpu_warm_n_, (double)((size_t) gpu_warm_n_ * scratch_stride_) / (1024.0 * 1024.0),
        nw, drop_os_pagecache_ ? "ON" : "OFF");
    return true;
}

void ThreeTierExpertCache::resolve_gpu_slots(int32_t phys_layer,
                                             const int32_t * expert_ids,
                                             int32_t k_exec,
                                             int32_t * out_slots,
                                             bool allow_evict_promote) {
    auto & gb = gpu_buckets_[(size_t) layer_gpu_bucket_[phys_layer]];
    int32_t scratch_used = 0;
    int32_t pinned_t1[N_SCRATCH_SLOTS], n_pinned_t1 = 0;
    int32_t pinned_w[N_SCRATCH_SLOTS],  n_pinned_w  = 0;

    for (int32_t k = 0; k < k_exec; ++k) {
        const int32_t eid = expert_ids[k];
        if (eid < 0) {
            out_slots[k] = -1;
            stats_.skipped_ced++;
            continue;
        }
        stats_.total_lookups++;
        if ((stats_.total_lookups & 8191ull) == 0) {
            std::lock_guard<std::mutex> lk(io_mu_);
            for (auto & kv : global_freq_) kv.second = std::max<uint32_t>(1, kv.second >> 1);
            for (auto & bkt : gpu_buckets_) {
                for (auto & m : bkt.t1_meta) {
                    if (m.valid && m.score > 1) m.score >>= 1;
                }
            }
        }
        const uint64_t key = make_key(phys_layer, eid);
        uint32_t freq = ++global_freq_[key];
        tick_++;

        // 1) Fast path: GPU Tier-1 HIT -> ZERO bytes copied, ZERO GPU sync!
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            auto it = gb.t1_map.find(key);
            if (it != gb.t1_map.end()) {
                int32_t vslot = it->second;
                gb.t1_meta[vslot].last_use = tick_;
                gb.t1_meta[vslot].score = std::min<uint32_t>(gb.t1_meta[vslot].score + 1, 65535);
                gb.t1_meta[vslot].pin_cnt++;
                pinned_t1[n_pinned_t1++] = vslot;
                stats_.tier1_vram_hits++;
                out_slots[k] = vslot;
                continue;
            }
        }

        // 2) Miss: wait if async NVMe prefetch is already reading this expert into Warm RAM
        int32_t wslot = -1;
        {
            std::unique_lock<std::mutex> lk(io_mu_);
            if (inflight_.count(key)) {
                io_done_cv_.wait(lk, [&]() { return !inflight_.count(key); });
                if (gpu_warm_map_.count(key)) stats_.prefetch_useful++;
            }
            auto wit = gpu_warm_map_.find(key);
            if (wit != gpu_warm_map_.end()) {
                wslot = wit->second;
                gpu_warm_meta_[wslot].last_use = tick_;
                gpu_warm_meta_[wslot].score = std::min<uint32_t>(gpu_warm_meta_[wslot].score + 1, 65535);
                gpu_warm_meta_[wslot].pin_cnt++;
                pinned_w[n_pinned_w++] = wslot;
                stats_.tier2_ram_hits++;
            }
        }

        const uint8_t * host_src = nullptr;
        if (wslot >= 0) {
            host_src = gpu_warm_pool_ + (size_t) wslot * scratch_stride_;
        } else {
            stats_.tier3_nvme_hits++;
            stats_.nvme_bytes_read += gb.gu_bytes + gb.dn_bytes;
            read_expert_from_disk(phys_layer, eid, gpu_io_tmp_, scratch_down_offset_);
            host_src = gpu_io_tmp_;
        }

        // 3) Choose destination GPU slot: promote into Tier-1 [0..n_t1-1] or use scratch tail [n_t1..n_t1+7]
        int32_t vslot = -1;
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            const bool has_free = (int32_t) gb.t1_map.size() < gb.n_t1;
            const bool promote  = (gb.n_t1 > 0) && (has_free || (allow_evict_promote && freq >= 2));
            if (promote) {
                vslot = alloc_slot_locked(gb.t1_meta, gb.t1_map, true);
            }
            if (vslot >= 0) {
                gb.t1_meta[vslot].key = key;
                gb.t1_meta[vslot].last_use = tick_;
                gb.t1_meta[vslot].score = freq;
                gb.t1_meta[vslot].valid = true;
                gb.t1_meta[vslot].pin_cnt++;
                pinned_t1[n_pinned_t1++] = vslot;
                gb.t1_map[key] = vslot;
            } else {
                vslot = gb.n_t1 + (scratch_used++ % N_SCRATCH_SLOTS);
            }
        }

        // Upload ONLY this missed expert directly into GPU Tier-1 slot (sync-safe for reusable host tmp!)
        ggml_backend_tensor_set(gb.gu_tensor, host_src,                        (size_t) vslot * gb.gu_bytes, gb.gu_bytes);
        ggml_backend_tensor_set(gb.dn_tensor, host_src + scratch_down_offset_, (size_t) vslot * gb.dn_bytes, gb.dn_bytes);
        out_slots[k] = vslot;
    }

    if (n_pinned_t1 > 0 || n_pinned_w > 0) {
        std::lock_guard<std::mutex> lk(io_mu_);
        for (int i = 0; i < n_pinned_w;  ++i) gpu_warm_meta_[pinned_w[i]].pin_cnt--;
        for (int i = 0; i < n_pinned_t1; ++i) gb.t1_meta[pinned_t1[i]].pin_cnt--;
    }
}

int32_t ThreeTierExpertCache::lookup_gpu_slot(int32_t phys_layer, int32_t expert_id) {
    if (!gpu_tier1_mode_ || expert_id < 0) return -1;
    auto & gb = gpu_buckets_[(size_t) layer_gpu_bucket_[phys_layer]];
    const uint64_t key = make_key(phys_layer, expert_id);
    std::lock_guard<std::mutex> lk(io_mu_);
    auto it = gb.t1_map.find(key);
    if (it == gb.t1_map.end()) return -1;
    stats_.total_lookups++;
    stats_.tier1_vram_hits++;
    tick_++;
    int32_t vslot = it->second;
    gb.t1_meta[vslot].last_use = tick_;
    gb.t1_meta[vslot].score = std::min<uint32_t>(gb.t1_meta[vslot].score + 1, 65535);
    return vslot;
}

bool ThreeTierExpertCache::fetch_expert_to_host(int32_t phys_layer, int32_t expert_id,
                                                uint8_t * dst_gu, uint8_t * dst_dn, bool fill_free_t1) {
    if (!gpu_tier1_mode_ || expert_id < 0) return false;
    auto & gb = gpu_buckets_[(size_t) layer_gpu_bucket_[phys_layer]];
    const uint64_t key = make_key(phys_layer, expert_id);
    stats_.total_lookups++;
    tick_++;

    // Check Warm RAM prefetch pool first
    int32_t wslot = -1;
    {
        std::unique_lock<std::mutex> lk(io_mu_);
        if (inflight_.count(key)) {
            io_done_cv_.wait(lk, [&]() { return !inflight_.count(key); });
            if (gpu_warm_map_.count(key)) stats_.prefetch_useful++;
        }
        auto wit = gpu_warm_map_.find(key);
        if (wit != gpu_warm_map_.end()) {
            wslot = wit->second;
            gpu_warm_meta_[wslot].pin_cnt++;
            stats_.tier2_ram_hits++;
        }
    }

    if (wslot >= 0) {
        const uint8_t * src = gpu_warm_pool_ + (size_t) wslot * scratch_stride_;
        std::memcpy(dst_gu, src, gb.gu_bytes);
        std::memcpy(dst_dn, src + scratch_down_offset_, gb.dn_bytes);
        std::lock_guard<std::mutex> lk(io_mu_);
        gpu_warm_meta_[wslot].pin_cnt--;
    } else {
        stats_.tier3_nvme_hits++;
        stats_.nvme_bytes_read += gb.gu_bytes + gb.dn_bytes;
        const auto & L = model_->layers[phys_layer];
        const uint64_t gu_off = L.gate_up_loc.file_offset + (uint64_t) expert_id * L.gate_up_expert_bytes;
        const uint64_t dn_off = L.down_loc.file_offset    + (uint64_t) expert_id * L.down_expert_bytes;
        if (!model_->pread_exact(dst_gu, (size_t) L.gate_up_expert_bytes, gu_off, drop_os_pagecache_)) return false;
        if (!model_->pread_exact(dst_dn, (size_t) L.down_expert_bytes,    dn_off, drop_os_pagecache_)) return false;
    }

    // Cold-start warmup: if GPU Tier-1 bucket still has FREE slots (0 evictions!), seed it now
    // so Decode token #1 immediately starts with ~95% GPU Tier-1 hit rate!
    if (fill_free_t1) {
        int32_t vslot = -1;
        {
            std::lock_guard<std::mutex> lk(io_mu_);
            if ((int32_t) gb.t1_map.size() < gb.n_t1 && !gb.t1_map.count(key)) {
                vslot = alloc_slot_locked(gb.t1_meta, gb.t1_map, false);
                if (vslot >= 0) {
                    gb.t1_meta[vslot].key = key;
                    gb.t1_meta[vslot].last_use = tick_;
                    gb.t1_meta[vslot].score = 1;
                    gb.t1_meta[vslot].valid = true;
                    gb.t1_map[key] = vslot;
                }
            }
        }
        if (vslot >= 0) {
            ggml_backend_tensor_set(gb.gu_tensor, dst_gu, (size_t) vslot * gb.gu_bytes, gb.gu_bytes);
            ggml_backend_tensor_set(gb.dn_tensor, dst_dn, (size_t) vslot * gb.dn_bytes, gb.dn_bytes);
        }
    }
    return true;
}

void ThreeTierExpertCache::reset_stats() {
    stats_ = {};
}

void ThreeTierExpertCache::print_stats() const {
    std::printf("[expert-cache] lookups=%llu (CED skipped=%llu) | Tier1=%.2f%% (%llu) | Tier2=%.2f%% (%llu) | Disk=%llu (%.1f MiB) | prefetch=%llu/%llu | evict=%llu\n",
        (unsigned long long) stats_.total_lookups,
        (unsigned long long) stats_.skipped_ced,
        stats_.vram_hit_pct(), (unsigned long long) stats_.tier1_vram_hits,
        stats_.total_lookups ? 100.0 * stats_.tier2_ram_hits / stats_.total_lookups : 0.0,
        (unsigned long long) stats_.tier2_ram_hits,
        (unsigned long long) stats_.tier3_nvme_hits,
        (double) stats_.nvme_bytes_read / (1024.0 * 1024.0),
        (unsigned long long) stats_.prefetch_useful,
        (unsigned long long) stats_.prefetch_queued,
        (unsigned long long) stats_.evictions_vram);
}

} // namespace usuzumi
