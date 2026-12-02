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
    const int b = layer_bucket_[phys_layer];
    auto & bk = buckets_[b];

    std::lock_guard<std::mutex> lk(io_mu_);
    if (bk.t1_map.count(key)) return;
    if (use_cuda_ && bk.t2_map.count(key)) return;
    if (inflight_.count(key) || prefetch_q_.size() >= 64) return;
    inflight_.insert(key);
    prefetch_q_.push_back(key);
    stats_.prefetch_queued++;
    io_cv_.notify_one();
}

bool ThreeTierExpertCache::is_in_tier1(int32_t phys_layer, int32_t expert_id) {
    if (expert_id < 0 || !model_ || phys_layer < 0 || phys_layer >= model_->hp().n_phys) return false;
    auto & bk = buckets_[layer_bucket_[phys_layer]];
    std::lock_guard<std::mutex> lk(io_mu_);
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
