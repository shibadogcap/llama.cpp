#include "engine.h"
#include "gguf_model.h"
#include "server.h"
#include "spec_ngram.h"
#include "tokenizer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

std::vector<int32_t> parse_csv_ints(const std::string & s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::atoi(item.c_str()));
    }
    return out;
}

int32_t argmax_logits(const std::vector<float> & logits) {
    int32_t best = 0;
    float best_v = logits[0];
    for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = (int32_t) i;
        }
    }
    return best;
}

void print_top_k(const std::vector<float> & logits, const usuzumi::BpeTokenizer & tok, int k = 10) {
    std::vector<int32_t> idx(logits.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + std::min<size_t>(k, idx.size()), idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    std::printf("Top-%d logits:\n", k);
    for (int i = 0; i < k && (size_t) i < idx.size(); ++i) {
        int32_t id = idx[i];
        std::string s = tok.decode_token(id);
        std::string esc;
        for (char c : s) {
            if (c == '\n') esc += "\\n";
            else if (c == '\r') esc += "\\r";
            else if (c == '\t') esc += "\\t";
            else esc.push_back(c);
        }
        std::printf("  #%2d  id=%6d  logit=%9.4f  tok=\"%s\"\n", i + 1, id, logits[id], esc.c_str());
    }
}

void print_usage(const char * prog) {
    std::fprintf(stderr,
        "usuzumi-infer — Lightweight Inkling-2-Mini / Usuzumi Dedicated Engine (ggml-direct)\n"
        "Usage: %s <model.gguf> [options]\n"
        "  --inspect                 Print GGUF architecture & tensor footprint and exit\n"
        "  --prompt <text>           Text prompt to generate from\n"
        "  --tokens <id,id,...>      Exact comma-separated token IDs (for strict logit parity tests)\n"
        "  --n-predict <N>           Tokens to generate greedily (default: 64)\n"
        "  --bench                   Run pp512 + tg128 throughput & RSS benchmark\n"
        "  --pp <N>                  Benchmark prompt length (default: 512)\n"
        "  --tg <N>                  Benchmark decode length (default: 128)\n"
        "  --reps <N>                Benchmark repetitions (default: 3)\n"
        "  --ctx <N>                 Max context length (default: 4096)\n"
        "  --k-decode <K>            Decode MoE top-K (default: 4)\n"
        "  --k-prefill <K>           Prefill edge top-K (default: 3)\n"
        "  --k-core <K>              Prefill core top-K (default: 3)\n"
        "  --ced-native-k <K>        Non-renorm CED native K (default: 8, 0=disable)\n"
        "  --ced-theta <F>           Dynamic decode CED threshold (default: 0.22, 0=fixed K)\n"
        "  --kv-type <f16|q8_0>      KV cache dtype (default: q8_0)\n"
        "  --gpu <idx>               GPU device index (default: 0)\n"
        "  --cpu                     Run on CPU only\n"
        "  --threads <N>             CPU threads (default: 8)\n"
        "  --vram-cache-mib <M>      Enable Phase 1 3-Tier SSD streaming (Tier-1 VRAM pool MiB, 0=full GPU)\n"
        "  --ram-cache-mib <M>       Tier-2 Pinned RAM pool MiB (default: 1024)\n"
        "  --io-threads <N>          Tier-3 async NVMe prefetch workers (default: 4)\n"
        "  --drop-pagecache          POSIX_FADV_DONTNEED after disk reads (strict low-RAM RSS cap)\n"
        "  --hybrid-miss             Run Tier-1 VRAM misses on CPU SIMD (0 VRAM eviction, 9 KiB merge!)\n"
        "  --fused-moe               Use layer-by-layer evolved fused CUDA MoE even with full VRAM\n"
        "  --serve                   Start Phase 2 OpenAI-compatible HTTP server (/v1/chat/completions)\n"
        "  --host <addr>             Server bind host (default: 127.0.0.1)\n"
        "  --port <N>                Server bind port (default: 8080)\n"
        "  --alias <name>            Model ID reported by /v1/models (default: usuzumi-v2)\n"
        "  --profile                 Print microsecond execution breakdown\n"
        "  --print-logits            Print top-10 logits after prefill\n",
        prog);
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string model_path = argv[1];
    bool inspect_only = false;
    bool run_bench    = false;
    bool run_server   = false;
    bool print_logits = false;
    usuzumi::ServerConfig scfg;
    std::string mmproj_path;
    std::vector<std::string> image_paths;
    std::string prompt;
    std::string tokens_csv;
    int32_t n_predict = 64;
    int32_t bench_pp  = 512;
    int32_t bench_tg  = 128;
    int32_t bench_reps = 3;

    usuzumi::EngineConfig cfg;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](int n = 1) {
            if (i + n >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", a.c_str());
                std::exit(1);
            }
        };
        if (a == "--inspect") inspect_only = true;
        else if (a == "--bench") run_bench = true;
        else if (a == "--serve") run_server = true;
        else if (a == "--print-logits") print_logits = true;
        else if (a == "--profile") cfg.profile_ops = true;
        else if (a == "--drop-pagecache") cfg.drop_os_pagecache = true;
        else if (a == "--hybrid-miss") cfg.hybrid_miss = true;
        else if (a == "--uma") cfg.uma_mode = true;
        else if (a == "--spec-ngram") cfg.spec_ngram = true;
        else if (a == "--spec-draft-k")    { need(); cfg.spec_draft_k = std::atoi(argv[++i]); }
        else if (a == "--mmproj")          { need(); mmproj_path = argv[++i]; }
        else if (a == "--image")           { need(); image_paths.push_back(argv[++i]); }
        else if (a == "--fused-moe") cfg.use_fused_moe = true;
        else if (a == "--no-fused-moe") cfg.use_fused_moe = false;
        else if (a == "--llkv")            { need(); cfg.llkv_path = argv[++i]; }
        else if (a == "--llkv-min-tokens") { need(); cfg.llkv_min_tokens = std::atoi(argv[++i]); }
        else if (a == "--qsa")             { need(); cfg.qsa_path = argv[++i]; }
        else if (a == "--qsa-budget")          { need(); cfg.qsa_budget = std::atoi(argv[++i]); }
        else if (a == "--qsa-min-ctx")         { need(); cfg.qsa_min_ctx = std::atoi(argv[++i]); }
        else if (a == "--qsa-prefill-min-ctx") { need(); cfg.qsa_prefill_min_ctx = std::atoi(argv[++i]); }
        else if (a == "--qsa-local")       { need(); cfg.qsa_local = std::atoi(argv[++i]); }
        else if (a == "--qsa-sink")        { need(); cfg.qsa_sink = std::atoi(argv[++i]); }
        else if (a == "--kv-type")         {
            need(); std::string kt = argv[++i];
            if (kt == "f16") cfg.kv_type = GGML_TYPE_F16;
            else if (kt == "q8_0") cfg.kv_type = GGML_TYPE_Q8_0;
            else if (kt == "q4_0") cfg.kv_type = GGML_TYPE_Q4_0;
        }
        else if (a == "--host")           { need(); scfg.host = argv[++i]; }
        else if (a == "--port")           { need(); scfg.port = std::atoi(argv[++i]); }
        else if (a == "--alias")          { need(); scfg.alias = argv[++i]; }
        else if (a == "--vram-cache-mib") { need(); cfg.vram_cache_mib = std::atoi(argv[++i]); }
        else if (a == "--ram-cache-mib")  { need(); cfg.ram_cache_mib = std::atoi(argv[++i]); }
        else if (a == "--io-threads")     { need(); cfg.io_threads = std::atoi(argv[++i]); }
        else if (a == "--cpu") cfg.use_gpu = false;
        else if (a == "--prompt")      { need(); prompt = argv[++i]; }
        else if (a == "--prompt-file") {
            need();
            FILE * pf = std::fopen(argv[++i], "rb");
            if (!pf) { std::fprintf(stderr, "Failed to open prompt file\n"); return 1; }
            std::fseek(pf, 0, SEEK_END);
            long psz = std::ftell(pf);
            std::fseek(pf, 0, SEEK_SET);
            prompt.resize((size_t) std::max<long>(0, psz));
            if (psz > 0 && std::fread(&prompt[0], 1, (size_t) psz, pf) != (size_t) psz) { std::fclose(pf); return 1; }
            std::fclose(pf);
        }
        else if (a == "--tokens")      { need(); tokens_csv = argv[++i]; }
        else if (a == "--n-predict")   { need(); n_predict = std::atoi(argv[++i]); }
        else if (a == "--pp")          { need(); bench_pp = std::atoi(argv[++i]); }
        else if (a == "--tg")          { need(); bench_tg = std::atoi(argv[++i]); }
        else if (a == "--reps")        { need(); bench_reps = std::atoi(argv[++i]); }
        else if (a == "--ctx")         { need(); cfg.n_ctx = std::atoi(argv[++i]); }
        else if (a == "--batch")       { need(); cfg.max_batch = std::atoi(argv[++i]); }
        else if (a == "--k-decode")    { need(); cfg.topk_decode = std::atoi(argv[++i]); }
        else if (a == "--k-prefill")   { need(); cfg.topk_prefill = std::atoi(argv[++i]); }
        else if (a == "--k-core")      { need(); cfg.topk_core = std::atoi(argv[++i]); }
        else if (a == "--ced-native-k"){ need(); cfg.ced_native_k = std::atoi(argv[++i]); }
        else if (a == "--ced-theta")   { need(); cfg.ced_theta = std::strtof(argv[++i], nullptr); }
        else if (a == "--gpu")         { need(); cfg.gpu_device = std::atoi(argv[++i]); }
        else if (a == "--threads")     { need(); cfg.n_threads = std::atoi(argv[++i]); }
        else if (a == "--kv-type") {
            need();
            std::string kt = argv[++i];
            if (kt == "f16") cfg.kv_type = GGML_TYPE_F16;
            else if (kt == "q8_0") cfg.kv_type = GGML_TYPE_Q8_0;
            else { std::fprintf(stderr, "Unknown kv-type: %s\n", kt.c_str()); return 1; }
        } else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            return 1;
        }
    }

    if (inspect_only) {
        usuzumi::InklingModel m;
        if (!m.open_header(model_path)) return 1;
        m.print_summary();
        return 0;
    }

    auto t_init0 = Clock::now();
    usuzumi::InklingEngine eng;
    if (!eng.init(model_path, cfg)) {
        return 1;
    }
    double init_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_init0).count();

    usuzumi::BpeTokenizer tok;
    tok.init(eng.model().vocab_tokens, eng.model().vocab_token_types, eng.model().vocab_merges,
             eng.model().hp().bos_id, eng.model().hp().eos_id);

    usuzumi::InklingVisionEncoder vision;
    if (!mmproj_path.empty()) {
        if (!vision.load(mmproj_path, eng.backend())) {
            return 1;
        }
    }

    std::printf("[usuzumi-infer] Ready in %.1f ms | RSS=%.1f MiB (Peak=%.1f MiB) | gear: pf=%d-%d dec=%d ced_k=%d theta=%.2f%s\n",
        init_ms, usuzumi::InklingEngine::get_curr_rss_mib(), usuzumi::InklingEngine::get_peak_rss_mib(),
        cfg.topk_prefill, cfg.topk_core, cfg.topk_decode, cfg.ced_native_k, cfg.ced_theta,
        vision.is_loaded() ? " | vision=ON" : "");

    if (run_server) {
        return usuzumi::run_openai_server(eng, tok, scfg, vision.is_loaded() ? &vision : nullptr);
    }

    if (run_bench) {
        std::vector<int32_t> pp_toks(bench_pp, 1000);
        for (int i = 0; i < bench_pp; ++i) pp_toks[i] = 100 + (i % 5000);
        std::vector<float> logits;

        // Warmup (builds & reserves graphs once)
        eng.reset_state();
        if (!eng.eval_tokens(pp_toks, logits)) return 1;
        int32_t cur = argmax_logits(logits);
        for (int s = 0; s < 4; ++s) {
            if (!eng.eval_token_greedy(cur, cur)) return 1;
        }
        eng.print_profile_and_reset();

        double pp_sum = 0.0, tg_sum = 0.0;
        for (int r = 0; r < bench_reps; ++r) {
            eng.reset_state();
            auto t0 = Clock::now();
            if (!eng.eval_tokens(pp_toks, logits)) return 1;
            double dt_pp = std::chrono::duration<double>(Clock::now() - t0).count();
            double pp_tps = bench_pp / dt_pp;
            pp_sum += pp_tps;

            int32_t next_tok = argmax_logits(logits);
            auto t1 = Clock::now();
            for (int s = 0; s < bench_tg; ++s) {
                if (!eng.eval_token_greedy(next_tok, next_tok)) return 1;
            }
            double dt_tg = std::chrono::duration<double>(Clock::now() - t1).count();
            double tg_tps = bench_tg / dt_tg;
            tg_sum += tg_tps;
            std::printf("  [rep %d/%d] pp%d: %8.2f t/s (%.1f ms) | tg%d: %7.2f t/s (%.1f ms/tok)\n",
                r + 1, bench_reps, bench_pp, pp_tps, dt_pp * 1e3, bench_tg, tg_tps, (dt_tg * 1e3) / bench_tg);
        }
        eng.print_profile_and_reset();
        eng.print_cache_stats();
        std::printf("=== BENCH AVG === pp%d: %.2f t/s | tg%d: %.2f t/s | Peak RSS: %.1f MiB\n",
            bench_pp, pp_sum / bench_reps, bench_tg, tg_sum / bench_reps, usuzumi::InklingEngine::get_peak_rss_mib());
        return 0;
    }

    std::vector<float> logits;
    std::vector<int32_t> ctx_ids;
    size_t total_pp_tokens = 0;
    auto t0 = Clock::now();

    if (!image_paths.empty()) {
        if (!vision.is_loaded()) {
            std::fprintf(stderr, "usuzumi-infer: --image requires --mmproj <mmproj.gguf>\n");
            return 1;
        }
        std::string sys_hdr = "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>";
        auto hdr_ids = tok.encode(sys_hdr, true);
        total_pp_tokens += hdr_ids.size();
        if (!eng.eval_tokens(hdr_ids, logits)) return 1;

        for (const auto & ipath : image_paths) {
            auto beg_ids = tok.encode("<|message_user|><|content_image|>", false);
            total_pp_tokens += beg_ids.size();
            if (!eng.eval_tokens(beg_ids, logits)) return 1;

            std::vector<float> img_embd;
            int32_t n_img_tok = 0;
            if (!vision.encode_image_file(ipath, img_embd, n_img_tok)) return 1;
            total_pp_tokens += (size_t) n_img_tok;
            if (!eng.eval_embeddings(img_embd.data(), n_img_tok, nullptr)) return 1;

            auto end_ids = tok.encode("<|end_message|>", false);
            total_pp_tokens += end_ids.size();
            if (!eng.eval_tokens(end_ids, logits)) return 1;
        }

        std::string q = prompt.empty() ? "この画像に何が写っていますか？日本語で簡潔に答えてください。" : prompt;
        std::string tail = "<|message_user|><|content_text|>" + q + "<|end_message|><|message_model|>";
        auto tail_ids = tok.encode(tail, false);
        total_pp_tokens += tail_ids.size();
        if (!eng.eval_tokens(tail_ids, logits)) return 1;
    } else {
        std::vector<int32_t> input_ids;
        if (!tokens_csv.empty()) {
            input_ids = parse_csv_ints(tokens_csv);
        } else if (!prompt.empty()) {
            input_ids = tok.encode(prompt, true);
        } else {
            std::string def = "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"
                              "<|message_user|><|content_text|>日本の首都はどこですか？一言で答えてください。<|end_message|>"
                              "<|message_model|>";
            input_ids = tok.encode(def, true);
        }
        total_pp_tokens = input_ids.size();
        ctx_ids = input_ids;
        std::printf("Prompt tokens (%zu):", input_ids.size());
        for (size_t i = 0; i < std::min<size_t>(input_ids.size(), 24); ++i) std::printf(" %d", input_ids[i]);
        if (input_ids.size() > 24) std::printf(" ...");
        std::printf("\n");
        if (!eng.eval_tokens(input_ids, logits)) return 1;
    }
    double dt_pp = std::chrono::duration<double>(Clock::now() - t0).count();

    if (print_logits) {
        print_top_k(logits, tok, 10);
    }

    int32_t next = argmax_logits(logits);
    std::vector<int32_t> gen_ids;
    int32_t spec_drafted = 0, spec_accepted = 0;
    const int32_t end_sampling_id = tok.token_to_id("<|content_model_end_sampling|>");
    auto t1 = Clock::now();
    while ((int32_t) gen_ids.size() < n_predict) {
        gen_ids.push_back(next);
        ctx_ids.push_back(next);
        std::string piece = tok.decode_token(next);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
        if (next == tok.eos_id() || (end_sampling_id >= 0 && next == end_sampling_id)) break;
        if ((int32_t) gen_ids.size() >= n_predict) break;

        if (cfg.spec_ngram && image_paths.empty() && (n_predict - (int32_t) gen_ids.size()) > 2) {
            const int32_t dk = std::min<int32_t>(cfg.spec_draft_k, std::min<int32_t>(7, n_predict - (int32_t) gen_ids.size() - 1));
            auto drafts = usuzumi::NgramDrafter::draft(ctx_ids, dk, 3);
            if (!drafts.empty()) {
                const int32_t m = (int32_t) drafts.size();
                spec_drafted += m;

                std::vector<int32_t> vbatch;
                vbatch.reserve((size_t)(m + 1));
                vbatch.push_back(next);
                vbatch.insert(vbatch.end(), drafts.begin(), drafts.end());

                std::vector<int32_t> argmaxes;
                if (!eng.eval_tokens_batch_argmax(vbatch.data(), m + 1, argmaxes)) return 1;

                int32_t n_acc = 0;
                while (n_acc < m && argmaxes[(size_t) n_acc] == drafts[(size_t) n_acc]) ++n_acc;
                spec_accepted += n_acc;
                int32_t bonus = argmaxes[(size_t) n_acc];

                // Zero-replay O(1) rollback (~0.03 ms, 0 FLOPs!)
                if (!eng.commit_speculative(n_acc, m + 1)) return 1;

                bool hit_eos = false;
                for (int32_t k = 0; k < n_acc && (int32_t) gen_ids.size() < n_predict; ++k) {
                    int32_t tk = drafts[(size_t) k];
                    gen_ids.push_back(tk);
                    ctx_ids.push_back(tk);
                    std::string p2 = tok.decode_token(tk);
                    std::fwrite(p2.data(), 1, p2.size(), stdout);
                    std::fflush(stdout);
                    if (tk == tok.eos_id() || (end_sampling_id >= 0 && tk == end_sampling_id)) { hit_eos = true; break; }
                }
                if (hit_eos) break;
                next = bonus;
                continue;
            }
        }
        if (!eng.eval_token_greedy(next, next)) return 1;
    }
    double dt_tg = std::chrono::duration<double>(Clock::now() - t1).count();
    std::printf("\n\n[stats] pp=%zu tok (%.1f t/s) | gen=%zu tok (%.2f t/s) | Peak RSS=%.1f MiB",
        total_pp_tokens, total_pp_tokens / std::max(1e-6, dt_pp),
        gen_ids.size(), gen_ids.size() / std::max(1e-6, dt_tg),
        usuzumi::InklingEngine::get_peak_rss_mib());
    if (cfg.spec_ngram) {
        std::printf(" | spec=%d/%d (%.1f%%)", spec_accepted, spec_drafted,
            spec_drafted ? 100.0 * spec_accepted / spec_drafted : 0.0);
    }
    std::printf("\n");
    eng.print_cache_stats();
    return 0;
}
