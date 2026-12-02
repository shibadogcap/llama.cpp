#include "server.h"
#include "spec_ngram.h"

#include "httplib.h"
#include "json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace usuzumi {

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

namespace {

struct PromptPart {
    bool        is_image = false;
    std::string data; // text segment when !is_image, or data-URL / file path when is_image
};

bool decode_base64(const std::string & in, std::vector<uint8_t> & out) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.clear();
    out.reserve((in.size() * 3) / 4);
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        int8_t d = T[c];
        if (d == -1) continue;
        if (d == -2) break;
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            out.push_back((uint8_t)((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return !out.empty();
}

// Render OpenAI messages + tools + reasoning_effort + images into exact Inkling-2-Mini native prompt parts
std::vector<PromptPart> render_inkling_chat(const json & body, bool & has_images) {
    has_images = false;
    std::vector<PromptPart> parts;
    std::string out;
    auto flush_text = [&]() {
        if (!out.empty()) {
            parts.push_back({false, std::move(out)});
            out.clear();
        }
    };

    // 1) Tool declarations (sorted keys, compact JSON — exact match to chat_template)
    if (body.contains("tools") && body["tools"].is_array() && !body["tools"].empty()) {
        json specs = json::array();
        for (const auto & tool : body["tools"]) {
            const json & fn = tool.contains("function") ? tool["function"] : tool;
            json spec = json::object();
            spec["description"] = fn.contains("description") && fn["description"].is_string() ? fn["description"].get<std::string>() : "";
            spec["name"]        = fn.contains("name") && fn["name"].is_string() ? fn["name"].get<std::string>() : "";
            spec["parameters"]  = fn.contains("parameters") && !fn["parameters"].is_null() ? fn["parameters"] : json::object();
            spec["type"]        = tool.contains("type") && tool["type"].is_string() ? tool["type"].get<std::string>() : "function";
            specs.push_back(std::move(spec));
        }
        out += "<|message_system|>tool_declare<|content_xml|>";
        out += specs.dump(-1, ' ', false, json::error_handler_t::replace);
        out += "<|end_message|>";
    }

    // Resolve reasoning_effort (default 0.2 matching Usuzumi v2!)
    double eff_num = 0.2;
    if (body.contains("reasoning_effort") && !body["reasoning_effort"].is_null()) {
        const auto & re = body["reasoning_effort"];
        if (re.is_string()) {
            std::string k = re.get<std::string>();
            if (k == "none") eff_num = 0.0;
            else if (k == "minimal") eff_num = 0.1;
            else if (k == "low") eff_num = 0.2;
            else if (k == "medium") eff_num = 0.7;
            else if (k == "high") eff_num = 0.9;
            else if (k == "xhigh" || k == "max") eff_num = 0.99;
        } else if (re.is_number()) {
            eff_num = std::clamp(re.get<double>(), 0.0, 0.99);
        }
    }
    auto emit_effort = [&]() {
        out += "<|message_system|><|content_text|>Thinking effort level: ";
        if (eff_num == 0.0) {
            out += "0";
        } else {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%.2g", eff_num);
            out += buf;
        }
        out += "<|end_message|>";
    };

    const json & msgs = body.at("messages");
    bool effort_emitted = false;

    for (size_t mi = 0; mi < msgs.size(); ++mi) {
        const auto & m = msgs[mi];
        std::string role = m.value("role", "user");
        if (role == "developer") role = "system";

        if (!effort_emitted && role != "system") {
            emit_effort();
            effort_emitted = true;
        }

        std::string rtok;
        if (role == "system")         rtok = "<|message_system|>";
        else if (role == "user")      rtok = "<|message_user|>";
        else if (role == "assistant") rtok = "<|message_model|>";
        else if (role == "tool") {
            rtok = "<|message_tool|>";
            if (m.contains("name") && m["name"].is_string() && !m["name"].get<std::string>().empty()) {
                rtok += m["name"].get<std::string>();
            } else if (m.contains("tool_call_id") && m["tool_call_id"].is_string()) {
                std::string tcid = m["tool_call_id"].get<std::string>();
                for (size_t pi = 0; pi < mi; ++pi) {
                    const auto & pm = msgs[pi];
                    if (pm.value("role", "") == "assistant" && pm.contains("tool_calls") && pm["tool_calls"].is_array()) {
                        for (const auto & tc : pm["tool_calls"]) {
                            if (tc.value("id", "") == tcid && tc.contains("function")) {
                                rtok += tc["function"].value("name", "");
                                break;
                            }
                        }
                    }
                }
            }
        } else {
            rtok = "<|message_user|>";
        }

        if (role == "assistant" && m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
            std::string rc = m["reasoning_content"].get<std::string>();
            if (!rc.empty()) {
                out += rtok + "<|content_thinking|>" + rc + "<|end_message|>";
            }
        }

        if (m.contains("content") && m["content"].is_string()) {
            std::string c = m["content"].get<std::string>();
            bool has_other = (role == "assistant") &&
                ((m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].empty()) ||
                 (m.contains("reasoning_content") && m["reasoning_content"].is_string() && !m["reasoning_content"].get<std::string>().empty()));
            if (!c.empty() || !has_other) {
                out += rtok + "<|content_text|>" + c + "<|end_message|>";
            }
        } else if (m.contains("content") && m["content"].is_array()) {
            for (const auto & part : m["content"]) {
                if (part.is_string()) {
                    out += rtok + "<|content_text|>" + part.get<std::string>() + "<|end_message|>";
                } else if (part.is_object()) {
                    std::string pt = part.value("type", "text");
                    if (pt == "text" || pt == "input_text") {
                        out += rtok + "<|content_text|>" + part.value("text", "") + "<|end_message|>";
                    } else if (pt == "image_url" || pt == "image" || pt == "input_image") {
                        std::string url;
                        if (part.contains("image_url")) {
                            if (part["image_url"].is_string()) url = part["image_url"].get<std::string>();
                            else if (part["image_url"].is_object()) url = part["image_url"].value("url", "");
                        } else if (part.contains("url") && part["url"].is_string()) {
                            url = part["url"].get<std::string>();
                        }
                        if (!url.empty()) {
                            // Inkling-2-Mini native vision block: <|message_user|><|content_image|>[img_embds]<|end_message|>
                            out += rtok + "<|content_image|>";
                            flush_text();
                            parts.push_back({true, std::move(url)});
                            out += "<|end_message|>";
                            has_images = true;
                        }
                    }
                }
            }
        }

        if (role == "assistant" && m.contains("tool_calls") && m["tool_calls"].is_array()) {
            for (const auto & tc : m["tool_calls"]) {
                if (!tc.contains("function")) continue;
                const auto & fn = tc["function"];
                std::string fname = fn.value("name", "");
                json args_obj = json::object();
                if (fn.contains("arguments")) {
                    if (fn["arguments"].is_string()) {
                        try { args_obj = json::parse(fn["arguments"].get<std::string>()); }
                        catch (...) { args_obj = json::object(); }
                    } else if (fn["arguments"].is_object()) {
                        args_obj = fn["arguments"];
                    }
                }
                json call_obj = { {"name", fname}, {"args", args_obj} };
                out += "<|message_model|>" + fname + "<|content_invoke_tool_json|>"
                     + call_obj.dump(-1, ' ', false, json::error_handler_t::replace) + "<|end_message|>";
            }
        }
    }

    if (!effort_emitted) emit_effort();
    out += "<|message_model|>";
    flush_text();
    return parts;
}

// Parse Inkling-2-Mini raw assistant output into reasoning_content, content, and OpenAI tool_calls
struct ParsedAssistantOutput {
    std::string reasoning;
    std::string content;
    json tool_calls = json::array();
};

ParsedAssistantOutput parse_inkling_output(const std::string & raw) {
    ParsedAssistantOutput res;
    const std::string T_MODEL = "<|message_model|>";
    const std::string T_THINK = "<|content_thinking|>";
    const std::string T_TEXT  = "<|content_text|>";
    const std::string T_TOOL  = "<|content_invoke_tool_json|>";
    const std::string T_END   = "<|end_message|>";
    const std::string T_EOS   = "<|content_model_end_sampling|>";

    size_t pos = 0;
    int call_idx = 0;
    while (pos < raw.size()) {
        if (raw.compare(pos, T_EOS.size(), T_EOS) == 0) break;
        if (raw.compare(pos, T_MODEL.size(), T_MODEL) == 0) {
            pos += T_MODEL.size();
            continue;
        }
        if (raw.compare(pos, T_THINK.size(), T_THINK) == 0) {
            pos += T_THINK.size();
            size_t end = raw.find(T_END, pos);
            if (end == std::string::npos) {
                res.reasoning += raw.substr(pos);
                break;
            }
            res.reasoning += raw.substr(pos, end - pos);
            pos = end + T_END.size();
        } else if (raw.compare(pos, T_TEXT.size(), T_TEXT) == 0) {
            pos += T_TEXT.size();
            size_t end = raw.find(T_END, pos);
            if (end == std::string::npos) {
                res.content += raw.substr(pos);
                break;
            }
            res.content += raw.substr(pos, end - pos);
            pos = end + T_END.size();
        } else {
            // Check for tool invocation: [NAME]<|content_invoke_tool_json|>[<|content_invoke_tool_json|>]{...}<|end_message|>
            size_t tj = raw.find(T_TOOL, pos);
            size_t next_end = raw.find(T_END, pos);
            if (tj != std::string::npos && (next_end == std::string::npos || tj < next_end)) {
                std::string fallback_name = raw.substr(pos, tj - pos);
                pos = tj + T_TOOL.size();
                while (pos < raw.size() && raw.compare(pos, T_TOOL.size(), T_TOOL) == 0) {
                    pos += T_TOOL.size();
                }
                size_t end_msg = raw.find(T_END, pos);
                size_t end_eos = raw.find(T_EOS, pos);
                size_t end = std::min(end_msg, end_eos);
                std::string jstr = (end == std::string::npos) ? raw.substr(pos) : raw.substr(pos, end - pos);
                size_t lb = jstr.find('{');
                size_t rb = jstr.rfind('}');
                std::string jclean = (lb != std::string::npos && rb != std::string::npos && rb >= lb)
                    ? jstr.substr(lb, rb - lb + 1) : jstr;
                try {
                    json obj = json::parse(jclean);
                    std::string fn_name = obj.value("name", fallback_name);
                    json args = obj.contains("args") ? obj["args"] : (obj.contains("arguments") ? obj["arguments"] : json::object());
                    std::string args_str = args.is_string() ? args.get<std::string>() : args.dump();
                    res.tool_calls.push_back({
                        {"id", "call_usuzumi_" + std::to_string(++call_idx)},
                        {"type", "function"},
                        {"function", {{"name", fn_name}, {"arguments", args_str}}}
                    });
                } catch (...) {
                    res.content += jstr;
                }
                if (end == std::string::npos) break;
                pos = end + ((end == end_msg) ? T_END.size() : T_EOS.size());
            } else {
                // Plain text fallback
                size_t next_tag = raw.find("<|", pos);
                if (next_tag == std::string::npos) {
                    res.content += raw.substr(pos);
                    break;
                }
                if (next_tag == pos) {
                    // Skip unknown special token
                    size_t close_tag = raw.find("|>", pos);
                    pos = (close_tag == std::string::npos) ? raw.size() : close_tag + 2;
                } else {
                    res.content += raw.substr(pos, next_tag - pos);
                    pos = next_tag;
                }
            }
        }
    }
    return res;
}

int32_t sample_logits(const std::vector<float> & logits, float temp, int32_t top_k, float top_p, std::mt19937 & rng) {
    const int32_t n = (int32_t) logits.size();
    if (temp <= 0.0f) {
        int32_t best = 0;
        float bv = logits[0];
        for (int32_t i = 1; i < n; ++i) {
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        }
        return best;
    }
    int32_t k = (top_k > 0 && top_k < n) ? top_k : std::min(n, 64);
    std::vector<int32_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    float max_l = logits[idx[0]];
    std::vector<float> probs(k);
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp((logits[idx[i]] - max_l) / temp);
        sum += probs[i];
    }
    for (int i = 0; i < k; ++i) probs[i] /= sum;
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        int keep = k;
        for (int i = 0; i < k; ++i) {
            cum += probs[i];
            if (cum >= top_p) { keep = i + 1; break; }
        }
        k = std::max(1, keep);
    }
    std::discrete_distribution<int> dist(probs.begin(), probs.begin() + k);
    return idx[dist(rng)];
}

} // namespace

int run_openai_server(InklingEngine & engine, const BpeTokenizer & tokenizer, const ServerConfig & scfg,
                      InklingVisionEncoder * vision) {
    httplib::Server svr;
    std::mutex eng_mu;
    std::mt19937 rng(std::random_device{}());
    // Multi-point Agent-Loop LCP Checkpoints (system+tools boundary, prompt end, generation end; ~3.66 MiB each!)
    std::vector<EngineCheckpoint> ckpts;
    auto push_ckpt = [&](const std::vector<int32_t> & toks) {
        EngineCheckpoint ck;
        if (!engine.save_checkpoint(ck, toks)) return;
        for (auto & existing : ckpts) {
            if (existing.n_past == ck.n_past && existing.tokens == ck.tokens) {
                existing = std::move(ck);
                return;
            }
        }
        if (ckpts.size() >= 6) ckpts.erase(ckpts.begin() + 1); // preserve slot 0 (system+tools checkpoint!)
        ckpts.push_back(std::move(ck));
    };

    const int32_t eos_id = tokenizer.eos_id();
    const int32_t end_sampling_id = tokenizer.token_to_id("<|content_model_end_sampling|>");

    svr.Get("/health", [&](const httplib::Request &, httplib::Response & res) {
        json j = {
            {"status", "ok"},
            {"engine", "usuzumi-infer"},
            {"model", scfg.alias},
            {"vision", vision && vision->is_loaded()},
            {"vram_cache_mib", engine.config().vram_cache_mib},
            {"ram_cache_mib", engine.config().ram_cache_mib},
            {"peak_rss_mib", InklingEngine::get_peak_rss_mib()},
        };
        res.set_content(j.dump(), "application/json");
    });

    svr.Get("/v1/models", [&](const httplib::Request &, httplib::Response & res) {
        json j = {
            {"object", "list"},
            {"data", json::array({
                {{"id", scfg.alias}, {"object", "model"}, {"owned_by", "usuzumi-infer"}}
            })}
        };
        res.set_content(j.dump(), "application/json");
    });

    svr.Post("/v1/chat/completions", [&](const httplib::Request & req, httplib::Response & res) {
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(json({{"error", {{"message", e.what()}}}}).dump(), "application/json");
            return;
        }

        if (!body.contains("messages") || !body["messages"].is_array()) {
            res.status = 400;
            res.set_content(json({{"error", {{"message", "Missing messages array"}}}}).dump(), "application/json");
            return;
        }

        auto get_num = [&](const char * k, double def) -> double {
            return (body.contains(k) && body[k].is_number()) ? body[k].get<double>() : def;
        };
        const bool stream     = body.contains("stream") && body["stream"].is_boolean() ? body["stream"].get<bool>() : false;
        const float temp      = (float) get_num("temperature", 0.0);
        const float top_p     = (float) get_num("top_p", 0.95);
        const int32_t top_k   = (int32_t) get_num("top_k", 40.0);
        const int32_t max_tok = std::clamp((int32_t) get_num("max_tokens", get_num("max_completion_tokens", 2048.0)), 1, 8192);
        const std::string req_model = (body.contains("model") && body["model"].is_string()) ? body["model"].get<std::string>() : scfg.alias;

        bool has_images = false;
        std::vector<PromptPart> parts = render_inkling_chat(body, has_images);

        if (has_images && (!vision || !vision->is_loaded())) {
            res.status = 400;
            res.set_content(json({{"error", {{"message", "Image input received, but server was started without --mmproj"}}}}).dump(), "application/json");
            return;
        }

        const int64_t created_ts = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        const std::string cid = "chatcmpl-usuzumi-" + std::to_string(created_ts);

        std::lock_guard<std::mutex> lk(eng_mu);

        std::vector<float> logits;
        size_t prompt_total_tokens = 0;
        size_t prefix_reused = 0;
        auto t0 = Clock::now();

        std::vector<int32_t> active_ctx_ids;
        if (!has_images) {
            std::string prompt = parts.empty() ? "" : parts[0].data;
            std::vector<int32_t> prompt_ids = tokenizer.encode(prompt, true);
            prompt_total_tokens = prompt_ids.size();

            // Agent-Loop LCP Resume: pick the LONGEST checkpoint that is an exact prefix of prompt_ids & SWA-safe!
            int best_idx = -1;
            size_t best_len = 0;
            for (size_t ci = 0; ci < ckpts.size(); ++ci) {
                const auto & ck = ckpts[ci];
                if (ck.tokens.size() < prompt_ids.size() &&
                    ck.tokens.size() > best_len &&
                    engine.can_restore_checkpoint(ck) &&
                    std::equal(ck.tokens.begin(), ck.tokens.end(), prompt_ids.begin())) {
                    best_len = ck.tokens.size();
                    best_idx = (int) ci;
                }
            }
            if (best_idx >= 0 && engine.restore_checkpoint(ckpts[(size_t) best_idx])) {
                prefix_reused = best_len;
                // Drop checkpoints that were strictly past our new branch point
                ckpts.erase(std::remove_if(ckpts.begin(), ckpts.end(), [&](const EngineCheckpoint & c) {
                    return c.n_past > engine.n_past();
                }), ckpts.end());
            } else {
                engine.reset_state();
                ckpts.clear();
            }

            // Detect system+tools prefix boundary (first <|message_user|>) and save a reusable checkpoint there!
            size_t sys_split = 0;
            if (prefix_reused == 0) {
                size_t u_pos = prompt.find("<|message_user|>");
                if (u_pos != std::string::npos && u_pos > 0) {
                    auto sys_ids = tokenizer.encode(prompt.substr(0, u_pos), true);
                    if (sys_ids.size() >= 32 && sys_ids.size() < prompt_ids.size() &&
                        std::equal(sys_ids.begin(), sys_ids.end(), prompt_ids.begin())) {
                        sys_split = sys_ids.size();
                    }
                }
            }

            if (sys_split > 0) {
                std::vector<int32_t> sys_part(prompt_ids.begin(), prompt_ids.begin() + (ptrdiff_t) sys_split);
                std::vector<float> tmp_l;
                if (!engine.eval_tokens(sys_part, tmp_l)) {
                    ckpts.clear();
                    res.status = 500;
                    res.set_content(json({{"error", {{"message", "System prefix prefill failed"}}}}).dump(), "application/json");
                    return;
                }
                push_ckpt(sys_part);
                std::vector<int32_t> rest(prompt_ids.begin() + (ptrdiff_t) sys_split, prompt_ids.end());
                if (!engine.eval_tokens(rest, logits)) {
                    ckpts.clear();
                    res.status = 500;
                    res.set_content(json({{"error", {{"message", "Prefill failed (context exceeded?)"}}}}).dump(), "application/json");
                    return;
                }
            } else {
                std::vector<int32_t> delta_ids(prompt_ids.begin() + (ptrdiff_t) prefix_reused, prompt_ids.end());
                if (!engine.eval_tokens(delta_ids, logits)) {
                    ckpts.clear();
                    res.status = 500;
                    res.set_content(json({{"error", {{"message", "Prefill failed (context exceeded?)"}}}}).dump(), "application/json");
                    return;
                }
            }
            push_ckpt(prompt_ids);
            active_ctx_ids = std::move(prompt_ids);
        } else {
            // Multimodal turn: evaluate interleaved text tokens and mmproj ViT image embeddings!
            engine.reset_state();
            ckpts.clear();
            for (size_t pi = 0; pi < parts.size(); ++pi) {
                const bool is_last = (pi + 1 == parts.size());
                if (!parts[pi].is_image) {
                    std::vector<int32_t> ids = tokenizer.encode(parts[pi].data, pi == 0);
                    prompt_total_tokens += ids.size();
                    std::vector<float> tmp_logits;
                    if (!ids.empty()) {
                        if (!engine.eval_tokens(ids, is_last ? logits : tmp_logits)) {
                            res.status = 500;
                            res.set_content(json({{"error", {{"message", "Multimodal text prefill failed"}}}}).dump(), "application/json");
                            return;
                        }
                    }
                } else {
                    const std::string & url = parts[pi].data;
                    std::vector<float> img_embd;
                    int32_t n_img_tok = 0;
                    bool ok_img = false;
                    if (url.rfind("data:", 0) == 0) {
                        size_t comma = url.find(',');
                        if (comma != std::string::npos) {
                            std::vector<uint8_t> raw_bytes;
                            if (decode_base64(url.substr(comma + 1), raw_bytes)) {
                                ok_img = vision->encode_image_bytes(raw_bytes.data(), raw_bytes.size(), img_embd, n_img_tok);
                            }
                        }
                    } else if (url.rfind("file://", 0) == 0) {
                        ok_img = vision->encode_image_file(url.substr(7), img_embd, n_img_tok);
                    } else {
                        ok_img = vision->encode_image_file(url, img_embd, n_img_tok);
                    }
                    if (!ok_img || n_img_tok <= 0) {
                        res.status = 400;
                        res.set_content(json({{"error", {{"message", "Failed to decode/encode image"}}}}).dump(), "application/json");
                        return;
                    }
                    prompt_total_tokens += (size_t) n_img_tok;
                    if (!engine.eval_embeddings(img_embd.data(), n_img_tok, is_last ? &logits : nullptr)) {
                        res.status = 500;
                        res.set_content(json({{"error", {{"message", "Image embedding prefill failed"}}}}).dump(), "application/json");
                        return;
                    }
                }
            }
        }
        double dt_pp = std::chrono::duration<double>(Clock::now() - t0).count();

        std::string raw_output;
        int32_t n_gen = 0;
        std::string finish_reason = "length";
        auto t1 = Clock::now();

        int32_t next_id = sample_logits(logits, temp, top_k, top_p, rng);
        int32_t spec_drafted = 0, spec_accepted = 0;
        const bool use_spec = (temp <= 0.0f) && engine.config().spec_ngram && !has_images;
        while (n_gen < max_tok) {
            if (next_id == eos_id || (end_sampling_id >= 0 && next_id == end_sampling_id)) {
                finish_reason = "stop";
                break;
            }
            raw_output += tokenizer.decode_token(next_id);
            ++n_gen;
            if (!has_images) active_ctx_ids.push_back(next_id);
            if (n_gen >= max_tok) break;

            if (use_spec && (max_tok - n_gen) > 2) {
                const int32_t dk = std::min<int32_t>(engine.config().spec_draft_k, std::min<int32_t>(7, max_tok - n_gen - 1));
                auto drafts = NgramDrafter::draft(active_ctx_ids, dk, 3);
                if (!drafts.empty()) {
                    const int32_t m = (int32_t) drafts.size();
                    spec_drafted += m;

                    std::vector<int32_t> vbatch;
                    vbatch.reserve((size_t)(m + 1));
                    vbatch.push_back(next_id);
                    vbatch.insert(vbatch.end(), drafts.begin(), drafts.end());

                    std::vector<int32_t> argmaxes;
                    if (!engine.eval_tokens_batch_argmax(vbatch.data(), m + 1, argmaxes)) { ckpts.clear(); break; }

                    int32_t n_acc = 0;
                    while (n_acc < m && argmaxes[(size_t) n_acc] == drafts[(size_t) n_acc]) ++n_acc;
                    spec_accepted += n_acc;
                    int32_t bonus_id = argmaxes[(size_t) n_acc];

                    // Zero-replay O(1) rollback (~0.03 ms, 0 FLOPs!)
                    if (!engine.commit_speculative(n_acc, m + 1)) { ckpts.clear(); break; }

                    bool hit_eos = false;
                    for (int32_t k = 0; k < n_acc && n_gen < max_tok; ++k) {
                        int32_t tok_k = drafts[(size_t) k];
                        if (tok_k == eos_id || (end_sampling_id >= 0 && tok_k == end_sampling_id)) {
                            finish_reason = "stop"; hit_eos = true; break;
                        }
                        raw_output += tokenizer.decode_token(tok_k);
                        ++n_gen;
                        active_ctx_ids.push_back(tok_k);
                    }
                    if (hit_eos) break;
                    next_id = bonus_id;
                    continue;
                }
            }

            int32_t fed_id = next_id;
            if (temp <= 0.0f) {
                if (!engine.eval_token_greedy(fed_id, next_id)) { ckpts.clear(); break; }
            } else {
                if (!engine.eval_tokens({fed_id}, logits)) { ckpts.clear(); break; }
                next_id = sample_logits(logits, temp, top_k, top_p, rng);
            }
        }
        if (!has_images && !active_ctx_ids.empty() && engine.n_past() == (int32_t) active_ctx_ids.size()) {
            push_ckpt(active_ctx_ids);
        }
        double dt_tg = std::chrono::duration<double>(Clock::now() - t1).count();

        ParsedAssistantOutput parsed = parse_inkling_output(raw_output);
        if (!parsed.tool_calls.empty()) {
            finish_reason = "tool_calls";
        }
        const size_t evaluated_prompt = (prompt_total_tokens > prefix_reused) ? (prompt_total_tokens - prefix_reused) : 0;
        std::fprintf(stderr,
            "[usuzumi-server] turn: pp=%zu (reused=%zu, eval=%zu, %.1f t/s) | gen=%d (%.1f t/s) | spec=%d/%d | tools=%zu | finish=%s | RSS=%.0f MiB\n",
            prompt_total_tokens, prefix_reused, evaluated_prompt, evaluated_prompt / std::max(1e-6, dt_pp),
            n_gen, n_gen / std::max(1e-6, dt_tg), spec_accepted, spec_drafted,
            parsed.tool_calls.size(), finish_reason.c_str(), InklingEngine::get_peak_rss_mib());
        std::fflush(stderr);

        if (stream) {
            // OpenAI-compatible SSE stream (emits reasoning_content, content, tool_calls, usage, [DONE])
            std::string sse;
            auto push_chunk = [&](const json & delta, const json & fin, const json * usage_opt = nullptr) {
                json ch = {
                    {"id", cid},
                    {"object", "chat.completion.chunk"},
                    {"created", created_ts},
                    {"model", req_model},
                    {"choices", json::array({
                        {{"index", 0}, {"delta", delta}, {"finish_reason", fin}}
                    })}
                };
                if (usage_opt) ch["usage"] = *usage_opt;
                sse += "data: " + ch.dump() + "\n\n";
            };
            push_chunk({{"role", "assistant"}}, nullptr);
            if (!parsed.reasoning.empty()) {
                push_chunk({{"reasoning_content", parsed.reasoning}}, nullptr);
            }
            if (!parsed.content.empty()) {
                push_chunk({{"content", parsed.content}}, nullptr);
            }
            if (!parsed.tool_calls.empty()) {
                json tc_delta = json::array();
                for (size_t i = 0; i < parsed.tool_calls.size(); ++i) {
                    json item = parsed.tool_calls[i];
                    item["index"] = (int) i;
                    tc_delta.push_back(std::move(item));
                }
                push_chunk({{"tool_calls", tc_delta}}, nullptr);
            }
            json usage = {
                {"prompt_tokens", (int) prompt_total_tokens},
                {"completion_tokens", n_gen},
                {"total_tokens", (int) prompt_total_tokens + n_gen},
                {"prompt_tokens_details", {{"cached_tokens", (int) prefix_reused}}}
            };
            push_chunk(json::object(), finish_reason, &usage);
            sse += "data: [DONE]\n\n";
            res.set_content(sse, "text/event-stream");
        } else {
            json msg = {
                {"role", "assistant"},
                {"content", parsed.content.empty() && !parsed.tool_calls.empty() ? json(nullptr) : json(parsed.content)}
            };
            if (!parsed.reasoning.empty()) msg["reasoning_content"] = parsed.reasoning;
            if (!parsed.tool_calls.empty()) msg["tool_calls"] = parsed.tool_calls;

            json out = {
                {"id", cid},
                {"object", "chat.completion"},
                {"created", created_ts},
                {"model", req_model},
                {"choices", json::array({
                    {{"index", 0}, {"message", msg}, {"finish_reason", finish_reason}}
                })},
                {"usage", {
                    {"prompt_tokens", (int) prompt_total_tokens},
                    {"completion_tokens", n_gen},
                    {"total_tokens", (int) prompt_total_tokens + n_gen}
                }},
                {"timings", {
                    {"prompt_per_second", evaluated_prompt / std::max(1e-6, dt_pp)},
                    {"prompt_prefix_reused", (int) prefix_reused},
                    {"predicted_per_second", n_gen / std::max(1e-6, dt_tg)},
                    {"spec_drafted", spec_drafted},
                    {"spec_accepted", spec_accepted},
                    {"peak_rss_mib", InklingEngine::get_peak_rss_mib()}
                }}
            };
            res.set_content(out.dump(), "application/json");
        }
    });

    std::printf("[usuzumi-infer] OpenAI API server listening on http://%s:%d (alias=%s, vision=%s)\n",
        scfg.host.c_str(), scfg.port, scfg.alias.c_str(), (vision && vision->is_loaded()) ? "ON" : "OFF");
    std::fflush(stdout);
    if (!svr.listen(scfg.host, scfg.port)) {
        std::fprintf(stderr, "[usuzumi-infer] Failed to bind %s:%d\n", scfg.host.c_str(), scfg.port);
        return 1;
    }
    return 0;
}

} // namespace usuzumi
