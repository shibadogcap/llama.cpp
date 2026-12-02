#include "tokenizer.h"

#include <algorithm>
#include <climits>
#include <cctype>

namespace usuzumi {

namespace {

std::string cp_to_utf8(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back((char) cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
    return out;
}

size_t utf8_char_len(unsigned char c) {
    if ((c & 0x80) == 0) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

} // namespace

void BpeTokenizer::init_byte_tables() {
    bool is_direct[256] = {};
    for (int b = 33; b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;

    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = is_direct[b] ? (uint32_t) b : (uint32_t)(256 + extra++);
        std::string u = cp_to_utf8(cp);
        byte_to_u8_[b] = u;
        u8_to_byte_[u] = (uint8_t) b;
    }
}

bool BpeTokenizer::init(const std::vector<std::string> & tokens,
                        const std::vector<int32_t> & token_types,
                        const std::vector<std::string> & merges,
                        int32_t bos_id,
                        int32_t eos_id) {
    init_byte_tables();
    id_to_token_ = tokens;
    token_types_ = token_types;
    bos_id_ = bos_id;
    eos_id_ = eos_id;

    token_to_id_.clear();
    token_to_id_.reserve(tokens.size() * 2);
    special_tokens_.clear();
    for (size_t i = 0; i < tokens.size(); ++i) {
        token_to_id_[tokens[i]] = (int32_t) i;
        // GGUF token_type: 1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED
        int32_t tt = i < token_types.size() ? token_types[i] : 1;
        if ((tt == 3 || tt == 4) && !tokens[i].empty()) {
            special_tokens_.push_back({tokens[i], (int32_t) i});
        }
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(),
        [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });

    merge_ranks_.clear();
    merge_ranks_.reserve(merges.size() * 2);
    for (size_t i = 0; i < merges.size(); ++i) {
        merge_ranks_[merges[i]] = (int32_t) i;
    }
    return !tokens.empty();
}

int32_t BpeTokenizer::token_to_id(const std::string & tok) const {
    auto it = token_to_id_.find(tok);
    return it != token_to_id_.end() ? it->second : -1;
}

// Lightweight GPT-2/o200k-compatible pre-tokenizer splitting contractions, words, digits, newlines, punctuation
std::vector<std::string> BpeTokenizer::pre_tokenize(const std::string & text) const {
    std::vector<std::string> pieces;
    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        unsigned char c = (unsigned char) text[i];
        // Newlines
        if (c == '\r' || c == '\n') {
            size_t j = i;
            while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
            pieces.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        // Single leading space attached to following word/punct, or run of spaces
        size_t start = i;
        if (c == ' ') {
            size_t sp = i;
            while (sp < n && text[sp] == ' ') ++sp;
            if (sp - i > 1) {
                // Keep all but last space as whitespace chunk if followed by non-space
                if (sp < n && text[sp] != '\n' && text[sp] != '\r') {
                    pieces.push_back(text.substr(i, sp - i - 1));
                    i = sp - 1;
                    start = i;
                } else {
                    pieces.push_back(text.substr(i, sp - i));
                    i = sp;
                    continue;
                }
            }
        }
        size_t p = (text[start] == ' ' && start + 1 < n) ? start + 1 : start;
        unsigned char cp0 = (unsigned char) text[p];

        if (std::isdigit(cp0)) {
            // Up to 3 digits per piece (o200k / cl100k style)
            if (p > start) {
                pieces.push_back(" ");
                start = p;
            }
            size_t j = start;
            while (j < n && std::isdigit((unsigned char) text[j]) && (j - start) < 3) ++j;
            pieces.push_back(text.substr(start, j - start));
            i = j;
        } else if (std::isalpha(cp0) || cp0 >= 0x80) {
            size_t j = p;
            while (j < n) {
                unsigned char ch = (unsigned char) text[j];
                if (std::isalpha(ch)) {
                    ++j;
                } else if (ch >= 0x80) {
                    j += utf8_char_len(ch);
                } else {
                    break;
                }
            }
            pieces.push_back(text.substr(start, j - start));
            i = j;
        } else {
            // Punctuation or standalone space
            size_t j = p + 1;
            while (j < n) {
                unsigned char ch = (unsigned char) text[j];
                if (!std::isalnum(ch) && ch < 0x80 && ch != ' ' && ch != '\n' && ch != '\r' && ch != '\t') {
                    ++j;
                } else {
                    break;
                }
            }
            pieces.push_back(text.substr(start, j - start));
            i = j;
        }
    }
    return pieces;
}

void BpeTokenizer::encode_segment(const std::string & seg, std::vector<int32_t> & out) const {
    if (seg.empty()) return;
    auto pieces = pre_tokenize(seg);
    for (const auto & piece : pieces) {
        std::vector<std::string> syms;
        syms.reserve(piece.size());
        for (unsigned char b : piece) {
            syms.push_back(byte_to_u8_[b]);
        }

        // Standard BPE greedy lowest-rank merge
        while (syms.size() > 1) {
            int32_t best_rank = INT_MAX;
            size_t best_idx = 0;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string key;
                key.reserve(syms[i].size() + 1 + syms[i + 1].size());
                key.append(syms[i]);
                key.push_back(' ');
                key.append(syms[i + 1]);
                auto it = merge_ranks_.find(key);
                if (it != merge_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_rank == INT_MAX) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + (ptrdiff_t)(best_idx + 1));
        }

        for (const auto & s : syms) {
            auto it = token_to_id_.find(s);
            if (it != token_to_id_.end()) {
                out.push_back(it->second);
            } else {
                // Fallback byte-by-byte
                for (unsigned char b : s) {
                    auto bit = token_to_id_.find(byte_to_u8_[b]);
                    if (bit != token_to_id_.end()) out.push_back(bit->second);
                }
            }
        }
    }
}

std::vector<int32_t> BpeTokenizer::encode(const std::string & text, bool parse_special) const {
    std::vector<int32_t> out;
    if (!parse_special || special_tokens_.empty()) {
        encode_segment(text, out);
        return out;
    }

    size_t pos = 0;
    size_t seg_start = 0;
    while (pos < text.size()) {
        bool matched = false;
        if (text[pos] == '<') {
            for (const auto & sp : special_tokens_) {
                if (pos + sp.first.size() <= text.size() &&
                    text.compare(pos, sp.first.size(), sp.first) == 0) {
                    if (pos > seg_start) {
                        encode_segment(text.substr(seg_start, pos - seg_start), out);
                    }
                    out.push_back(sp.second);
                    pos += sp.first.size();
                    seg_start = pos;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) ++pos;
    }
    if (seg_start < text.size()) {
        encode_segment(text.substr(seg_start), out);
    }
    return out;
}

std::string BpeTokenizer::decode_token(int32_t id) const {
    if (id < 0 || (size_t) id >= id_to_token_.size()) return "";
    int32_t tt = (size_t) id < token_types_.size() ? token_types_[id] : 1;
    const std::string & tok = id_to_token_[id];
    if (tt == 3 || tt == 4) {
        return tok; // control / special token verbatim
    }
    std::string bytes;
    bytes.reserve(tok.size());
    size_t i = 0;
    while (i < tok.size()) {
        size_t len = utf8_char_len((unsigned char) tok[i]);
        if (i + len > tok.size()) len = tok.size() - i;
        std::string ch = tok.substr(i, len);
        auto it = u8_to_byte_.find(ch);
        if (it != u8_to_byte_.end()) {
            bytes.push_back((char) it->second);
        } else {
            bytes.append(ch);
        }
        i += len;
    }
    return bytes;
}

std::string BpeTokenizer::decode(const std::vector<int32_t> & ids) const {
    std::string out;
    for (int32_t id : ids) out.append(decode_token(id));
    return out;
}

} // namespace usuzumi
