#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace usuzumi {

class BpeTokenizer {
public:
    bool init(const std::vector<std::string> & tokens,
              const std::vector<int32_t> & token_types,
              const std::vector<std::string> & merges,
              int32_t bos_id,
              int32_t eos_id);

    std::vector<int32_t> encode(const std::string & text, bool parse_special = true) const;
    std::string decode(const std::vector<int32_t> & ids) const;
    std::string decode_token(int32_t id) const;

    int32_t token_to_id(const std::string & tok) const;
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    size_t  vocab_size() const { return id_to_token_.size(); }

private:
    std::vector<std::string> id_to_token_;
    std::vector<int32_t>     token_types_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_; // sorted longest-first

    // GPT-2 byte <-> UTF-8 printable unicode char tables
    std::string byte_to_u8_[256];
    std::unordered_map<std::string, uint8_t> u8_to_byte_;

    int32_t bos_id_ = -1;
    int32_t eos_id_ = -1;

    void init_byte_tables();
    void encode_segment(const std::string & seg, std::vector<int32_t> & out) const;
    std::vector<std::string> pre_tokenize(const std::string & text) const;
};

} // namespace usuzumi
