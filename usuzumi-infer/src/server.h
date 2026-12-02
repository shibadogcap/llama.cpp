#pragma once

#include "engine.h"
#include "tokenizer.h"
#include "vision.h"

#include <string>

namespace usuzumi {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int         port = 8080;
    std::string alias = "usuzumi-v2";
};

// Blocking OpenAI-compatible HTTP server (/health, /v1/models, /v1/chat/completions with SSE, vision, reasoning_content & tool_calls)
int run_openai_server(InklingEngine & engine, const BpeTokenizer & tokenizer, const ServerConfig & scfg,
                      InklingVisionEncoder * vision = nullptr);

} // namespace usuzumi
