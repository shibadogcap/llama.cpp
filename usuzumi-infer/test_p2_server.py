#!/usr/bin/env python3
"""End-to-end Phase 2 verification of usuzumi-infer OpenAI API server under 2 GiB VRAM 3-tier Edge0 streaming."""
import json
import os
import subprocess
import time
import urllib.request

BIN = os.environ.get("USUZUMI_BIN", "./build/usuzumi-infer")
MODEL = os.environ.get("USUZUMI_MODEL", "./Usuzumi-Inkling-2-Mini-A2.5B-DenseQ5_K.gguf")
PORT = int(os.environ.get("USUZUMI_PORT", "20888"))
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

env = dict(os.environ)
if os.environ.get("GGML_LIB_DIR"):
    env["LD_LIBRARY_PATH"] = os.environ["GGML_LIB_DIR"] + ":" + env.get("LD_LIBRARY_PATH", "")

srv = subprocess.Popen(
    [
        BIN, MODEL, "--serve", "--port", str(PORT), "--alias", "usuzumi-v2-edge0",
        "--vram-cache-mib", "2048", "--ram-cache-mib", "1024", "--io-threads", "4", "--drop-pagecache",
        "--k-decode", "4", "--k-prefill", "3", "--k-core", "3", "--ced-native-k", "8", "--ced-theta", "0.22",
    ],
    env=env, stdout=open("/tmp/usuzumi_p2_srv.log", "w"), stderr=subprocess.STDOUT,
)

def req_json(path: str, payload: dict | None = None):
    url = f"http://127.0.0.1:{PORT}{path}"
    if payload is None:
        with OPENER.open(url, timeout=30) as r:
            return json.loads(r.read())
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with OPENER.open(req, timeout=120) as r:
        return json.loads(r.read())

try:
    for _ in range(60):
        if srv.poll() is not None:
            raise RuntimeError("Server exited early: " + open("/tmp/usuzumi_p2_srv.log").read())
        try:
            h = req_json("/health")
            if h.get("status") == "ok":
                print("1) /health OK:", h)
                break
        except Exception:
            time.sleep(0.5)
    else:
        raise RuntimeError("Server did not become ready")

    print("2) /v1/models:", req_json("/v1/models"))

    # 3) Japanese chat with separated reasoning_content & content
    r_ja = req_json("/v1/chat/completions", {
        "model": "usuzumi-v2-edge0",
        "messages": [{"role": "user", "content": "日本の首都はどこですか？一言で答えてください。"}],
        "max_tokens": 128,
        "temperature": 0.0,
    })
    m_ja = r_ja["choices"][0]["message"]
    print("3) Japanese Chat OK:", {
        "finish": r_ja["choices"][0]["finish_reason"],
        "reasoning": m_ja.get("reasoning_content", "")[:120],
        "content": m_ja.get("content"),
        "usage": r_ja["usage"],
        "timings": r_ja["timings"],
    })
    assert "東京" in (m_ja.get("content") or ""), f"Expected 東京 in content, got {m_ja}"

    # 4) Native Tool Calling test (OpenAI tools schema -> tool_calls JSON)
    r_tool = req_json("/v1/chat/completions", {
        "model": "usuzumi-v2-edge0",
        "messages": [{"role": "user", "content": "東京の現在の天気を調べて教えてください。"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "指定された都市の現在の天気を取得する",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string", "description": "都市名"}},
                    "required": ["city"],
                },
            },
        }],
        "max_tokens": 192,
        "temperature": 0.0,
    })
    m_tool = r_tool["choices"][0]["message"]
    print("4) Native Tool Calling OK:", {
        "finish": r_tool["choices"][0]["finish_reason"],
        "tool_calls": m_tool.get("tool_calls"),
        "reasoning": (m_tool.get("reasoning_content") or "")[:100],
        "timings": r_tool["timings"],
    })
    assert r_tool["choices"][0]["finish_reason"] == "tool_calls", f"Expected tool_calls, got {r_tool}"
    assert m_tool["tool_calls"][0]["function"]["name"] == "get_weather"

    # 5) SSE Streaming test
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps({
            "model": "usuzumi-v2-edge0",
            "messages": [{"role": "user", "content": "1+1は？数字だけ答えて。"}],
            "stream": True,
            "max_tokens": 64,
            "temperature": 0.0,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with OPENER.open(req, timeout=120) as resp:
        sse_text = resp.read().decode("utf-8")
    lines = [l for l in sse_text.splitlines() if l.startswith("data: ")]
    print(f"5) SSE Stream OK: {len(lines)} events | last={lines[-1]} | sample={lines[-2][:120]}")
    assert lines[-1] == "data: [DONE]"

    print("\n=== ALL PHASE 2 OPENAI SERVER E2E TESTS PASSED ===")
finally:
    srv.terminate()
    try:
        srv.wait(timeout=10)
    except Exception:
        srv.kill()
