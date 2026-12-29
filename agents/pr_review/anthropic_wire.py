"""Talk to Claude over the native Messages API, so prompt caching works.

Why this exists: the review loop speaks OpenAI chat-completions, and the router
(`router.phanthy.com`, new-api) translates that into `/v1/messages` for Claude.
That translation **drops `cache_control` wherever it is put** — top level, on a
content part, on the message. Probed 12-29 with a 20.7k-token system prompt sent
twice: `cache_creation_input_tokens` and `cache_read_input_tokens` were 0 on both
calls in all three spellings. The router operator measured the result on our key:
23% cache hits, 75.6% of calls (~510M input tokens a day) billed at full price.

The same router's native `/v1/messages` honours it. Same probe: the first call
wrote 20,732 tokens to the cache, the second read all 20,732 back. A review is a
60-round append-only transcript over one fixed system prompt and tool list, so
nearly every input token after round 1 is a cache read at 1/10 the price.

So Claude models go native, and everything else keeps the OpenAI path. The loop
itself still holds an OpenAI-shaped transcript; this module converts at the edge
in both directions, which keeps the loop, the trace and the tests on one shape.

Two things the native API requires that the OpenAI one hid:

- **Thinking blocks go back verbatim.** With thinking on, an assistant turn that
  called a tool must be replayed with its signed `thinking` blocks, unchanged.
  The assembled message carries them as `_blocks` (bookkeeping, so the OpenAI
  path never sends them) and `to_messages_body` replays them.
- **A pinned `tool_choice` is refused while thinking is on.** The forced
  `finish_review` call instead sends `finish_review` as the only tool, with
  `auto` — the model has nothing else to call.
"""

from __future__ import annotations

import json
import re

from .reviewer import REQUEST_ID_HEADER, TransientLLMError

ANTHROPIC_VERSION = "2023-06-01"

# Anthropic stop_reason -> the OpenAI finish_reason the loop already reads.
_FINISH = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "pause_turn": "stop",
    "tool_use": "tool_calls",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "refusal": "content_filter",
}


def messages_url(base: str) -> str:
    """`https://host`, `https://host/v1` or a full chat-completions URL -> /v1/messages."""
    url = (base or "").rstrip("/")
    if not url:
        return ""
    url = re.sub(r"/chat/completions$", "", url)
    if url.endswith("/messages"):
        return url
    if re.search(r"/v\d+$", url):
        return f"{url}/messages"
    return f"{url}/v1/messages"


def headers(api_key: str) -> dict:
    # The router accepts either; a direct Anthropic endpoint wants x-api-key.
    return {
        "Authorization": f"Bearer {api_key}",
        "x-api-key": api_key,
        "anthropic-version": ANTHROPIC_VERSION,
        "Content-Type": "application/json",
    }


def _assistant_blocks(m: dict) -> list[dict]:
    """The blocks to replay for one assistant turn.

    `_blocks` when the turn came from this API (signed thinking included);
    otherwise rebuilt from content + tool_calls.
    """
    if m.get("_blocks"):
        return m["_blocks"]
    blocks: list[dict] = []
    if (m.get("content") or "").strip():
        blocks.append({"type": "text", "text": m["content"]})
    for c in m.get("tool_calls") or []:
        fn = c.get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except (ValueError, TypeError):
            args = {}
        blocks.append({"type": "tool_use", "id": c.get("id", ""),
                       "name": fn.get("name", ""),
                       "input": args if isinstance(args, dict) else {}})
    return blocks


def to_messages_body(
    messages: list[dict], tools: list[dict], tool_choice, *,
    model: str, max_tokens: int, effort: str = "", stream: bool = True,
) -> dict:
    """Build a Messages API request from the loop's OpenAI-shaped transcript.

    `messages` must already be sanitized (no unanswered trailing tool_calls),
    with `_blocks` kept. Consecutive tool results and user messages fold into
    one user turn, because roles must alternate here.
    """
    system: list[str] = []
    out: list[dict] = []

    def user(block: dict):
        if out and out[-1]["role"] == "user":
            out[-1]["content"].append(block)
        else:
            out.append({"role": "user", "content": [block]})

    for m in messages:
        role = m.get("role")
        if role == "system":
            if m.get("content"):
                system.append(m["content"])
        elif role == "user":
            if (m.get("content") or "").strip():
                user({"type": "text", "text": m["content"]})
        elif role == "tool":
            block = {"type": "tool_result", "tool_use_id": m.get("tool_call_id", "")}
            if m.get("content"):
                block["content"] = m["content"]
            user(block)
        elif role == "assistant":
            blocks = _assistant_blocks(m)
            if blocks:
                out.append({"role": "assistant", "content": blocks})

    specs = [t["function"] for t in tools if t.get("type") == "function"]
    choice = {"type": "auto"}
    if isinstance(tool_choice, dict):
        # Pinned. Thinking refuses a forced tool_choice, so narrow the tools
        # to the pinned one instead (see the module docstring).
        name = (tool_choice.get("function") or {}).get("name")
        specs = [s for s in specs if s.get("name") == name] or specs
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "system": "\n\n".join(system),
        "messages": out,
        "tools": [{
            "name": s["name"],
            "description": s.get("description", ""),
            "input_schema": s.get("parameters") or {"type": "object", "properties": {}},
        } for s in specs],
        "tool_choice": choice,
        "thinking": {"type": "adaptive"},
        # Automatic caching: the breakpoint follows the end of the transcript,
        # so each round reads everything the previous round wrote.
        "cache_control": {"type": "ephemeral"},
        "stream": stream,
    }
    if not system:
        del body["system"]
    if effort:
        body["output_config"] = {"effort": effort}
    return body


def _usage(u: dict) -> dict:
    """Anthropic usage -> the OpenAI-shaped fields the loop and trace read.

    `prompt_tokens` is the whole prompt (uncached + read + written), matching
    what the OpenAI path reported, so the context-size nudge keeps working.
    """
    fresh = u.get("input_tokens") or 0
    read = u.get("cache_read_input_tokens") or 0
    written = u.get("cache_creation_input_tokens") or 0
    out = {
        "prompt_tokens": fresh + read + written,
        "prompt_tokens_details": {"cached_tokens": read},
        "cache_creation_tokens": written,
        "completion_tokens": u.get("output_tokens") or 0,
    }
    thinking = (u.get("output_tokens_details") or {}).get("thinking_tokens")
    if thinking is not None:
        out["completion_tokens_details"] = {"reasoning_tokens": thinking}
    return out


def _to_chat(blocks: list[dict], stop: str | None, usage: dict) -> dict:
    """Blocks + stop_reason + usage -> a chat-completions response dict."""
    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    message: dict = {"role": "assistant", "content": text}
    calls = [{
        "id": b.get("id", ""), "type": "function",
        "function": {"name": b.get("name", ""),
                     "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False)},
    } for b in blocks if b.get("type") == "tool_use"]
    if calls:
        message["tool_calls"] = calls
    message["_blocks"] = blocks
    return {
        "choices": [{"index": 0, "message": message,
                     "finish_reason": _FINISH.get(stop or "", stop)}],
        "usage": _usage(usage),
    }


def message_to_chat(data: dict) -> dict:
    """A non-streamed Messages response (a gateway that ignored `stream`)."""
    if data.get("type") != "message":
        return data
    return _to_chat(list(data.get("content") or []), data.get("stop_reason"),
                    data.get("usage") or {})


def assemble_messages_stream(lines, endpoint: str = "", rid: str = "") -> dict:
    """Fold a Messages SSE stream into the chat-completions response shape.

    Same contract as `reviewer.assemble_stream`: an `error` event, or a stream
    that ends before `message_stop` with no stop_reason, is transient.
    """
    blocks: dict[int, dict] = {}
    partial: dict[int, str] = {}
    usage: dict = {}
    stop = None
    done = False

    def fail(msg: str):
        if rid:
            msg += f" [{REQUEST_ID_HEADER}: {rid}]"
        raise TransientLLMError(msg)

    for line in lines:
        if not line.startswith("data:"):
            continue
        try:
            ev = json.loads(line[5:].strip() or "null")
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        kind = ev.get("type")
        if kind == "error" or ev.get("error") and kind is None:
            fail(f"stream error from {endpoint}: {json.dumps(ev.get('error'))[:300]}")
        elif kind == "message_start":
            usage.update((ev.get("message") or {}).get("usage") or {})
        elif kind == "content_block_start":
            blocks[ev["index"]] = dict(ev.get("content_block") or {})
            partial[ev["index"]] = ""
        elif kind == "content_block_delta":
            b = blocks.setdefault(ev["index"], {"type": "text", "text": ""})
            d = ev.get("delta") or {}
            t = d.get("type")
            if t == "text_delta":
                b["text"] = b.get("text", "") + d.get("text", "")
            elif t == "input_json_delta":
                partial[ev["index"]] = partial.get(ev["index"], "") + d.get("partial_json", "")
            elif t == "thinking_delta":
                b["thinking"] = b.get("thinking", "") + d.get("thinking", "")
            elif t == "signature_delta":
                b["signature"] = b.get("signature", "") + d.get("signature", "")
        elif kind == "message_delta":
            stop = (ev.get("delta") or {}).get("stop_reason") or stop
            usage.update(ev.get("usage") or {})
        elif kind == "message_stop":
            done = True
            break
    if not done and stop is None:
        fail(f"stream from {endpoint} ended before the response was complete")

    ordered = []
    for i in sorted(blocks):
        b = blocks[i]
        if b.get("type") == "tool_use":
            raw = partial.get(i, "")
            try:
                b["input"] = json.loads(raw) if raw.strip() else (b.get("input") or {})
            except ValueError:
                # Cut off at max_tokens mid-arguments: the loop sees "{}" and
                # sends the call back, as it does on the OpenAI path.
                b["input"] = {}
        ordered.append(b)
    return _to_chat(ordered, stop, usage)
