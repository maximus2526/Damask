"""Focused, self-contained pytest suite for PStrata-MK Qwen4 & Pi Harness/GUI server behavior.

Runs completely offline without GPU or engine subprocesses (uses MockEngine + ByteTokenizer / subset tokenizer).
"""
from __future__ import annotations

import importlib
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import pytest

# Ensure workspace root is importable for `terminal.*` imports regardless of pytest invocation mode.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import terminal.serve.server as S  # noqa: E402
import terminal.tools.strata_tokenizer as ST  # noqa: E402
from serve import frontend as F  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
QWEN4_TPL = FIXTURES / "qwen4_template.jinja"
QWEN4_VOCAB = FIXTURES / "qwen4_vocab_subset.json"


PI_TOOLS_OPENAI = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Write a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "overwrite": {"type": "boolean"},
                },
                "required": ["path", "content"],
            },
        },
    },
]

PI_TOOLS_ANTHROPIC = [
    {
        "name": t["function"]["name"],
        "description": t["function"]["description"],
        "input_schema": t["function"]["parameters"],
    }
    for t in PI_TOOLS_OPENAI
]

PI_TOOLS_SCHEMA = [
    {
        "name": t["function"]["name"],
        "parameters": t["function"]["parameters"],
    }
    for t in PI_TOOLS_OPENAI
]


def load_qwen4_subset_tokenizer() -> ST.Tokenizer:
    sub = json.loads(QWEN4_VOCAB.read_text(encoding="utf-8"))
    toks = [f"\u0378{i}" for i in range(sub["n_tokens"])]
    types = [1] * sub["n_tokens"]
    for k, v in sub["tokens"].items():
        toks[int(k)] = v
    for i in sub["control"]:
        types[i] = 3
    return ST.Tokenizer(toks, sub["merges"], types, pre=sub["pre"], special_ids=sub["special_ids"])


def parse_steps(text: str, step: int, **kw) -> list[F.Event]:
    p = F.OutputParser(**kw)
    evs: list[F.Event] = []
    for k in range(0, max(len(text), 1), step):
        evs += p.feed(text[k : k + step])
    evs += p.finish()
    return evs


def parse_openai_sse(raw: bytes) -> list[dict]:
    out = []
    for line in raw.decode("utf-8").splitlines():
        if line.startswith("data: "):
            body = line[6:].strip()
            if body and body != "[DONE]":
                out.append(json.loads(body))
    return out


def parse_anthropic_sse(raw: bytes) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    cur_event = ""
    for line in raw.decode("utf-8").splitlines():
        if line.startswith("event: "):
            cur_event = line[7:].strip()
        elif line.startswith("data: "):
            events.append((cur_event, json.loads(line[6:].strip())))
    return events


@pytest.fixture()
def reset_family():
    yield
    F.use_family(None)


@pytest.fixture()
def qwen4_http(reset_family):
    tok = S.ByteTokenizer()
    engine = S.MockEngine(tok, "thinking</think>answer", max_context=8192)
    tpl = F.ChatTemplate(QWEN4_TPL)
    svc = S.Service(engine, tok, tpl, model_name="qwen4-35b-a3b")
    httpd = S.serve(svc, port=0)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def set_reply(text: str) -> None:
        end = tok.encode(S.IM_END, parse_special=True)
        engine.scripts = [tok.encode(text, parse_special=True) + end]
        engine.script = engine.scripts[0]
        engine.turns = 0

    def post(path: str, body: dict) -> tuple[int, bytes]:
        req = urllib.request.Request(
            base + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        engine.last_prompt = []
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read()

    try:
        yield {
            "tok": tok,
            "engine": engine,
            "svc": svc,
            "base": base,
            "set_reply": set_reply,
            "post": post,
            "last_prompt": lambda: tok.decode(engine.last_prompt),
        }
    finally:
        httpd.shutdown()
        httpd.server_close()


# ---------------------------------------------------------------------------
# 1. Clean module import of terminal.serve.server & terminal.tools.strata_tokenizer
# ---------------------------------------------------------------------------
class TestModuleImports:
    def test_import_terminal_serve_server_and_strata_tokenizer(self):
        srv_mod = importlib.import_module("terminal.serve.server")
        tok_mod = importlib.import_module("terminal.tools.strata_tokenizer")
        fe_mod = importlib.import_module("terminal.serve.frontend")

        for attr in (
            "Service",
            "MockEngine",
            "ByteTokenizer",
            "StrataEngine",
            "serve",
            "check_request_sampling",
            "model_card_sampling",
            "asks_greedy",
            "request_asks_sampling",
            "sampling_defaults_from_config",
            "stop_strings",
            "StopMatcher",
            "token_limit",
            "closed_with",
            "REASONING_CLOSE",
            "REASONING_WRAP_UP",
        ):
            assert hasattr(srv_mod, attr), f"terminal.serve.server missing {attr}"

        for attr in ("Tokenizer", "PromptEncoder", "bytes_to_unicode"):
            assert hasattr(tok_mod, attr), f"terminal.tools.strata_tokenizer missing {attr}"

        for attr in (
            "ChatTemplate",
            "OutputParser",
            "Event",
            "ToolCall",
            "openai_to_messages",
            "anthropic_to_messages",
            "require_messages",
            "parse_tool_call",
            "use_family",
        ):
            assert hasattr(fe_mod, attr), f"terminal.serve.frontend missing {attr}"

    def test_qwen4_template_and_vocab_subset_load(self, reset_family):
        tpl = F.ChatTemplate(QWEN4_TPL)
        assert tpl.compact_think is True
        assert tpl._is_qwen4 is True

        tok = load_qwen4_subset_tokenizer()
        svc = S.Service(S.MockEngine(tok, "ok", max_context=8192), tok, tpl, model_name="qwen4-35b-a3b")
        assert svc.family == "qwen4"
        assert svc.compact_think is True
        assert svc.qwen4 is True

        ids = svc.encode_prompt([{"role": "user", "content": "Hello"}], None, {"reasoning_effort": "high"})
        decoded = tok.decode(ids)
        assert "Reasoning effort is set to high." in decoded
        assert decoded.endswith("<|im_start|>assistant\n<think>")


# ---------------------------------------------------------------------------
# 2. Qwen4 reasoning / thinking levels & <think>...</think> separation
# ---------------------------------------------------------------------------
class TestQwen4ReasoningAndThinkSplit:
    @pytest.mark.parametrize(
        "given,want_banner,want_tail",
        [
            (None, "Reasoning effort is set to high.", "<|im_start|>assistant\n<think>"),
            ("off", "Reasoning effort is set to off.", "<|im_start|>assistant\n<think></think>"),
            ("none", "Reasoning effort is set to off.", "<|im_start|>assistant\n<think></think>"),
            ("low", "Reasoning effort is set to low.", "<|im_start|>assistant\n<think>"),
            ("medium", "Reasoning effort is set to high.", "<|im_start|>assistant\n<think>"),
            ("high", "Reasoning effort is set to high.", "<|im_start|>assistant\n<think>"),
            ("xhigh", "Reasoning effort is set to xhigh.", "<|im_start|>assistant\n<think>"),
            ("max", "Reasoning effort is set to xhigh.", "<|im_start|>assistant\n<think>"),
        ],
    )
    def test_openai_effort_levels_render_expected_prompt(self, qwen4_http, given, want_banner, want_tail):
        reply = "Final answer." if want_tail.endswith("</think>") else "plan</think>Final answer."
        qwen4_http["set_reply"](reply)
        body = {"messages": [{"role": "user", "content": "hi"}]}
        if given is not None:
            body["reasoning_effort"] = given
        st, raw = qwen4_http["post"]("/v1/chat/completions", body)
        assert st == 200, raw
        prompt = qwen4_http["last_prompt"]()
        assert want_banner in prompt
        assert prompt.endswith(want_tail)

    @pytest.mark.parametrize(
        "extra,want_banner,want_tail",
        [
            ({"thinking": {"type": "disabled"}}, "Reasoning effort is set to off.", "<|im_start|>assistant\n<think></think>"),
            ({"output_config": {"effort": "off"}}, "Reasoning effort is set to off.", "<|im_start|>assistant\n<think></think>"),
            ({"output_config": {"effort": "low"}}, "Reasoning effort is set to low.", "<|im_start|>assistant\n<think>"),
            ({"output_config": {"effort": "high"}}, "Reasoning effort is set to high.", "<|im_start|>assistant\n<think>"),
            ({"output_config": {"effort": "xhigh"}}, "Reasoning effort is set to xhigh.", "<|im_start|>assistant\n<think>"),
        ],
    )
    def test_anthropic_effort_levels_render_expected_prompt(self, qwen4_http, extra, want_banner, want_tail):
        reply = "Final answer." if want_tail.endswith("</think>") else "plan</think>Final answer."
        qwen4_http["set_reply"](reply)
        st, raw = qwen4_http["post"](
            "/v1/messages",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64, **extra},
        )
        assert st == 200, raw
        prompt = qwen4_http["last_prompt"]()
        assert want_banner in prompt
        assert prompt.endswith(want_tail)

    def test_enable_thinking_false_overrides_effort_and_config_effort(self, qwen4_http):
        qwen4_http["set_reply"]("Direct.")
        st, raw = qwen4_http["post"](
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "high",
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        assert st == 200, raw
        prompt = qwen4_http["last_prompt"]()
        assert "Reasoning effort is set to off." in prompt
        assert prompt.endswith("<|im_start|>assistant\n<think></think>")

        # Service config_effort="off" applies when request omits effort
        qwen4_http["svc"].config_effort = "off"
        st2, raw2 = qwen4_http["post"](
            "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}
        )
        assert st2 == 200, raw2
        assert qwen4_http["last_prompt"]().endswith("<|im_start|>assistant\n<think></think>")

    @pytest.mark.parametrize(
        "raw,want_r,want_c",
        [
            ("step 1\nstep 2</think>Final answer.", "step 1\nstep 2", "Final answer."),
            ("</think>Direct answer", "", "Direct answer"),
            ("<think></think>Direct answer", "", "Direct answer"),
            ('Check "yes"</think>"yes"', 'Check "yes"', '"yes"'),
            ("Use `x`</think>`x`", "Use `x`", "`x`"),
            ('JSON next</think>{"ok": true}', 'JSON next', '{"ok": true}'),
            ("<foo>bar</think>Answer", "<foo>bar", "Answer"),
        ],
    )
    @pytest.mark.parametrize("step", [1, 2, 5, 10_000])
    def test_output_parser_think_separation_chunked(self, raw, want_r, want_c, step):
        evs = parse_steps(raw, step, thinking=True, compact_think=True)
        got_r = "".join(e.text for e in evs if e.kind == "reasoning")
        got_c = "".join(e.text for e in evs if e.kind == "content")
        assert (got_r, got_c) == (want_r, want_c)

    def test_output_parser_thinking_disabled_keeps_everything_in_content(self):
        evs = parse_steps("Plain reply without thinking.", 3, thinking=False, compact_think=True)
        assert "".join(e.text for e in evs if e.kind == "reasoning") == ""
        assert "".join(e.text for e in evs if e.kind == "content") == "Plain reply without thinking."

    def test_streaming_and_non_streaming_reasoning_vs_content_deltas(self, qwen4_http):
        qwen4_http["set_reply"]("Analyze step</think>Final text.")

        # OpenAI non-stream
        st, raw = qwen4_http["post"](
            "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}
        )
        assert st == 200, raw
        msg = json.loads(raw)["choices"][0]["message"]
        assert msg["reasoning_content"] == "Analyze step"
        assert msg["content"] == "Final text."

        # OpenAI stream
        st, raw = qwen4_http["post"](
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "stream": True},
        )
        assert st == 200, raw
        chunks = parse_openai_sse(raw)
        r_acc = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks if c.get("choices"))
        c_acc = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c.get("choices"))
        assert (r_acc, c_acc) == ("Analyze step", "Final text.")

        # Anthropic non-stream
        st, raw = qwen4_http["post"](
            "/v1/messages",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 128},
        )
        assert st == 200, raw
        blocks = json.loads(raw)["content"]
        assert blocks[0]["type"] == "thinking" and blocks[0]["thinking"] == "Analyze step"
        assert blocks[1] == {"type": "text", "text": "Final text."}

        # Anthropic stream
        st, raw = qwen4_http["post"](
            "/v1/messages",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 128, "stream": True},
        )
        assert st == 200, raw
        ant_evs = parse_anthropic_sse(raw)
        a_think = "".join(
            e["delta"].get("thinking", "")
            for name, e in ant_evs
            if name == "content_block_delta" and e["delta"].get("type") == "thinking_delta"
        )
        a_text = "".join(
            e["delta"].get("text", "")
            for name, e in ant_evs
            if name == "content_block_delta" and e["delta"].get("type") == "text_delta"
        )
        assert (a_think, a_text) == ("Analyze step", "Final text.")

    def test_closed_with_compact_think(self):
        assert S.closed_with(S.REASONING_CLOSE, "</think>", compact=True) == "</think>"
        assert S.closed_with(S.REASONING_WRAP_UP, "</think>", compact=True).endswith("</think>")
        assert not S.closed_with(S.REASONING_WRAP_UP, "</think>", compact=True).endswith("\n\n")


# ---------------------------------------------------------------------------
# 3. Qwen4 XML tool-call parsing / streaming (Pi Harness)
# ---------------------------------------------------------------------------
class TestQwen4XmlToolCalls:
    @pytest.mark.parametrize("step", [1, 3, 7, 10_000])
    def test_single_xml_tool_call_streaming(self, step):
        raw = (
            "Let me run ls</think>Checking files.\n"
            "<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n"
            "<parameter=timeout>\n15\n</parameter>\n</function>\n</tool_call>"
        )
        evs = parse_steps(
            raw, step, thinking=True, tools=PI_TOOLS_SCHEMA, stream_tools=True, declared_only=True, compact_think=True
        )
        assert "".join(e.text for e in evs if e.kind == "reasoning") == "Let me run ls"
        assert "".join(e.text for e in evs if e.kind == "content") == "Checking files."
        starts = [e for e in evs if e.kind == "tool_start"]
        args_json = "".join(e.text for e in evs if e.kind == "tool_args")
        calls = [e.call for e in evs if e.kind == "tool_call"]
        assert len(starts) == 1 and starts[0].call.name == "bash"
        assert json.loads(args_json) == {"command": "ls -la", "timeout": 15}
        assert len(calls) == 1
        assert calls[0].name == "bash"
        assert calls[0].arguments == {"command": "ls -la", "timeout": 15}
        assert calls[0].id == starts[0].call.id

    @pytest.mark.parametrize("step", [1, 4, 10_000])
    def test_multiple_parallel_xml_tool_calls(self, step):
        raw = (
            "<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n"
            "<parameter=offset>\n10\n</parameter>\n</function>\n</tool_call>"
            "<tool_call>\n<function=write>\n<parameter=path>\nb.py\n</parameter>\n"
            "<parameter=content>\nprint(1)\n</parameter>\n"
            "<parameter=overwrite>\ntrue\n</parameter>\n</function>\n</tool_call>"
        )
        evs = parse_steps(
            raw, step, thinking=False, tools=PI_TOOLS_SCHEMA, stream_tools=True, declared_only=True, compact_think=True
        )
        assert "".join(e.text for e in evs if e.kind == "content") == ""
        calls = [e.call for e in evs if e.kind == "tool_call"]
        assert [(c.name, c.arguments) for c in calls] == [
            ("read", {"path": "a.py", "offset": 10}),
            ("write", {"path": "b.py", "content": "print(1)", "overwrite": True}),
        ]
        assert calls[0].id != calls[1].id

    def test_http_single_and_multi_tool_calls_openai_and_anthropic(self, qwen4_http):
        multi_reply = (
            "Plan</think>"
            "<tool_call>\n<function=read>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n</tool_call>"
            "<tool_call>\n<function=bash>\n<parameter=command>\npwd\n</parameter>\n</function>\n</tool_call>"
        )
        qwen4_http["set_reply"](multi_reply)

        # OpenAI streaming
        st, raw = qwen4_http["post"](
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "inspect"}], "tools": PI_TOOLS_OPENAI, "stream": True},
        )
        assert st == 200, raw
        chunks = parse_openai_sse(raw)
        assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
        by_idx: dict[int, dict] = {}
        for c in chunks:
            for tc in c["choices"][0]["delta"].get("tool_calls") or []:
                entry = by_idx.setdefault(tc["index"], {"name": "", "args": ""})
                fn = tc.get("function") or {}
                if fn.get("name"):
                    entry["name"] = fn["name"]
                if fn.get("arguments"):
                    entry["args"] += fn["arguments"]
        assert len(by_idx) == 2
        assert by_idx[0]["name"] == "read" and json.loads(by_idx[0]["args"]) == {"path": "README.md"}
        assert by_idx[1]["name"] == "bash" and json.loads(by_idx[1]["args"]) == {"command": "pwd"}

        # Anthropic streaming
        st, raw = qwen4_http["post"](
            "/v1/messages",
            {
                "messages": [{"role": "user", "content": "inspect"}],
                "tools": PI_TOOLS_ANTHROPIC,
                "max_tokens": 256,
                "stream": True,
            },
        )
        assert st == 200, raw
        ant_evs = parse_anthropic_sse(raw)
        delta_ev = next(e for name, e in ant_evs if name == "message_delta")
        assert delta_ev["delta"]["stop_reason"] == "tool_use"
        collected = S.anthropic_collect(iter(ant_evs))
        tool_blocks = [b for b in collected["content"] if b["type"] == "tool_use"]
        assert [(b["name"], b["input"]) for b in tool_blocks] == [
            ("read", {"path": "README.md"}),
            ("bash", {"command": "pwd"}),
        ]

    def test_partial_unclosed_xml_tool_call_never_emits_fabricated_call(self, qwen4_http):
        # 1) Unclosed call after parameter opens: parser must NOT emit tool_call on finish()
        partial = "</think><tool_call>\n<function=bash>\n<parameter=command>\necho unfinished"
        evs = parse_steps(
            partial, 4, thinking=True, tools=PI_TOOLS_SCHEMA, stream_tools=True, declared_only=True, compact_think=True
        )
        assert [e for e in evs if e.kind == "tool_call"] == []

        # End-to-end OpenAI stream with truncated tool call: finish_reason must NOT be "tool_calls"
        qwen4_http["set_reply"](partial)
        st, raw = qwen4_http["post"](
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "run"}], "tools": PI_TOOLS_OPENAI, "stream": True},
        )
        assert st == 200, raw
        chunks = parse_openai_sse(raw)
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

        # 2) Truncated opener `<tool_call><fun` flushes cleanly as content, not tool_call
        evs2 = parse_steps(
            "</think>Prefix <tool_call><fun",
            3,
            thinking=True,
            tools=PI_TOOLS_SCHEMA,
            stream_tools=True,
            declared_only=True,
            compact_think=True,
        )
        assert [e for e in evs2 if e.kind == "tool_call"] == []
        assert "Prefix" in "".join(e.text for e in evs2 if e.kind == "content")

    def test_malformed_quoted_and_undeclared_xml_edge_cases(self):
        # 1) Prose mentioning <tool_call> without <function=...> stays content
        evs_prose = parse_steps(
            "</think>Use <tool_call> blocks only when calling a tool.",
            5,
            thinking=True,
            tools=PI_TOOLS_SCHEMA,
            stream_tools=True,
            declared_only=True,
            compact_think=True,
        )
        assert [e for e in evs_prose if e.kind == "tool_call"] == []
        assert "Use <tool_call> blocks" in "".join(e.text for e in evs_prose if e.kind == "content")

        # 2) Quoted inside fenced code block or inline backticks must stay text
        fenced = (
            "</think>Example:\n```xml\n<tool_call>\n<function=bash>\n<parameter=command>\nrm -rf /\n</parameter>\n</function>\n</tool_call>\n```"
        )
        evs_fence = parse_steps(
            fenced, 4, thinking=True, tools=PI_TOOLS_SCHEMA, stream_tools=True, declared_only=True, compact_think=True
        )
        assert [e for e in evs_fence if e.kind == "tool_call"] == []

        inline = "</think>Inline `<tool_call><function=bash><parameter=command>id</parameter></function></tool_call>` example."
        evs_inline = parse_steps(
            inline, 4, thinking=True, tools=PI_TOOLS_SCHEMA, stream_tools=True, declared_only=True, compact_think=True
        )
        assert [e for e in evs_inline if e.kind == "tool_call"] == []

        # 3) Undeclared tool name rejected when declared_only=True
        undecl = "</think><tool_call>\n<function=secret_tool>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>"
        p_undecl = F.OutputParser(
            thinking=True, tools=PI_TOOLS_SCHEMA, stream_tools=True, declared_only=True, compact_think=True
        )
        evs_undecl = p_undecl.feed(undecl) + p_undecl.finish()
        assert [e for e in evs_undecl if e.kind == "tool_call"] == []
        assert p_undecl.unread >= 1

        # 4) Direct parse_tool_call: zero-arg call returns {}, malformed <parameter= without '>' raises ValueError
        zero_arg = F.parse_tool_call("<function=bash></function>", recover=False)
        assert (zero_arg.name, zero_arg.arguments) == ("bash", {})
        with pytest.raises(ValueError):
            F.parse_tool_call("not a function tag", recover=False)
        with pytest.raises(ValueError):
            F.parse_tool_call("<function=bash><parameter=command", recover=False)
        with pytest.raises(ValueError):
            F.parse_tool_call("<function=bash><parameter=command", schema=PI_TOOLS_SCHEMA[0], recover=True)

    def test_xml_recovery_modes_for_pi_harness(self):
        # Missing leading '<' on function=bash> inside <tool_call> (documented live Pi drift)
        missing_lt = "</think><tool_call>\nfunction=bash>\n<parameter=command>\necho ok\n</parameter>\n</function>\n</tool_call>"
        evs1 = parse_steps(
            missing_lt, 3, thinking=True, tools=PI_TOOLS_SCHEMA, stream_tools=True, recover=True, declared_only=True, compact_think=True
        )
        calls1 = [e.call for e in evs1 if e.kind == "tool_call"]
        assert [(c.name, c.arguments) for c in calls1] == [("bash", {"command": "echo ok"})]

        # JSON payload inside <tool_call> wrapper when recover=True
        json_wrapped = '</think><tool_call>\n{"name": "read", "arguments": {"path": "main.py"}}\n</tool_call>'
        evs2 = parse_steps(
            json_wrapped, 5, thinking=True, tools=PI_TOOLS_SCHEMA, stream_tools=True, recover=True, declared_only=True, compact_think=True
        )
        calls2 = [e.call for e in evs2 if e.kind == "tool_call"]
        assert [(c.name, c.arguments) for c in calls2] == [("read", {"path": "main.py"})]


# ---------------------------------------------------------------------------
# 4. Sampling parameter extraction for OpenAI & Anthropic + max_tokens
# ---------------------------------------------------------------------------
class TestSamplingParameterExtraction:
    def _spy(self, qwen4_http):
        seen: list[tuple[dict, int]] = []
        orig_gen = qwen4_http["engine"].generate

        def spy_gen(ids, max_new, sampling, cancel, *args, **kwargs):
            seen.append((dict(sampling or {}), max_new))
            return orig_gen(ids, max_new, sampling, cancel, *args, **kwargs)

        return seen, spy_gen

    def test_greedy_default_and_explicit_zero_openai_and_anthropic(self, qwen4_http):
        svc = qwen4_http["svc"]
        seen, spy_gen = self._spy(qwen4_http)

        # Default Service (model_arch=None): omitted sampling -> no temperature key -> greedy in StrataEngine.sampling_keys
        assert svc.model_arch is None
        with mock.patch.object(qwen4_http["engine"], "generate", side_effect=spy_gen):
            qwen4_http["set_reply"]("step</think>ok")
            st, raw = qwen4_http["post"]("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
            assert st == 200, raw
            samp, _ = seen[-1]
            assert samp.get("temperature") is None
            assert S.StrataEngine.sampling_keys(samp) == ""

            seen.clear()
            st, raw = qwen4_http["post"](
                "/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}
            )
            assert st == 200, raw
            samp_a, max_a = seen[-1]
            assert samp_a.get("temperature") is None
            assert max_a == 64
            assert S.StrataEngine.sampling_keys(samp_a) == ""

        # With model_arch="qwen4exp", explicit temperature=0 keeps greedy & strips card presence_penalty
        svc.model_arch = "qwen4exp"
        svc.has_mtp = False
        try:
            with mock.patch.object(qwen4_http["engine"], "generate", side_effect=spy_gen):
                for path, body in (
                    (
                        "/v1/chat/completions",
                        {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "off", "temperature": 0},
                    ),
                    (
                        "/v1/messages",
                        {
                            "messages": [{"role": "user", "content": "hi"}],
                            "thinking": {"type": "disabled"},
                            "temperature": 0,
                            "max_tokens": 64,
                        },
                    ),
                ):
                    seen.clear()
                    qwen4_http["set_reply"]("ok")
                    st, raw = qwen4_http["post"](path, body)
                    assert st == 200, raw
                    samp, _ = seen[-1]
                    assert samp["temperature"] == 0
                    assert "presence_penalty" not in samp
                    keys = S.StrataEngine.sampling_keys(samp)
                    assert "temperature=" not in keys
                    assert "penalty_present=" not in keys
        finally:
            svc.model_arch = None

    def test_explicit_sampling_params_openai_and_anthropic(self, qwen4_http):
        seen, spy_gen = self._spy(qwen4_http)
        with mock.patch.object(qwen4_http["engine"], "generate", side_effect=spy_gen):
            # OpenAI /v1/chat/completions
            qwen4_http["set_reply"]("t</think>ok")
            st, raw = qwen4_http["post"](
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "temperature": 0.65,
                    "top_p": 0.9,
                    "top_k": 40,
                    "min_p": 0.05,
                    "max_tokens": 120,
                    "max_completion_tokens": 77,
                },
            )
            assert st == 200, raw
            samp, max_new = seen[-1]
            assert (samp["temperature"], samp["top_p"], samp["top_k"], samp["min_p"]) == (0.65, 0.9, 40, 0.05)
            assert max_new == 77  # max_completion_tokens takes precedence over max_tokens
            keys = S.StrataEngine.sampling_keys(samp)
            assert "temperature=0.65" in keys
            assert "top_p=0.9" in keys
            assert "top_k=40" in keys
            assert "min_p=0.05" in keys

            # Anthropic /v1/messages
            seen.clear()
            qwen4_http["set_reply"]("t</think>ok")
            st, raw = qwen4_http["post"](
                "/v1/messages",
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "temperature": 0.35,
                    "top_p": 0.85,
                    "top_k": 16,
                    "min_p": 0.02,
                    "max_tokens": 99,
                },
            )
            assert st == 200, raw
            samp_a, max_a = seen[-1]
            assert (samp_a["temperature"], samp_a["top_p"], samp_a["top_k"], samp_a["min_p"]) == (0.35, 0.85, 16, 0.02)
            assert max_a == 99
            keys_a = S.StrataEngine.sampling_keys(samp_a)
            assert "temperature=0.35" in keys_a
            assert "top_p=0.85" in keys_a
            assert "top_k=16" in keys_a
            assert "min_p=0.02" in keys_a

    def test_sampling_keys_boundary_clamping(self):
        # top_k=0 ("off") or >64 clamps to 64; top_p=1.0 and min_p=0.0 are omitted; temperature<=0 omitted
        keys_off = S.StrataEngine.sampling_keys({"temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0})
        assert keys_off.strip() == "top_k=64"
        keys_hi = S.StrataEngine.sampling_keys({"temperature": 0.8, "top_k": 128})
        assert "temperature=0.8" in keys_hi and "top_k=64" in keys_hi

    def test_max_tokens_unlimited_and_fit_clamping(self, qwen4_http):
        svc = qwen4_http["svc"]
        seen, spy_gen = self._spy(qwen4_http)
        with mock.patch.object(qwen4_http["engine"], "generate", side_effect=spy_gen):
            # Omitted max_tokens -> context - CTX_SLACK - len(prompt)
            qwen4_http["set_reply"]("t</think>ok")
            st, raw = qwen4_http["post"](
                "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}
            )
            assert st == 200, raw
            _, max_unlimited = seen[-1]
            expected_room = qwen4_http["engine"].max_context - S.CTX_SLACK - len(qwen4_http["engine"].last_prompt)
            assert max_unlimited == expected_room

            # max_tokens exceeding room is clamped when fit_max_tokens=True
            seen.clear()
            qwen4_http["set_reply"]("t</think>ok")
            st, raw = qwen4_http["post"](
                "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 99999}
            )
            assert st == 200, raw
            assert seen[-1][1] == expected_room

        # With fit_max_tokens=False, oversized max_tokens returns 400
        svc.fit_max_tokens = False
        try:
            st, raw = qwen4_http["post"](
                "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 99999}
            )
            assert st == 400, raw
        finally:
            svc.fit_max_tokens = True

    @pytest.mark.parametrize(
        "bad_fields",
        [
            {"temperature": "not-a-number"},
            {"temperature": True},
            {"top_k": 12.5},
            {"min_p": "abc"},
            {"max_tokens": "abc"},
            {"max_tokens": 2.5},
            {"max_tokens": -2},
            {"max_tokens": True},
        ],
    )
    def test_invalid_sampling_or_max_tokens_returns_400(self, qwen4_http, bad_fields):
        for path in ("/v1/chat/completions", "/v1/messages"):
            body = {"messages": [{"role": "user", "content": "hi"}], **bad_fields}
            if path == "/v1/messages" and "max_tokens" not in bad_fields:
                body["max_tokens"] = 64
            st, _ = qwen4_http["post"](path, body)
            assert st == 400

    def test_sampling_defaults_from_config(self):
        cfg = {
            "sampling": {
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 0,
                "min_p": 0.05,
                "repeat_penalty": 1.1,
            }
        }
        parsed = S.sampling_defaults_from_config(cfg)
        assert parsed == {
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 0,
            "min_p": 0.05,
            "repetition_penalty": 1.1,
        }
        with pytest.raises(SystemExit):
            S.sampling_defaults_from_config({"sampling": {"temperature": -0.1}})


# ---------------------------------------------------------------------------
# 5. Edge cases: empty messages, multi-turn normalization, stop sequences
# ---------------------------------------------------------------------------
class TestEdgeCasesNormalizationAndStops:
    @pytest.mark.parametrize(
        "path,body",
        [
            ("/v1/chat/completions", {"messages": []}),
            ("/v1/chat/completions", {}),
            ("/v1/chat/completions", {"messages": "not-json"}),
            ("/v1/chat/completions", {"messages": [123]}),
            ("/v1/messages", {"messages": [], "max_tokens": 32}),
            ("/v1/messages", {"max_tokens": 32}),
        ],
    )
    def test_empty_and_malformed_messages_rejected_with_400(self, qwen4_http, path, body):
        st, raw = qwen4_http["post"](path, body)
        assert st == 400, raw

    def test_multi_turn_normalization_roles_empty_turns_and_tool_ordering(self, reset_family):
        tpl = F.ChatTemplate(QWEN4_TPL)

        # 1) OpenAI: developer -> system at index 0, late system/developer -> user, multipart content collapsed,
        # out-of-order tool results reordered to match tool_calls order
        req_oai = {
            "messages": [
                {"role": "developer", "content": "Top rules."},
                {"role": "user", "content": [{"type": "text", "text": "Part A "}, {"type": "text", "text": "Part B"}]},
                {"role": "assistant", "content": "   "},  # empty historical turn -> dropped at render time
                {"role": "system", "content": "Mid-chat system note."},
                {
                    "role": "assistant",
                    "content": "<think>checking</think>Calling tools.",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path":"a"}'}},
                        {"id": "c2", "type": "function", "function": {"name": "read", "arguments": '{"path":"b"}'}},
                    ],
                },
                {"role": "tool", "tool_call_id": "c2", "content": "CONTENT_B"},
                {"role": "tool", "tool_call_id": "c1", "content": "CONTENT_A"},
            ],
            "tools": PI_TOOLS_OPENAI,
        }
        msgs, tools, _ = F.openai_to_messages(req_oai)
        assert msgs[0] == {"role": "system", "content": "Top rules."}
        assert msgs[1] == {"role": "user", "content": "Part A Part B"}
        assert msgs[3]["role"] == "user" and msgs[3]["content"] == "Mid-chat system note."
        assert [m["content"] for m in msgs if m["role"] == "tool"] == ["CONTENT_A", "CONTENT_B"]

        rendered = tpl.render(msgs, tools=tools, add_generation_prompt=True)
        # Empty intermediate assistant turn was stripped; inline <think> was split cleanly without doubling
        assert rendered.count("<|im_start|>assistant\n<think>") == 2  # historical call + final gen prompt
        assert "<think></think><think>" not in rendered
        assert "<|im_start|>assistant\n<think>checking</think>Calling tools." in rendered
        assert rendered.index("CONTENT_A") < rendered.index("CONTENT_B")

        # 2) Anthropic: list system blocks, thinking + text + tool_use + out-of-order tool_result blocks
        req_ant = {
            "system": [{"type": "text", "text": "Sys 1."}, {"type": "text", "text": " Sys 2."}],
            "messages": [
                {"role": "user", "content": "Check files"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "plan"},
                        {"type": "text", "text": "Reading"},
                        {"type": "tool_use", "id": "tu_1", "name": "read", "input": {"path": "1.txt"}},
                        {"type": "tool_use", "id": "tu_2", "name": "read", "input": {"path": "2.txt"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "tu_2", "content": "RES_2"},
                        {"type": "tool_result", "tool_use_id": "tu_1", "content": "RES_1"},
                    ],
                },
            ],
            "tools": PI_TOOLS_ANTHROPIC,
        }
        a_msgs, a_tools, _ = F.anthropic_to_messages(req_ant)
        assert a_msgs[0] == {"role": "system", "content": "Sys 1. Sys 2."}
        assert a_msgs[2]["reasoning_content"] == "plan"
        assert a_msgs[2]["content"] == "Reading"
        assert [m["content"] for m in a_msgs if m["role"] == "tool"] == ["RES_1", "RES_2"]
        a_rendered = tpl.render(a_msgs, tools=a_tools, add_generation_prompt=True)
        assert a_rendered.index("RES_1") < a_rendered.index("RES_2")

    def test_stop_strings_validation_and_stop_matcher_splits(self):
        assert S.stop_strings({}) == []
        assert S.stop_strings({"stop": "END"}) == ["END"]
        assert S.stop_strings({"stop": ["A", "", "B", "C"]}) == ["A", "B", "C"]
        assert S.stop_strings({"stop_sequences": ["<|halt|>", ""]}) == ["<|halt|>"]

        with pytest.raises(ValueError):
            S.stop_strings({"stop": ["1", "2", "3", "4", "5"]})  # > OPENAI_MAX_STOP (4)
        with pytest.raises(ValueError):
            S.stop_strings({"stop": [123]})
        with pytest.raises(ValueError):
            S.stop_strings({"stop_sequences": "not-a-list"})

        # StopMatcher: split across chunks + false-start flush + earliest stop wins
        m = S.StopMatcher(["STOP", "END"])
        assert m.push("hello ST") == "hello "
        assert m.push("ILL ") == "STILL "
        assert m.push("world E") == "world "
        assert m.push("ND trailing") == ""
        assert m.hit == "END"
        assert m.push("more") == ""

        m2 = S.StopMatcher(["XYZ"])
        assert m2.push("abc X") == "abc "
        assert m2.flush() == "X"

    def test_http_stop_sequences_openai_and_anthropic(self, qwen4_http):
        qwen4_http["set_reply"]("reason</think>alpha STOP omega")

        # OpenAI non-stream + stream
        st, raw = qwen4_http["post"](
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "stop": ["STOP"]},
        )
        assert st == 200, raw
        resp = json.loads(raw)
        assert resp["choices"][0]["message"]["content"] == "alpha "
        assert resp["choices"][0]["finish_reason"] == "stop"

        st, raw = qwen4_http["post"](
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "stop": "STOP", "stream": True},
        )
        assert st == 200, raw
        chunks = parse_openai_sse(raw)
        c_acc = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c.get("choices"))
        assert c_acc == "alpha "
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

        # Anthropic non-stream + stream reports stop_reason="stop_sequence" and stop_sequence="STOP"
        st, raw = qwen4_http["post"](
            "/v1/messages",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 128, "stop_sequences": ["STOP"]},
        )
        assert st == 200, raw
        aresp = json.loads(raw)
        assert aresp["stop_reason"] == "stop_sequence"
        assert aresp["stop_sequence"] == "STOP"
        assert aresp["content"][1] == {"type": "text", "text": "alpha "}

        st, raw = qwen4_http["post"](
            "/v1/messages",
            {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 128,
                "stop_sequences": ["STOP"],
                "stream": True,
            },
        )
        assert st == 200, raw
        ant_evs = parse_anthropic_sse(raw)
        delta = next(e for name, e in ant_evs if name == "message_delta")
        assert delta["delta"]["stop_reason"] == "stop_sequence"
        assert delta["delta"]["stop_sequence"] == "STOP"
        collected = S.anthropic_collect(iter(ant_evs))
        assert collected["content"][1] == {"type": "text", "text": "alpha "}
