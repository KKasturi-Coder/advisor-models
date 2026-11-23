"""Build tests/fixtures/codex/ from the Codex 0.164 stub recordings (plan 4.1).

Sources, made by ~/e10-cx-work/stub (see FINDINGS.md there):
  requests-default.jsonl   first request, default config (9 tools)
  requests-shell.jsonl     first request, shell-only config (exec_command, write_stdin)
  requests-pane1.jsonl     first request, codex_session.codex_config's config
  requests-session.jsonl   8 requests of a scripted shell-only session in a tiny
                           repo: ls, a failing cat, a failing pytest, a sed fix,
                           a passing pytest, a command still running at its
                           yield time, git diff

Also vllm_stream_<case>.sse: vLLM 0.20's Responses event streams for sample
Qwen3-Coder generations, recorded by ~/e10-cx-work/vllm-check/drive_stream.py
(vLLM's real streaming code and qwen3_coder parser, fake engine outputs, CPU),
copied verbatim.

Each fixture line is one request body as Codex sent it, minus per-run ids
(client_metadata, prompt_cache_key) and with the long developer prompts cut
to their first 200 characters. Tool lists and the items after them are kept
exactly.

Run: python3 tests/fixtures/make_codex_fixtures.py [stub_dir] [vllm_streams_dir]
"""

import json
import re
import sys
from pathlib import Path

STUB = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "e10-cx-work" / "stub")
VLLM_STREAMS = Path(sys.argv[2] if len(sys.argv) > 2 else Path.home() / "e10-cx-work" / "vllm-check" / "streams")
STREAM_CASES = ("single", "text_then_call", "two_calls", "malformed", "no_call")
OUT = Path(__file__).resolve().parent / "codex"
TMP = re.compile(r"/tmp/tmp\.[A-Za-z0-9]+")


def clean(body):
    body = {k: v for k, v in body.items() if k not in ("client_metadata", "prompt_cache_key")}
    items = []
    for item in body.get("input") or []:
        item = json.loads(TMP.sub("/testbed", json.dumps(item)))
        if item.get("type") == "message" and item.get("role") == "developer":
            for part in item.get("content") or []:
                if isinstance(part.get("text"), str):
                    part["text"] = part["text"][:200]
        items.append(item)
    body["input"] = items
    return body


def main():
    OUT.mkdir(exist_ok=True)
    for src, dst in (("requests-default.jsonl", "request_default.jsonl"),
                     ("requests-shell.jsonl", "request_shell.jsonl"),
                     ("requests-pane1.jsonl", "request_codex_config.jsonl"),
                     ("requests-session.jsonl", "session_shell.jsonl")):
        bodies = [clean(json.loads(line)["body"]) for line in open(STUB / src)]
        with open(OUT / dst, "w") as f:
            for body in bodies:
                f.write(json.dumps(body, sort_keys=True) + "\n")
        print(f"{dst}: {len(bodies)} requests")
    for case in STREAM_CASES:
        data = (VLLM_STREAMS / f"{case}.sse").read_bytes()
        (OUT / f"vllm_stream_{case}.sse").write_bytes(data)
        print(f"vllm_stream_{case}.sse: {data.count(b'event: ')} events")


if __name__ == "__main__":
    main()
