"""E10 Codex harness: fixes to vLLM 0.20's Responses event stream, applied by
the session proxy on the way back to Codex.

Codex 0.164 builds its history from the ``response.output_item.done`` items
of the stream (it ignores ``response.completed``'s output). vLLM 0.20's
streaming path for a tool-parser model (serving.py,
``_process_simple_streaming_events``), driven on CPU with the real
qwen3_coder parser (~/e10-cx-work/vllm-check/FINDINGS.md, section 3):

  1. Text before a tool call: the message item is closed with empty content
     (``output_text.done`` text "", ``output_item.done`` content []), so the
     student's own words never reach Codex's history (FINDINGS 3.2). The fixer
     fills them in from the item's ``output_text.delta`` events.
  2. Two or more tool calls: vLLM streams them all, whatever
     ``parallel_tool_calls`` says, and Codex runs them all in one step
     (FINDINGS 3.3). mini-swe-agent takes exactly one action per step, so the
     fixer drops every function call after the first: all of its events.
  3. Command timeout: ``exec_command`` calls get ``timeout_ms`` (the harness's
     60 s, mini-swe-agent's) in the ``output_item.done`` item Codex runs, so
     Codex's one-shot exec kills a command after 60 s instead of its 10 s
     default (``codex_session.COMMAND_TIMEOUT_MS`` explains), and a large
     ``max_output_tokens`` so Codex does not cut the output
     (``codex_session.COMMAND_MAX_OUTPUT_TOKENS``).

Everything else passes through byte for byte. ``StreamFixer`` works on
whole SSE events (split on a blank line), so it is fed raw chunks in any
sizes. Pure Python, unit-tested offline.
"""

import json
from typing import Any, Dict, List, Optional, Set


TIMEOUT_TOOLS = ("exec_command",)


class StreamFixer:
    def __init__(self, command_timeout_ms: Optional[int] = None,
                 command_max_output_tokens: Optional[int] = None) -> None:
        self.command_timeout_ms = command_timeout_ms
        self.command_max_output_tokens = command_max_output_tokens
        self.timeouts_set = 0
        self._buf = b""
        self._text: Dict[str, str] = {}        # message item id -> streamed text
        self._seen_call = False
        self._dropped_items: Set[str] = set()
        self._dropped_indexes: Set[int] = set()
        self.dropped_calls = 0
        self.filled_messages = 0

    # ------------------------------------------------------------ public

    @property
    def text(self) -> str:
        """The reply's own words: every message item's streamed text."""
        return "".join(self._text.values())

    def feed(self, chunk: bytes) -> bytes:
        """Bytes to pass on to Codex for this chunk (whole events only)."""
        # Normalized on the whole buffer: a "\r\n" can be split across chunks.
        self._buf = (self._buf + chunk).replace(b"\r\n", b"\n")
        out = []
        while b"\n\n" in self._buf:
            raw, self._buf = self._buf.split(b"\n\n", 1)
            fixed = self._event(raw)
            if fixed is not None:
                out.append(fixed + b"\n\n")
        return b"".join(out)

    def finish(self) -> bytes:
        """Whatever is left once the upstream stream has ended."""
        rest, self._buf = self._buf, b""
        if not rest.strip():
            return rest
        fixed = self._event(rest)
        return b"" if fixed is None else fixed + b"\n\n"

    # ------------------------------------------------------------ events

    def _event(self, raw: bytes) -> Optional[bytes]:
        data_lines = [line[5:].strip() for line in raw.split(b"\n") if line.startswith(b"data:")]
        if not data_lines:
            return raw  # comments (": keepalive") and anything else
        try:
            event = json.loads(b"\n".join(data_lines))
        except ValueError:
            return raw
        if not isinstance(event, dict):
            return raw
        changed = self._fix(event)
        if changed is None:
            return None
        if not changed:
            return raw
        name = event.get("type", "message")
        return f"event: {name}\ndata: {json.dumps(event, separators=(',', ':'))}".encode()

    def _drop(self, event: Dict[str, Any]) -> bool:
        item = event.get("item") or {}
        return (item.get("id") in self._dropped_items or event.get("item_id") in self._dropped_items
                or (event.get("output_index") in self._dropped_indexes and "output_index" in event))

    def _fix(self, event: Dict[str, Any]) -> Optional[bool]:
        """None to drop the event, True if it was changed, False if not."""
        etype = event.get("type", "")
        item = event.get("item") if isinstance(event.get("item"), dict) else None

        if etype == "response.output_item.added" and item and item.get("type") == "function_call":
            if self._seen_call:
                self._dropped_items.add(item.get("id"))
                if isinstance(event.get("output_index"), int):
                    self._dropped_indexes.add(event["output_index"])
                self.dropped_calls += 1
                return None
            self._seen_call = True
            return False
        if self._drop(event):
            return None

        if etype == "response.output_text.delta" and isinstance(event.get("delta"), str):
            key = event.get("item_id")
            self._text[key] = self._text.get(key, "") + event["delta"]
            return False
        if etype == "response.output_text.done" and not event.get("text") and self._text.get(event.get("item_id")):
            event["text"] = self._text[event["item_id"]]
            return True
        if etype == "response.content_part.done" and isinstance(event.get("part"), dict):
            part = event["part"]
            text = self._text.get(event.get("item_id"))
            if part.get("type") == "output_text" and not part.get("text") and text:
                part["text"] = text
                return True
            return False
        if (etype == "response.output_item.done" and item and item.get("type") == "function_call"
                and item.get("name") in TIMEOUT_TOOLS and self.command_timeout_ms is not None):
            if self._set_timeout(item):
                self.timeouts_set += 1
                return True
            return False
        if etype == "response.output_item.done" and item and item.get("type") == "message":
            text = self._text.get(item.get("id"))
            if text and not _has_text(item.get("content")):
                item["content"] = [{"type": "output_text", "text": text, "annotations": [], "logprobs": []}]
                self.filled_messages += 1
                return True
            return False
        return False


    def _set_timeout(self, holder: Dict[str, Any]) -> bool:
        """Put timeout_ms (and max_output_tokens) into holder["arguments"];
        False if unchanged or not a JSON object.

        Malformed arguments are left alone: Codex answers them with a parse error.
        """
        raw = holder.get("arguments")
        try:
            args = json.loads(raw) if isinstance(raw, str) else None
        except ValueError:
            return False
        if not isinstance(args, dict):
            return False
        want = {"timeout_ms": self.command_timeout_ms}
        if self.command_max_output_tokens is not None:
            want["max_output_tokens"] = self.command_max_output_tokens
        if all(args.get(k) == v for k, v in want.items()):
            return False
        args.update(want)
        holder["arguments"] = json.dumps(args)
        return True


def _has_text(content: Any) -> bool:
    if isinstance(content, str):
        return bool(content)
    if isinstance(content, list):
        return any(isinstance(p, dict) and p.get("text") for p in content)
    return False
