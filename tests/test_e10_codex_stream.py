"""Offline tests of codex_stream.StreamFixer on vLLM 0.20's own event streams.

The fixtures tests/fixtures/codex/vllm_stream_*.sse were produced by vLLM's
real Responses streaming code and qwen3_coder parser on sample Qwen3-Coder
generations (fake engine outputs, CPU; make_codex_fixtures.py). Codex 0.164
builds its history from the output_item.done items, so those are what the
fixes must get right. No GPU, Docker or network.

Run: python3 -m unittest discover -s tests -p "test_e10_codex_stream.py"
"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from advisor_models.swe_smith.codex_stream import StreamFixer
from advisor_models.swe_smith.codex_proxy import _completed_response

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "codex"


def stream(case):
    return (FIXTURES / f"vllm_stream_{case}.sse").read_bytes()


def fix(raw, size=None):
    f = StreamFixer()
    if size is None:
        out = f.feed(raw) + f.finish()
    else:
        out = b"".join(f.feed(raw[i:i + size]) for i in range(0, len(raw), size)) + f.finish()
    return f, out


def events(raw):
    out = []
    for block in raw.decode().split("\n\n"):
        data = [line[5:].strip() for line in block.split("\n") if line.startswith("data:")]
        if data:
            out.append(json.loads("\n".join(data)))
    return out


def done_items(raw):
    return [e["item"] for e in events(raw) if e["type"] == "response.output_item.done"]


class PassThroughTest(unittest.TestCase):
    def test_streams_needing_no_fix_are_unchanged(self):
        for case in ("single", "malformed", "no_call"):
            for size in (None, 1, 7, 4096):
                f, out = fix(stream(case), size)
                self.assertEqual(out, stream(case), (case, size))
                self.assertEqual((f.dropped_calls, f.filled_messages), (0, 0))

    def test_comments_and_unknown_events_pass(self):
        raw = b": keepalive\n\nevent: x\ndata: not json\n\n" + stream("single")
        self.assertEqual(fix(raw, 5)[1], raw)

    def test_crlf_and_trailing_partial_event(self):
        raw = stream("single").replace(b"\n", b"\r\n")
        f, out = fix(raw[:-4], 11)  # upstream cut before the final blank line
        self.assertEqual(out, stream("single"))


class TextBeforeCallTest(unittest.TestCase):
    def test_vllm_leaves_the_message_empty(self):
        items = done_items(stream("text_then_call"))
        self.assertEqual(items[0]["type"], "message")
        self.assertEqual(items[0]["content"], [])
        # what the student wrote is only in the deltas and in response.completed
        completed = _completed_response(stream("text_then_call").decode())
        self.assertEqual(completed["output"][0]["content"][0]["text"], "I'll look at the file first.\n\n")

    def test_message_filled_from_deltas(self):
        for size in (None, 1, 13):
            f, out = fix(stream("text_then_call"), size)
            self.assertEqual(f.filled_messages, 1)
            msg, call = done_items(out)
            self.assertEqual(msg["content"][0]["type"], "output_text")
            self.assertEqual(msg["content"][0]["text"], "I'll look at the file first.\n\n")
            self.assertEqual(msg["id"], done_items(stream("text_then_call"))[0]["id"])
            self.assertEqual(call["type"], "function_call")
            self.assertEqual(json.loads(call["arguments"]), {"cmd": "cat calc.py"})
            evs = {e["type"]: e for e in events(out)}
            self.assertEqual(evs["response.output_text.done"]["text"], "I'll look at the file first.\n\n")
            self.assertEqual(evs["response.content_part.done"]["part"]["text"], "I'll look at the file first.\n\n")

    def test_only_the_empty_events_change(self):
        _, out = fix(stream("text_then_call"))
        before, after = events(stream("text_then_call")), events(out)
        self.assertEqual(len(before), len(after))
        changed = [b["type"] for b, a in zip(before, after) if a != b]
        self.assertEqual(changed, ["response.output_text.done", "response.content_part.done",
                                   "response.output_item.done"])

    def test_non_empty_message_untouched(self):
        f, out = fix(stream("no_call"))
        self.assertEqual(f.filled_messages, 0)
        self.assertEqual(done_items(out)[0]["content"][0]["text"], "The fix is complete: add() now returns a + b.")


class TwoCallsTest(unittest.TestCase):
    def test_vllm_streams_both(self):
        calls = [i for i in done_items(stream("two_calls")) if i["type"] == "function_call"]
        self.assertEqual([json.loads(c["arguments"])["cmd"] for c in calls], ["ls", "git status"])

    def test_second_call_dropped_entirely(self):
        second = [i for i in done_items(stream("two_calls"))][1]
        for size in (None, 1, 29):
            f, out = fix(stream("two_calls"), size)
            self.assertEqual(f.dropped_calls, 1)
            calls = [i for i in done_items(out) if i["type"] == "function_call"]
            self.assertEqual([json.loads(c["arguments"])["cmd"] for c in calls], ["ls"])
            for e in events(out):
                self.assertNotEqual((e.get("item") or {}).get("id"), second["id"])
                self.assertNotEqual(e.get("item_id"), second["id"])
            types = [e["type"] for e in events(out)]
            self.assertEqual(types.count("response.output_item.added"), 1)
            self.assertEqual(types.count("response.function_call_arguments.done"), 1)
            self.assertEqual(types[-1], "response.completed")

    def test_completed_event_kept_as_vllm_sent_it(self):
        _, out = fix(stream("two_calls"))
        self.assertEqual(_completed_response(out.decode()), _completed_response(stream("two_calls").decode()))


if __name__ == "__main__":
    unittest.main()


class CommandTimeoutTest(unittest.TestCase):
    """exec_command calls get timeout_ms in the item Codex runs."""

    def run_fixer(self, events, timeout_ms=60000):
        f = StreamFixer(timeout_ms)
        raw = b"".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in events)
        out = f.feed(raw) + f.finish()
        got = [json.loads(chunk.split(b"data: ", 1)[1]) for chunk in out.split(b"\n\n") if b"data: " in chunk]
        return f, got

    def call_done(self, args, name="exec_command"):
        return {"type": "response.output_item.done", "output_index": 0,
                "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": name,
                         "arguments": args, "status": "completed"}}

    def test_timeout_added(self):
        f, got = self.run_fixer([self.call_done('{"cmd": "pytest -q"}')])
        self.assertEqual(json.loads(got[0]["item"]["arguments"]), {"cmd": "pytest -q", "timeout_ms": 60000})
        self.assertEqual(f.timeouts_set, 1)

    def test_student_timeout_overridden(self):
        _, got = self.run_fixer([self.call_done('{"cmd": "sleep 99", "timeout_ms": 1000}')])
        self.assertEqual(json.loads(got[0]["item"]["arguments"])["timeout_ms"], 60000)

    def test_malformed_arguments_left_alone(self):
        f, got = self.run_fixer([self.call_done('{"cmd": "ls"')])
        self.assertEqual(got[0]["item"]["arguments"], '{"cmd": "ls"')
        self.assertEqual(f.timeouts_set, 0)

    def test_other_tools_and_no_timeout_untouched(self):
        _, got = self.run_fixer([self.call_done('{"x": 1}', name="write_stdin")])
        self.assertEqual(got[0]["item"]["arguments"], '{"x": 1}')
        _, got = self.run_fixer([self.call_done('{"cmd": "ls"}')], timeout_ms=None)
        self.assertEqual(got[0]["item"]["arguments"], '{"cmd": "ls"}')
