"""E10 Codex harness made like mini-swe-agent (codex_mini, and its use in
codex_session / codex_agent_server). Offline: no Codex, Docker or network."""

import difflib
import http.client
import json
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "advisor_models" / "swe_smith" / "mini-swe-agent" / "src"))

from advisor_models.swe_smith import codex_mini  # noqa: E402
from advisor_models.swe_smith import codex_session as cs  # noqa: E402
from advisor_models.swe_smith.codex_proxy import format_advice  # noqa: E402
from advisor_models.swe_smith.codex_stream import StreamFixer  # noqa: E402

try:
    from advisor_models.swe_smith import codex_agent_server as srv
except ImportError:  # pragma: no cover
    srv = None

MINI_YAML = ROOT / "advisor_models/swe_smith/mini-swe-agent/src/minisweagent/config/default.yaml"
MINI = yaml.safe_load(MINI_YAML.read_text())["agent"]
WAIT = 5.0


def changed_lines(ours: str, theirs: str):
    """Lines of theirs that ours does not have, and ours that theirs does not."""
    diff = list(difflib.ndiff(theirs.splitlines(), ours.splitlines()))
    return ([l[2:] for l in diff if l.startswith("- ")], [l[2:] for l in diff if l.startswith("+ ")])


class TemplatesTest(unittest.TestCase):
    """Verbatim where nothing is about the action format; edited lines only where it is."""

    def test_observation_is_verbatim(self):
        self.assertEqual(codex_mini.OBSERVATION_TEMPLATE, MINI["action_observation_template"])

    def test_timeout_is_verbatim(self):
        from minisweagent.agents.default import AgentConfig
        self.assertEqual(codex_mini.TIMEOUT_TEMPLATE, AgentConfig.timeout_template)

    def test_system_prompt_edits(self):
        removed, added = changed_lines(codex_mini.SYSTEM_TEMPLATE, MINI["system_template"])
        # the two rules about the bash block, and the example's ```bash block (3 lines)
        self.assertEqual(removed, [
            "Your response must contain exactly ONE bash code block with ONE command (or commands connected with && or ||).",
            "Include a THOUGHT section before your command where you explain your reasoning process.",
            "```bash", "your_command_here", "```"])
        self.assertTrue(all("tool call" in l for l in added))

    def test_task_template_edits(self):
        removed, added = changed_lines(codex_mini.INSTANCE_TEMPLATE, MINI["instance_template"])
        # rule 2, the example action (and its fence lines); a trailing-space line
        self.assertIn("2. The action must be enclosed in triple backticks", removed)
        self.assertIn("2. The action must be one exec_command tool call", added)
        self.assertIn("[exec_command tool call, cmd: ls -la]", added)
        self.assertLessEqual(len([l for l in removed if l.strip()]), 4)

    def test_format_error_edits(self):
        removed, _ = changed_lines(codex_mini.FORMAT_ERROR_TEMPLATE, MINI["format_error_template"])
        self.assertTrue(any("triple backticks" in l for l in removed))
        self.assertTrue(any("TRIPLEBACKTICKSBASH" in l for l in removed))
        self.assertIn("found 2 actions", codex_mini.format_error(2))

    def test_task_message_rendered_like_agent_server(self):
        msg = codex_mini.task_message("the bug", "Linux 6.8.0 #1-Ubuntu x86_64\n")
        self.assertTrue(msg.startswith("Please solve this issue: the bug\n"))
        self.assertIn("<system_information>\nLinux 6.8.0 #1-Ubuntu x86_64\n</system_information>", msg)
        self.assertNotIn("MacOS", msg)
        self.assertIn("MacOS", codex_mini.task_message("x", "Darwin 24 v arm64"))

    def test_observation_short_and_long(self):
        self.assertEqual(codex_mini.observation(0, "a\nb\n"), "<returncode>0</returncode>\n<output>\na\nb\n</output>")
        long = "x" * 4000 + "M" * 4000 + "y" * 6000
        obs = codex_mini.observation(1, long)
        self.assertIn("<warning>", obs)
        self.assertIn("4000 characters elided", obs)
        self.assertIn("<output_head>\n" + "x" * 4000 + "M" * 1000 + "\n</output_head>", obs)

    def test_submission(self):
        self.assertTrue(codex_mini.is_submission("\n COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n"))
        self.assertTrue(codex_mini.is_submission("MINI_SWE_AGENT_FINAL_OUTPUT"))
        self.assertFalse(codex_mini.is_submission("done\nCOMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))
        self.assertFalse(codex_mini.is_submission(""))


def call(cid, cmd):
    return {"type": "function_call", "name": "exec_command", "call_id": cid,
            "arguments": json.dumps({"cmd": cmd, "timeout_ms": 60000, "max_output_tokens": 1000000})}


def result(cid, body, code=0, wall=0.1):
    head = f"Chunk ID: ab12\nWall time: {wall:.4f} seconds\n"
    if code is not None:
        head += f"Process exited with code {code}\n"
    return {"type": "function_call_output", "call_id": cid, "output": head + "Output:\n" + body}


TASK = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "fix it"}]}
DEV = {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "You are Codex"}]}
ENV = {"type": "message", "role": "user",
       "content": [{"type": "input_text", "text": "<environment_context>\n  <cwd>/testbed</cwd>\n</environment_context>"}]}


class StudentViewTest(unittest.TestCase):
    def test_results_as_mini_swe_agent_observations(self):
        items = [DEV, ENV, TASK, call("c1", "ls"), result("c1", "a.py\n"),
                 call("c2", "sleep 99"), result("c2", "partial", code=None, wall=60.01),
                 call("c3", "yes"), result("c3", "y\n", code=143, wall=60.2)]
        view, _ = cs.student_view(items, [], {})
        out = cs.prepare_body({"tools": []}, view, "student")
        msgs = out["input"]
        self.assertEqual(msgs[0]["content"], codex_mini.system_prompt())
        self.assertEqual(msgs[1]["content"], TASK["content"])
        self.assertEqual(msgs[3]["output"], "<returncode>0</returncode>\n<output>\na.py\n</output>")
        self.assertEqual(msgs[5]["output"], codex_mini.timeout_message("sleep 99", "partial"))
        self.assertEqual(msgs[7]["output"], codex_mini.timeout_message("yes", "y\n"))
        # the proxy's own arguments never reach the student
        self.assertNotIn("timeout_ms", json.dumps(msgs))
        self.assertNotIn("_e10_key", json.dumps(out))
        self.assertEqual(out["max_output_tokens"], 8192)
        self.assertEqual(items[4]["output"][:9], "Chunk ID:")  # Codex's items untouched

    def test_codex_own_errors_kept(self):
        items = [TASK, call("c1", "ls"),
                 {"type": "function_call_output", "call_id": "c1", "output": "failed to parse function arguments"}]
        view, _ = cs.student_view(items, [], {})
        self.assertEqual(view[-1]["output"], "failed to parse function arguments")

    def test_advice_on_rewritten_result_goes_after_it(self):
        items = [TASK, call("c1", "ls"), result("c1", "a.py\n")]
        view, _ = cs.student_view(items, [("function_call_output:c1", format_advice("ADV"))], {})
        self.assertEqual(view[-1]["output"],
                         "<returncode>0</returncode>\n<output>\na.py\n</output>\n" + format_advice("ADV"))

    def test_advisor_sees_mini_swe_agent_messages(self):
        items = [DEV, ENV, TASK, call("c1", "ls"), result("c1", "a.py\n")]
        view, _ = cs.student_view(items, [], {})
        msgs = cs.advisor_messages(view)
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant", "user"])
        self.assertEqual(msgs[2]["content"], "```bash\nls\n```")
        self.assertEqual(msgs[3]["content"], "<returncode>0</returncode>\n<output>\na.py\n</output>")


class FormatErrorAndSubmitTest(unittest.TestCase):
    def body(self, items):
        return {"input": items, "tools": [{"type": "function", "name": "exec_command",
                                           "parameters": {"properties": {"cmd": {}}}}]}

    def test_format_error_then_advice_on_it(self):
        st = cs.CodexStepper(step_limit=40)
        st.pause_at = 99  # no pauses in this test
        items = [TASK]
        st.on_request(self.body(items))
        self.assertFalse(st.check_response({"output": [{"type": "message", "role": "assistant"}]}, "I think so."))
        out = st.on_request(self.body(items))  # the proxy asks again: the next step
        self.assertEqual(st.n_requests, 2)
        msgs = out["input"]
        self.assertEqual(msgs[-2], {"role": "assistant", "content": "I think so."})
        self.assertEqual(msgs[-1]["role"], "user")
        self.assertIn("found 0 actions", json.dumps(msgs[-1]))
        # the next advice goes on that format error, the last message the student saw
        st.pause_at = 3
        threading.Thread(target=lambda: st.step("ADV", 5, timeout=WAIT), daemon=True).start()
        out = st.on_request(self.body(items))
        self.assertTrue(out["input"][-1]["content"][-1]["text"].endswith(format_advice("ADV")))
        self.assertEqual(json.dumps(out["input"]).count("advisor specializing"), 1)
        st.finish("teardown")

    def test_one_call_is_fine(self):
        st = cs.CodexStepper()
        st.pause_at = 99
        st.on_request(self.body([TASK]))
        self.assertTrue(st.check_response({"output": [call("c1", "ls")]}))
        self.assertFalse(st.check_response({"output": [call("c1", "ls"), call("c2", "pwd")]}))
        self.assertFalse(st.check_response({"output": [dict(call("c1", "ls"), name="write_stdin")]}))
        self.assertEqual(st.format_errors, 2)

    def test_submission_ends_without_a_step(self):
        st = cs.CodexStepper()
        st.pause_at = 99
        st.on_request(self.body([TASK]))
        items = [TASK, call("c1", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"),
                 result("c1", "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n")]
        self.assertIsNone(st.on_request(self.body(items)))
        s = st.summary()
        self.assertEqual((s["steps"], s["submitted"], s["finish_reason"]), (1, True, "submitted"))


class CodexSettingsTest(unittest.TestCase):
    def test_config_never_compacts_or_cuts_output(self):
        cfg = cs.codex_config(1234)
        self.assertIn("model_context_window = 100000000", cfg)
        self.assertIn("tool_output_token_limit = 1000000", cfg)
        self.assertEqual(cs.CODEX_REQUIREMENTS, "[features]\nunified_exec = false\n")

    def test_fixer_sets_timeout_and_output_cap(self):
        f = StreamFixer(60000, 1000000)
        ev = {"type": "response.output_item.done", "output_index": 0,
              "item": {"type": "function_call", "id": "fc", "call_id": "c", "name": "exec_command",
                       "arguments": '{"cmd": "ls"}'}}
        out = f.feed(f"event: x\ndata: {json.dumps(ev)}\n\n".encode())
        args = json.loads(json.loads(out.split(b"data: ", 1)[1])["item"]["arguments"])
        self.assertEqual(args, {"cmd": "ls", "timeout_ms": 60000, "max_output_tokens": 1000000})


@unittest.skipIf(srv is None, "codex_agent_server imports not available")
class SubmitProxyTest(unittest.TestCase):
    def test_codex_gets_a_final_message(self):
        st = cs.CodexStepper()
        st.pause_at = 99
        st.n_requests, st.n_items_seen = 3, 1
        proxy = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_proxy_handler(st, "http://127.0.0.1:9/v1"))
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        try:
            items = [TASK, call("c1", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"),
                     result("c1", "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n")]
            conn = http.client.HTTPConnection("127.0.0.1", proxy.server_address[1], timeout=WAIT)
            conn.request("POST", "/v1/responses", body=json.dumps({"input": items, "tools": []}),
                         headers={"Content-Type": "application/json"})
            text = conn.getresponse().read().decode()
        finally:
            proxy.shutdown()
            proxy.server_close()
        events = [json.loads(l[5:]) for l in text.splitlines() if l.startswith("data:")]
        self.assertEqual(events[-1]["type"], "response.completed")
        done = [e for e in events if e["type"] == "response.output_item.done"]
        self.assertEqual(done[0]["item"]["type"], "message")
        self.assertTrue(st.submitted)
        self.assertEqual(st.n_requests, 3)


if __name__ == "__main__":
    unittest.main()
