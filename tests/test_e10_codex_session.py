"""Offline tests of codex_session.CodexStepper: the proxy's pausing, advice
placement, the 40-step cap and the tool-list check.

Codex's requests are the real Codex 0.164 bodies in tests/fixtures/codex/
(make_codex_fixtures.py), fed to ``on_request`` from a thread as the proxy's
request handler would; the test plays the env's ``/step`` caller. No GPU,
Docker, Codex or network.

Run: python3 -m unittest discover -s tests -p "test_e10_codex_session.py"
"""

import copy
import json
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from advisor_models.swe_smith import codex_mini
from advisor_models.swe_smith import codex_session as cs
from advisor_models.swe_smith.codex_proxy import ADVICE_WRAPPER, format_advice

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "codex"
ADVICE_HEAD = ADVICE_WRAPPER.split("{advice}")[0]
WAIT = 5.0  # generous bound for anything that should happen at once


def read_jsonl(name):
    return [json.loads(line) for line in (FIXTURES / name).read_text().splitlines()]


def session_bodies():
    return read_jsonl("session_shell.jsonl")


def synthetic_bodies(n):
    """n growing Codex requests: the fixture's first request plus one
    exec_command call and output per later request."""
    first = session_bodies()[0]
    bodies, items = [], list(first["input"])
    for i in range(n):
        body = copy.deepcopy(first)
        body["input"] = copy.deepcopy(items)
        bodies.append(body)
        items += [
            {"type": "function_call", "name": "exec_command", "call_id": f"s{i}",
             "arguments": json.dumps({"cmd": f"echo {i}"})},
            {"type": "function_call_output", "call_id": f"s{i}",
             "output": f"Chunk ID: x\nWall time: 0.0 seconds\nProcess exited with code 0\nOutput:\n{i}\n"},
        ]
    return bodies


class FakeCodex(threading.Thread):
    """Sends the bodies to on_request one after another, as Codex would (it
    waits for each response), then exits."""

    def __init__(self, stepper, bodies, **kw):
        super().__init__(daemon=True)
        self.stepper, self.bodies, self.kw = stepper, bodies, kw
        self.sent = []          # (request number, body returned or None, time returned)
        self.started_at = []

    def run(self):
        for n, body in enumerate(self.bodies, start=1):
            self.started_at.append(time.time())
            out = self.stepper.on_request(body, **self.kw)
            self.sent.append((n, out, time.time()))
            if out is None:
                break
        self.stepper.finish("exit")


def advice_count(obj, text=None):
    s = json.dumps(obj)
    return s.count(json.dumps(text)[1:-1]) if text else s.count(json.dumps(ADVICE_HEAD)[1:-1])


class PausingTest(unittest.TestCase):
    def test_first_request_waits_for_advice(self):
        st = cs.CodexStepper()
        codex = FakeCodex(st, session_bodies())
        codex.start()
        time.sleep(0.2)
        self.assertEqual(codex.sent, [], "request 1 went to the model before any advice")
        self.assertEqual(st.paused_n, 1)
        res = st.step("look at calc.py", max_steps=5, timeout=WAIT)
        self.assertFalse(res["terminated"])
        self.assertNotIn("error", res)
        self.assertEqual(res["total_steps"], 5)
        self.assertEqual(st.paused_n, 6)
        self.assertEqual([n for n, _, _ in codex.sent], [1, 2, 3, 4, 5])
        res = st.step("run the tests", max_steps=5, timeout=WAIT)
        codex.join(WAIT)
        self.assertTrue(res["terminated"])
        self.assertEqual([n for n, out, _ in codex.sent if out is not None], list(range(1, 9)))
        self.assertEqual(st.summary()["advice_delivered"], 2)

    def test_step_before_codex_starts(self):
        st = cs.CodexStepper()
        result = {}
        caller = threading.Thread(target=lambda: result.update(st.step("hi", 5, timeout=WAIT)), daemon=True)
        caller.start()
        time.sleep(0.2)
        codex = FakeCodex(st, session_bodies())
        codex.start()
        caller.join(WAIT)
        self.assertEqual(result["total_steps"], 5)
        st.finish("teardown")
        codex.join(WAIT)

    def test_keepalives_while_held(self):
        st = cs.CodexStepper()
        calls = {"pause": 0, "keepalive": 0}

        def on_pause():
            calls["pause"] += 1

        def keepalive():
            calls["keepalive"] += 1

        codex = FakeCodex(st, session_bodies()[:1], on_pause=on_pause, keepalive=keepalive, keepalive_s=0.05)
        codex.start()
        time.sleep(0.4)
        self.assertEqual(calls["pause"], 1)
        self.assertGreaterEqual(calls["keepalive"], 3)
        st.step("x", 5, timeout=WAIT)
        codex.join(WAIT)
        n = calls["keepalive"]
        time.sleep(0.2)
        self.assertEqual(calls["keepalive"], n, "keep-alives continued after the advice came")

    def test_non_pause_requests_are_not_held(self):
        st = cs.CodexStepper()
        calls = {"pause": 0}
        codex = FakeCodex(st, session_bodies(), on_pause=lambda: calls.__setitem__("pause", calls["pause"] + 1))
        codex.start()
        st.step("a", max_steps=5, timeout=WAIT)
        # requests 2..5 were answered without a pause; request 6 is the next pause
        self.assertEqual(calls["pause"], 2)
        st.finish("teardown")
        codex.join(WAIT)

    def test_finish_releases_a_held_request(self):
        st = cs.CodexStepper()
        codex = FakeCodex(st, session_bodies())
        codex.start()
        time.sleep(0.1)
        st.finish("teardown")
        codex.join(WAIT)
        self.assertFalse(codex.is_alive())
        self.assertEqual(codex.sent, [(1, None, codex.sent[0][2])])
        res = st.step("late", 5, timeout=WAIT)
        self.assertTrue(res["terminated"])
        self.assertEqual(res["observation"], "")

    def test_step_timeout_is_a_session_error(self):
        st = cs.CodexStepper()
        res = st.step("nobody home", 5, timeout=0.2)
        self.assertTrue(res["terminated"])
        self.assertIn("did not reach advice turn 1", res["error"])
        self.assertEqual(st.on_request(session_bodies()[0]), None)

    def test_slow_steps_time_out(self):
        st = cs.CodexStepper()
        bodies = session_bodies()

        class Slow(FakeCodex):
            def run(self):
                self.stepper.on_request(bodies[0])
                time.sleep(1.0)  # the student's model call never comes back in time
        Slow(st, bodies).start()
        time.sleep(0.1)
        res = st.step("a", 5, timeout=0.5)
        self.assertTrue(res["terminated"])
        self.assertIn("took longer than", res["error"])


class AdviceTest(unittest.TestCase):
    def run_session(self, advices, max_steps=5):
        st = cs.CodexStepper(model="student")
        codex = FakeCodex(st, session_bodies())
        codex.start()
        results = [st.step(a, max_steps, timeout=WAIT) for a in advices]
        st.finish("teardown")
        codex.join(WAIT)
        return st, codex, results

    def test_advice_goes_on_the_last_item_of_the_paused_request(self):
        _, codex, _ = self.run_session(["ADV-ONE", "ADV-TWO"])
        out1 = codex.sent[0][1]
        task = out1["input"][-1]
        self.assertEqual(task["role"], "user")
        self.assertEqual(task["content"][0]["text"], "fix add")
        self.assertEqual(task["content"][-1]["text"], "\n" + format_advice("ADV-ONE"))
        self.assertEqual(advice_count(out1), 1)

        out6 = codex.sent[5][1]
        last = out6["input"][-1]
        self.assertEqual((last["type"], last["call_id"]), ("function_call_output", "call_04"))
        self.assertTrue(last["output"].endswith("\n" + format_advice("ADV-TWO")))
        self.assertEqual(advice_count(out6, "ADV-ONE"), 1)
        self.assertEqual(advice_count(out6, "ADV-TWO"), 1)

    def test_advice_is_reapplied_on_every_later_request(self):
        _, codex, _ = self.run_session(["ADV-ONE", "ADV-TWO"])
        for n, out, _ in codex.sent:
            if out is None:
                continue
            self.assertEqual(advice_count(out, "ADV-ONE"), 1, f"request {n}")
            self.assertEqual(advice_count(out, "ADV-TWO"), 1 if n >= 6 else 0, f"request {n}")
            # always on the task message, never moved (input[1]: mini-swe-agent's
            # system prompt, then the task; Codex's environment_context left out)
            self.assertEqual(out["input"][1]["content"][0]["text"], "fix add")
            self.assertIn("ADV-ONE", json.dumps(out["input"][1]))

    def test_codex_bodies_are_not_modified(self):
        bodies = session_bodies()
        pristine = copy.deepcopy(bodies)
        st = cs.CodexStepper()
        codex = FakeCodex(st, bodies)
        codex.start()
        st.step("ADV", 5, timeout=WAIT)
        st.finish("teardown")
        codex.join(WAIT)
        self.assertEqual(bodies, pristine)

    def test_empty_advice_still_wrapped(self):
        _, codex, _ = self.run_session([""])
        self.assertEqual(advice_count(codex.sent[0][1]), 1)
        self.assertEqual(codex.sent[0][1]["input"][-1]["content"][-1]["text"], "\n" + format_advice(""))

    def test_observation_and_features(self):
        _, _, results = self.run_session(["ADV-ONE"])
        res = results[0]
        obs = res["observation"]
        # build_advisor_observation's window: the last 10 messages, i.e. the
        # five calls and outputs since the advice; no Codex system prompt.
        self.assertTrue(obs.startswith("## Most Recent Agent Actions and Observations (last 10 messages)"))
        # mini-swe-agent's view: the call as a bash block, the result as its observation
        self.assertIn("[assistant]: ```bash\nls\n```", obs)
        self.assertIn("<returncode>0</returncode>", obs)
        self.assertIn("2 passed in", obs)
        self.assertNotIn("You are Codex", obs)
        self.assertNotIn("sleep 3", obs)  # step 6 has not run yet
        feats = res["features"]
        self.assertEqual(feats["raw"]["steps_used"], 5)
        self.assertEqual(feats["raw"]["advice_turn"], 1)
        self.assertTrue(feats["raw"]["tests_run"])
        self.assertEqual(feats["raw"]["failing_tests"], 0)
        for key in ("cost", "rolling_summary", "last_summarized_step"):
            self.assertIn(key, res)

    def test_apply_advice_on_item_without_text(self):
        items = [{"type": "message", "role": "user", "content": "task"},
                 {"type": "function_call", "name": "exec_command", "call_id": "c1", "arguments": "{}"}]
        out, lost = cs.apply_advice(items, [("function_call@1", "ADV")])
        self.assertEqual(lost, 0)
        self.assertEqual(len(out), 3)
        self.assertEqual(out[2], {"type": "message", "role": "user",
                                  "content": [{"type": "input_text", "text": "ADV"}]})
        self.assertEqual(len(items), 2)

    def test_apply_advice_counts_lost_advice(self):
        items = [{"type": "message", "role": "user", "content": "task"}]
        out, lost = cs.apply_advice(items, [("message@0", "A"), ("function_call_output:gone", "B")])
        self.assertEqual(lost, 1)
        self.assertEqual(out[0]["content"], "task\nA")


class CapTest(unittest.TestCase):
    def test_arm_a_runs_forty_steps_then_refuses(self):
        st = cs.CodexStepper()
        codex = FakeCodex(st, synthetic_bodies(45))
        codex.start()
        res = st.step("", 40, timeout=WAIT)
        codex.join(WAIT)
        self.assertTrue(res["terminated"])
        self.assertTrue(st.cap_hit)
        self.assertEqual(res["total_steps"], 40)
        answered = [n for n, out, _ in codex.sent if out is not None]
        self.assertEqual(answered, list(range(1, 41)))
        self.assertEqual(codex.sent[-1][:2], (41, None))
        self.assertEqual(st.summary()["steps"], 40)
        self.assertTrue(st.summary()["cap_hit"])

    def test_small_cap(self):
        st = cs.CodexStepper(step_limit=3)
        codex = FakeCodex(st, synthetic_bodies(6))
        codex.start()
        res = st.step("go", 5, timeout=WAIT)
        codex.join(WAIT)
        self.assertTrue(res["terminated"])
        self.assertEqual(res["total_steps"], 3)
        self.assertEqual(codex.sent[-1][:2], (4, None))

    def test_eight_advice_turns_of_five(self):
        st = cs.CodexStepper()
        codex = FakeCodex(st, synthetic_bodies(45))
        codex.start()
        totals = [st.step(f"a{k}", 5, timeout=WAIT)["total_steps"] for k in range(8)]
        codex.join(WAIT)
        self.assertEqual(totals, [5, 10, 15, 20, 25, 30, 35, 40])
        self.assertTrue(st.cap_hit)
        res = st.step("a8", 5, timeout=WAIT)
        self.assertTrue(res["terminated"])
        self.assertEqual(st.summary()["advice_delivered"], 8)


class ToolCheckTest(unittest.TestCase):
    def first(self, name):
        return read_jsonl(name)[0]

    def test_shell_config_request_is_accepted_and_cut(self):
        logs = []
        st = cs.CodexStepper(log_fn=logs.append)
        body = self.first("request_shell.jsonl")
        threading.Thread(target=lambda: st.step("a", 5, timeout=WAIT), daemon=True).start()
        out = st.on_request(body)
        self.assertIsNotNone(out)
        self.assertEqual([t["name"] for t in out["tools"]], ["exec_command"])
        params = out["tools"][0]["parameters"]
        self.assertEqual(sorted(params["properties"]), ["cmd", "workdir"])
        self.assertEqual(params["required"], ["cmd"])
        self.assertFalse(params["additionalProperties"])
        self.assertEqual(logs[0]["type"], "codex_settings")
        self.assertEqual(logs[0]["offered_tools"], ["exec_command", "write_stdin"])
        self.assertEqual(logs[0]["tools_sent"], ["exec_command"])
        self.assertEqual(st.summary()["offered_tools"], ["exec_command", "write_stdin"])
        # Codex's own tool list is left as it was
        self.assertEqual(len(body["tools"][0]["parameters"]["properties"]), 10)
        st.finish("teardown")

    def test_default_config_request_is_cut_to_the_shell_tool(self):
        logs = []
        st = cs.CodexStepper(log_fn=logs.append)
        threading.Thread(target=lambda: st.step("a", 5, timeout=WAIT), daemon=True).start()
        out = st.on_request(self.first("request_default.jsonl"))
        self.assertEqual([t["name"] for t in out["tools"]], ["exec_command"])
        self.assertEqual(len(logs[0]["offered_tools"]), 9)
        st.finish("teardown")

    def test_session_fails_without_the_shell_tool(self):
        for tools in ([], None,
                      [{"type": "function", "name": "shell_command", "parameters": {}}],
                      [{"type": "function", "name": "write_stdin", "parameters": {}},
                       {"type": "custom", "name": "apply_patch"}]):
            logs = []
            st = cs.CodexStepper(log_fn=logs.append)
            body = self.first("request_shell.jsonl")
            body["tools"] = tools
            self.assertIsNone(st.on_request(body), tools)
            self.assertIn("did not offer the shell tool", st.error)
            self.assertTrue(st.finished)
            self.assertEqual([e["type"] for e in logs], ["codex_settings", "error"])
            self.assertTrue(st.step("a", 5, timeout=WAIT)["terminated"])

    def test_tool_list_checked_on_first_request_only(self):
        st = cs.CodexStepper()
        bodies = session_bodies()
        codex = FakeCodex(st, bodies[:3])
        bodies[1]["tools"] = []  # would fail if checked again
        codex.start()
        st.step("a", 5, timeout=WAIT)
        codex.join(WAIT)
        self.assertIsNone(st.error)

    def test_previous_response_id_fails(self):
        st = cs.CodexStepper()
        body = self.first("request_shell.jsonl")
        body["previous_response_id"] = "resp_1"
        self.assertIsNone(st.on_request(body))
        self.assertIn("previous_response_id", st.error)

    def test_prepare_body_fields(self):
        body = self.first("request_shell.jsonl")
        self.assertEqual(body["reasoning"], {"effort": "medium"})
        self.assertTrue(body["parallel_tool_calls"])
        out = cs.prepare_body(body, body["input"], "student")
        self.assertEqual(out["model"], "student")
        self.assertFalse(out["parallel_tool_calls"])
        self.assertNotIn("reasoning", out)
        self.assertNotIn("include", out)  # it held only reasoning.encrypted_content
        for key in ("stream", "store", "tool_choice", "text"):
            self.assertEqual(out[key], body[key])
        body["include"] = ["reasoning.encrypted_content", "message.output_text.logprobs"]
        self.assertEqual(cs.prepare_body(body, [], "m")["include"], ["message.output_text.logprobs"])

    def test_disallowed_calls_in_responses_are_counted(self):
        st = cs.CodexStepper()
        st.record_response({"usage": {"output_tokens": 7}, "output": [
            {"type": "function_call", "name": "exec_command"},
            {"type": "function_call", "name": "write_stdin"},
            {"type": "function_call", "name": "apply_patch"},
        ]}, ok=True)
        st.record_response(None, ok=False)
        s = st.summary()
        self.assertEqual((s["disallowed_calls"], s["output_tokens"], s["responses_ok"], s["failed_requests"]),
                         (2, 7, 1, 1))
        self.assertIn("model request failed", st.exit_error(0, [], False))


class StudentInputTest(unittest.TestCase):
    """prepare_body's reshaping for Qwen3-Coder under vLLM 0.20
    (~/e10-cx-work/vllm-check/FINDINGS.md, section 2)."""

    def test_codex_prompt_replaced_by_mini_swe_agents(self):
        body = read_jsonl("request_codex_config.jsonl")[0]
        self.assertEqual([i.get("role") for i in body["input"]], ["developer", "developer", "user", "user"])
        out = cs.prepare_body(body, body["input"], "student")["input"]
        # Codex's prompt, skills/permissions block and environment_context are gone
        self.assertEqual([i.get("role") for i in out], ["system", "user"])
        self.assertEqual(out[0]["content"], codex_mini.system_prompt())
        self.assertEqual(out[1], body["input"][3])
        self.assertNotIn("Codex", json.dumps(out))
        self.assertNotIn("environment_context", json.dumps(out))

    def test_later_developer_message_dropped(self):
        items = [{"type": "message", "role": "developer", "content": "D"},
                 {"type": "message", "role": "user", "content": "task"},
                 {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "later"}]}]
        out = cs.student_input(items)
        self.assertEqual([i["role"] for i in out], ["system", "user"])
        self.assertEqual(out[1]["content"], "task")

    def test_calls_become_assistant_tool_calls(self):
        body = session_bodies()[-1]
        out = cs.student_input(body["input"])
        turns = [i for i in out if i.get("role") == "assistant"]
        calls = [i for i in body["input"] if i["type"] == "function_call"]
        self.assertEqual(len(turns), len(calls))
        for turn, call in zip(turns, calls):
            self.assertEqual(turn["content"], "")
            self.assertEqual(turn["tool_calls"], [{"id": call["call_id"], "type": "function",
                                                   "function": {"name": "exec_command",
                                                                "arguments": call["arguments"]}}])
        outputs = [i for i in out if i.get("type") == "function_call_output"]
        self.assertEqual([o["call_id"] for o in outputs], [c["call_id"] for c in calls])

    def test_text_and_call_are_one_turn_and_empty_messages_drop(self):
        call = {"type": "function_call", "name": "exec_command", "call_id": "c1", "arguments": '{"cmd": "ls"}'}
        out_item = {"type": "function_call_output", "call_id": "c1", "output": "x"}
        text = {"type": "message", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": "Let me look."}]}
        empty = {"type": "message", "role": "assistant", "status": "completed", "content": []}
        user = {"type": "message", "role": "user", "content": "task"}
        self.assertEqual(cs.student_input([user, text, call, out_item])[2],
                         {"role": "assistant", "content": "Let me look.",
                          "tool_calls": [{"id": "c1", "type": "function",
                                          "function": {"name": "exec_command", "arguments": '{"cmd": "ls"}'}}]})
        out = cs.student_input([user, empty, call, out_item])
        self.assertEqual(len(out), 4)
        self.assertEqual(out[2]["content"], "")
        self.assertEqual(len(out[2]["tool_calls"]), 1)
        # a reply with no call stays a plain assistant turn; an empty one goes
        self.assertEqual(cs.student_input([user, text])[2], {"role": "assistant", "content": "Let me look."})
        self.assertEqual(cs.student_input([user, empty])[1:], [user])

    def test_malformed_arguments_made_parseable(self):
        for raw in ('{"cmd": "ls"', "not json", "[1, 2]", "", None):
            items = [{"type": "function_call", "name": "exec_command", "call_id": "c", "arguments": raw}]
            args = cs.student_input(items)[1]["tool_calls"][0]["function"]["arguments"]
            parsed = json.loads(args)
            self.assertIsInstance(parsed, dict, raw)
            if raw not in (None,):
                self.assertEqual(parsed, {"invalid_arguments": raw}, raw)
        self.assertEqual(cs._tool_arguments(None), "{}")
        self.assertEqual(cs._tool_arguments('{"cmd": "ls"}'), '{"cmd": "ls"}')

    def test_reasoning_items_dropped(self):
        items = [{"type": "message", "role": "user", "content": "t"},
                 {"type": "reasoning", "id": "r", "summary": [], "encrypted_content": "xx"},
                 {"type": "function_call", "name": "exec_command", "call_id": "c", "arguments": "{}"}]
        out = cs.student_input(items)
        self.assertEqual([i.get("type", i.get("role")) for i in out], ["message", "message", "assistant"])

    def test_codex_items_not_modified(self):
        body = session_bodies()[-1]
        pristine = copy.deepcopy(body)
        cs.prepare_body(body, body["input"], "student")
        self.assertEqual(body, pristine)

    def test_advice_survives_reshaping(self):
        body = session_bodies()[5]
        items, _ = cs.apply_advice(body["input"], [("message@3", format_advice("A1")),
                                                    ("function_call_output:call_04", format_advice("A2"))])
        out = cs.prepare_body(body, items, "student")["input"]
        self.assertEqual(json.dumps(out).count("advisor specializing"), 2)
        self.assertTrue(out[1]["content"][-1]["text"].endswith(format_advice("A1")))
        self.assertTrue(out[-1]["output"].endswith(format_advice("A2")))


class ExitErrorTest(unittest.TestCase):
    def test_e7_infrastructure_checks(self):
        st = cs.CodexStepper()
        self.assertIn("no successful model response", st.exit_error(0, [], False))
        st.record_response({"usage": {"output_tokens": 3}, "output": []}, ok=True)
        self.assertIsNone(st.exit_error(0, [], False))
        self.assertIn("Codex turn failed", st.exit_error(1, ["stream closed"], False))
        self.assertIn("time limit", st.exit_error(0, [], True))
        st.cap_hit = True
        self.assertIsNone(st.exit_error(1, ["aborted at cap"], False))


class ConfigTest(unittest.TestCase):
    def test_codex_config(self):
        cfg = cs.codex_config(8123, model="student", context_window=32768)
        self.assertIn('base_url = "http://127.0.0.1:8123/v1"', cfg)
        self.assertIn('wire_api = "responses"', cfg)
        self.assertIn("model_context_window = 32768", cfg)
        self.assertIn('web_search = "disabled"', cfg)
        for name in ("multi_agent", "goals", "view_image", "sleep_tool", "apps"):
            self.assertIn(f"{name} = false", cfg)
        try:
            import tomllib
        except ImportError:  # pragma: no cover - python < 3.11
            return
        parsed = tomllib.loads(cfg)
        self.assertEqual(parsed["model_provider"], "e10cx")
        self.assertEqual(parsed["model_providers"]["e10cx"]["request_max_retries"], 0)


if __name__ == "__main__":
    unittest.main()


class InjectedArgsTest(unittest.TestCase):
    """The proxy's timeout_ms never reaches the student's view of its history."""

    def test_timeout_removed_from_past_calls(self):
        self.assertEqual(json.loads(cs._tool_arguments('{"cmd": "ls", "timeout_ms": 60000}')), {"cmd": "ls"})
        self.assertEqual(cs._tool_arguments('{"cmd": "ls"}'), '{"cmd": "ls"}')

    def test_timeout_param_not_offered(self):
        tools = [{"type": "function", "name": "exec_command", "parameters": {
            "type": "object", "properties": {"cmd": {}, "workdir": {}, "timeout_ms": {}}, "required": ["cmd"]}}]
        self.assertEqual(set(cs.filter_tools(tools)[0]["parameters"]["properties"]), {"cmd", "workdir"})
