"""Offline tests of codex_features: E10's six features from Codex shell calls.

Uses tests/fixtures/codex/session_shell.jsonl, eight real Codex 0.164 requests
of a scripted session in a tiny repo (make_codex_fixtures.py): ls, a failing
cat, a failing pytest, a sed fix, a passing pytest, a command still running
at its yield time, git diff. No GPU, Docker or network.

Run: python3 -m unittest discover -s tests -p "test_e10_codex_features.py"
"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from advisor_models.swe_smith import codex_features as cf
from advisor_models.swe_smith.features import FeatureTracker, diff_hash

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "codex"


def read_jsonl(name):
    return [json.loads(line) for line in (FIXTURES / name).read_text().splitlines()]


def load_session():
    return read_jsonl("session_shell.jsonl")


def outputs_by_call(body):
    return {i["call_id"]: i["output"] for i in body["input"] if i["type"] == "function_call_output"}


# What the session ran, step by step: (command, exit code, last output line).
EXPECTED_STEPS = [
    ("ls", 0, "test_calc.py"),
    ("cat nosuchfile", 1, "cat: nosuchfile: No such file or directory"),
    ("python3 -m pytest -q test_calc.py", 1, "1 failed, 1 passed in"),
    ("sed -i 's/a - b/(a + b)/' calc.py", 0, ""),
    ("python3 -m pytest -q test_calc.py", 0, "2 passed in"),
    ("sleep 3; echo late", None, ""),
    ("git diff --stat", 0, "1 file changed"),
]
SED_STEP = 4  # the working-tree diff changes after this step (1-based)


class ParseShellOutputTest(unittest.TestCase):
    def setUp(self):
        self.outputs = outputs_by_call(load_session()[-1])

    def test_exec_command_exit_codes(self):
        for i, (_, code, tail) in enumerate(EXPECTED_STEPS):
            returncode, body, timed_out = cf.parse_shell_output(self.outputs[f"call_{i:02d}"])
            self.assertEqual(returncode, code, f"call_{i:02d}")
            self.assertEqual(timed_out, code is None, f"call_{i:02d}")
            self.assertIn(tail, body)

    def test_output_is_what_follows_the_header(self):
        returncode, body, _ = cf.parse_shell_output(self.outputs["call_00"])
        self.assertEqual(body, "calc.py\ntest_calc.py\n")
        self.assertNotIn("Chunk ID", body)

    def test_still_running_counts_as_timeout(self):
        returncode, body, timed_out = cf.parse_shell_output(self.outputs["call_05"])
        self.assertIsNone(returncode)
        self.assertTrue(timed_out)

    def test_classic_json_form(self):
        out = json.dumps({"output": "boom\n", "metadata": {"exit_code": 2, "duration_seconds": 0.1}})
        self.assertEqual(cf.parse_shell_output(out), (2, "boom\n", False))
        out = json.dumps({"output": "command timed out", "metadata": {"exit_code": 124, "timed_out": True}})
        self.assertEqual(cf.parse_shell_output(out)[0], None)

    def test_shell_command_text_form(self):
        self.assertEqual(cf.parse_shell_output("Exit code: 3\nWall time: 0.1 seconds\nOutput:\nno\n"),
                         (3, "no\n", False))

    def test_unknown_form_has_no_exit_code(self):
        returncode, body, timed_out = cf.parse_shell_output("something else")
        self.assertIsNone(returncode)
        self.assertFalse(timed_out)

    def test_content_part_list(self):
        out = [{"type": "input_text", "text": "Process exited with code 0\nOutput:\nhi\n"}]
        self.assertEqual(cf.parse_shell_output(out), (0, "hi\n", False))


class ParseShellCallTest(unittest.TestCase):
    def test_fixture_calls(self):
        calls = [i for i in load_session()[-1]["input"] if i["type"] == "function_call"]
        self.assertEqual([cf.parse_shell_call(c) for c in calls], [s[0] for s in EXPECTED_STEPS])

    def test_non_shell_tools_are_not_commands(self):
        for name in ("write_stdin", "apply_patch", "view_image", "update_goal"):
            item = {"type": "function_call", "name": name, "arguments": '{"cmd": "ls"}', "call_id": "c"}
            self.assertIsNone(cf.parse_shell_call(item), name)

    def test_bad_arguments(self):
        for args in ("not json", "[1, 2]", "", '{"cmd": 5}'):
            item = {"type": "function_call", "name": "exec_command", "arguments": args, "call_id": "c"}
            self.assertIsNone(cf.parse_shell_call(item), args)

    def test_argv_forms(self):
        item = {"type": "function_call", "name": "shell", "call_id": "c",
                "arguments": json.dumps({"command": ["bash", "-lc", "pytest -q && echo ok"]})}
        self.assertEqual(cf.parse_shell_call(item), "pytest -q && echo ok")
        item = {"type": "local_shell_call", "call_id": "c", "action": {"command": ["ls", "-la", "a b"]}}
        self.assertEqual(cf.parse_shell_call(item), "ls -la 'a b'")


class LastShellStepTest(unittest.TestCase):
    def test_last_call_with_output(self):
        items = load_session()[-1]["input"]
        command, returncode, output = cf.last_shell_step(items)
        self.assertEqual((command, returncode), ("git diff --stat", 0))

    def test_call_without_output_is_skipped(self):
        items = load_session()[-1]["input"][:-1]  # drop call_06's output
        self.assertEqual(cf.last_shell_step(items)[0], "sleep 3; echo late")

    def test_no_calls(self):
        self.assertIsNone(cf.last_shell_step(load_session()[0]["input"]))

    def test_orphan_output_ignored(self):
        items = [{"type": "function_call_output", "call_id": "x", "output": "Process exited with code 0\n"}]
        self.assertIsNone(cf.last_shell_step(items))


class ReplayTest(unittest.TestCase):
    """Replays the session the way CodexStepper.on_request does: from request
    2 on, the items new since the previous request are one student step."""

    def replay(self):
        tracker, commands, seen = FeatureTracker(), [], 0
        step = [0]

        def diff_fn():
            return diff_hash("calc.py diff" if step[0] >= SED_STEP else "")

        for n, body in enumerate(load_session(), start=1):
            items = body["input"]
            if n > 1:
                step[0] += 1
                commands.append(cf.record_new_items(tracker, items[seen:], diff_fn))
            seen = len(items)
        return tracker, commands

    def test_same_as_mini_swe_agent_record_step(self):
        tracker, commands = self.replay()
        self.assertEqual(commands, [s[0] for s in EXPECTED_STEPS])

        expected = FeatureTracker()
        outputs = outputs_by_call(load_session()[-1])
        for i, (command, code, _) in enumerate(EXPECTED_STEPS):
            _, body, _ = cf.parse_shell_output(outputs[f"call_{i:02d}"])
            expected.record_step(command, code, body,
                                 diff_hash("calc.py diff" if i + 1 >= SED_STEP else ""))
        self.assertEqual(tracker.snapshot(advice_turn=1), expected.snapshot(advice_turn=1))

    def test_feature_values(self):
        tracker, _ = self.replay()
        snap = tracker.snapshot(advice_turn=1)
        raw = snap["raw"]
        self.assertEqual(raw["steps_used"], 7)
        self.assertTrue(raw["tests_run"])
        self.assertEqual(raw["failing_tests"], 0)          # the last pytest passed
        self.assertEqual(raw["commands_in_window"], 5)
        # last five exits: 1 (pytest), 0 (sed), 0 (pytest), None (still running), 0
        self.assertEqual(raw["failed_commands_in_window"], 2)
        self.assertEqual(raw["steps_without_progress"], 2)  # progress at step 5 (tests fixed)
        self.assertFalse(snap["tests_unparsed"])
        self.assertAlmostEqual(snap["inputs"][4], 2 / 5)

    def test_failing_count_after_first_pytest(self):
        tracker, seen = FeatureTracker(), 0
        for n, body in enumerate(load_session()[:4], start=1):
            if n > 1:
                cf.record_new_items(tracker, body["input"][seen:], lambda: None)
            seen = len(body["input"])
        raw = tracker.snapshot(advice_turn=0)["raw"]
        self.assertEqual(raw["failing_tests"], 1)
        self.assertEqual(raw["steps_without_progress"], 0)

    def test_step_without_a_call(self):
        tracker = FeatureTracker()
        msg = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hm"}]}
        self.assertIsNone(cf.record_new_items(tracker, [msg], lambda: None))
        self.assertEqual(tracker.steps, 1)
        self.assertEqual(tracker.exit_codes, [])

    def test_never_raises(self):
        def broken():
            raise RuntimeError("docker gone")
        items = load_session()[1]["input"][4:]
        self.assertIsNone(cf.record_new_items(FeatureTracker(), items, broken))


class ToolNamesTest(unittest.TestCase):
    def test_default_and_shell_fixtures(self):
        default = read_jsonl("request_default.jsonl")[0]
        shell = read_jsonl("request_shell.jsonl")[0]
        self.assertEqual(cf.tool_names(default["tools"]),
                         ["exec_command", "write_stdin", "request_user_input", "view_image",
                          "multi_agent_v1", "get_goal", "create_goal", "update_goal", "web_search"])
        self.assertEqual(cf.tool_names(shell["tools"]), ["exec_command", "write_stdin"])
        self.assertEqual(cf.tool_names(None), [])


if __name__ == "__main__":
    unittest.main()
