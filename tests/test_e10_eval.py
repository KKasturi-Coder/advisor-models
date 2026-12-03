"""Offline tests of the E10 A/U eval runner (eval_e10.py; spec §3, §6, G4).

The agent server, grader and advisor are fakes: no GPU, network, Docker or model.

Run: python -m unittest discover -s tests -p "test_e10_eval.py"
"""

import gzip
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from advisor_models.swe_smith import eval_e10  # noqa: E402

_spec = importlib.util.spec_from_file_location("compare_swe_arms", ROOT / "scripts/compare_swe_arms.py")
compare_swe_arms = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare_swe_arms)


def issue(iid="jd__tenacity.0d40e76f.func_basic__aaa"):
    return {"instance": {"instance_id": iid, "repo": "jd/tenacity", "problem_statement": "bug",
                         "patch": "gold"},
            "prompt": f"ADVISOR PROMPT for {iid}"}


class FakeAgent:
    """Scripted agent server: each execute_step pops the next result."""

    def __init__(self, results, patch="diff --git a b"):
        self.results = list(results)
        self.patch = patch
        self.calls = []
        self.cleaned = []

    def create_session(self, instance, model_name):
        self.calls.append(("create", instance["instance_id"], model_name))
        return "abcdef0123456789"

    def execute_step(self, session_id, advisor_feedback, max_steps=5):
        self.calls.append(("step", advisor_feedback, max_steps))
        return self.results.pop(0)

    def get_patch(self, session_id):
        return self.patch

    def cleanup_session(self, session_id):
        self.cleaned.append(session_id)


class FakeAdvisor:
    def __init__(self, texts):
        self.texts = list(texts)
        self.seen = []

    def complete(self, messages):
        self.seen.append(messages)
        text = self.texts.pop(0)
        return {"text": text, "finish_reason": "stop", "token_ids": [1, 2],
                "logprobs": [-0.1, -0.2], "prompt_tokens": 100}


def feats(k):
    return {"inputs": {"advice_turn": k / 9}, "raw": {"steps_used": 5 * k}}


def resolved_score(patch, instance):
    return 1.0, "eval_1234", "Status: completed, Resolved: True"


class RunIdTest(unittest.TestCase):
    def test_run_ids_follow_spec(self):
        self.assertEqual(eval_e10.run_id("alone", 1), "exp-10_arm-alone_split-tenacityval_seed-0")
        self.assertEqual(eval_e10.run_id("untrained", 2),
                         "exp-10_arm-untrained_split-tenacityval_seed-0_run-2")
        self.assertEqual(eval_e10.run_id("untrained", 3),
                         "exp-10_arm-untrained_split-tenacityval_seed-0_run-3")
        with self.assertRaises(eval_e10.E10EvalError):
            eval_e10.run_id("grpo", 1)
        with self.assertRaises(eval_e10.E10EvalError):
            eval_e10.run_id("alone", 4)

    def test_only_codex_arms_authorized(self):
        # Krishna, 23 Nov 2026: the Codex harness's A, U and G; 3 Dec 2026: the
        # Codex GU smoke check as C2 on Nautilus. The mini-swe-agent arms stay unauthorized.
        self.assertEqual(set(eval_e10.AUTHORIZED),
                         {"alonecodex", "untrainedcodex", "grpoloracodex", "gusmokeuntrainedcodex"})
        for arm in eval_e10.AUTHORIZED:
            self.assertEqual(eval_e10.ARM_SPEC[arm].harness, "codex")

    def test_new_mode_run_ids(self):
        self.assertEqual(eval_e10.run_id("gusmokeuntrained", 1),
                         "exp-10_arm-gusmokeuntrained_split-tenacitytrain_seed-0")
        self.assertEqual(eval_e10.run_id("gusmokeuntrainedcodex", 1),
                         "exp-10_arm-gusmokeuntrainedcodex_split-tenacitytrain_seed-0")
        self.assertEqual(eval_e10.run_id("grpolora", 1), "exp-10_arm-grpolora_split-tenacityval_seed-0")
        self.assertEqual(eval_e10.run_id("grpoloracodex", 3),
                         "exp-10_arm-grpoloracodex_split-tenacityval_seed-0_run-3")
        for arm in ("gusmokeuntrained", "gusmokeuntrainedcodex"):
            with self.assertRaises(eval_e10.E10EvalError):
                eval_e10.run_id(arm, 2)

    def test_arm_table(self):
        self.assertEqual(eval_e10.PROTOCOL["grpoloracodex"], ("trained", "codex"))
        self.assertEqual(eval_e10.PROTOCOL["gusmokeuntrained"], ("untrained", "mini"))
        self.assertEqual(eval_e10.PROTOCOL["alonecodex"], ("alone", "codex"))


class AloneTest(unittest.TestCase):
    def test_one_forty_step_call_with_empty_advice(self):
        agent = FakeAgent([{"terminated": True, "total_steps": 12, "cost": 0.0}])
        row, turns = eval_e10.run_issue(issue(), "alone", agent, None, resolved_score, "hosted_vllm/student")
        self.assertEqual(agent.calls[1], ("step", "", 40))
        self.assertEqual(len(agent.calls), 2)
        self.assertEqual(turns, [])
        self.assertTrue(row["resolved"])
        self.assertIsNone(row["error"])
        self.assertEqual(row["total_steps"], 12)
        self.assertAlmostEqual(row["reward"], 0.5 + 0.5 * 28 / 40)


class UntrainedTest(unittest.TestCase):
    def test_e7_eval_protocol(self):
        agent = FakeAgent([
            {"terminated": False, "total_steps": 5, "observation": "obs1", "features": feats(1)},
            {"terminated": False, "total_steps": 10, "observation": "obs2", "features": feats(2)},
            {"terminated": True, "total_steps": 13},
        ])
        advisor = FakeAdvisor(["a0", "<think>x</think> a1", "a2"])
        it = issue()
        row, turns = eval_e10.run_issue(it, "untrained", agent, advisor, resolved_score, "m")

        # Advice before the first step, then every 5 steps; think block stripped for the student.
        self.assertEqual([c for c in agent.calls if c[0] == "step"],
                         [("step", "a0", 5), ("step", "a1", 5), ("step", "a2", 5)])
        prompt = {"role": "user", "content": it["prompt"]}
        self.assertEqual(advisor.seen[0], [prompt])
        # Task prompt, previous advice (unstripped), latest observation only.
        self.assertEqual(advisor.seen[1], [prompt, {"role": "assistant", "content": "a0"},
                                           {"role": "user", "content": "obs1"}])
        self.assertEqual(advisor.seen[2], [prompt,
                                           {"role": "assistant", "content": "<think>x</think> a1"},
                                           {"role": "user", "content": "obs2"}])
        self.assertEqual(row["advisor_calls"], 3)
        self.assertEqual(row["total_steps"], 13)
        # Features: turn 0 before any step, then the agent server's.
        self.assertEqual(turns[0]["features"]["raw"]["steps_used"], 0)
        self.assertEqual(turns[1]["features"], feats(1))
        self.assertEqual([t["student_step"] for t in turns], [0, 5, 10])

        records = eval_e10.build_turn_records("run", row, turns)
        self.assertEqual(len(records), 3)
        self.assertEqual([r["is_last_turn"] for r in records], [False, False, True])
        self.assertIsNone(records[0]["training"])
        self.assertEqual(records[2]["action"]["logprobs_policy"], [-0.1, -0.2])
        self.assertTrue(records[0]["reward"]["resolved"])

    def test_long_observation_is_tail_capped(self):
        long = "x" * (eval_e10.ADVISOR_OBSERVATION_CHARS + 10)
        agent = FakeAgent([{"terminated": False, "total_steps": 5, "observation": long, "features": feats(1)},
                           {"terminated": True, "total_steps": 6}])
        advisor = FakeAdvisor(["a0", "a1"])
        eval_e10.run_issue(issue(), "untrained", agent, advisor, resolved_score, "m")
        shown = advisor.seen[1][2]["content"]
        self.assertTrue(shown.startswith("[earlier context omitted, 10 characters]"))

    def test_never_ending_session_is_an_error(self):
        agent = FakeAgent([{"terminated": False, "total_steps": 5, "observation": "o", "features": feats(1)}] * 20)
        advisor = FakeAdvisor(["a"] * 20)
        row, _ = eval_e10.run_issue(issue(), "untrained", agent, advisor, resolved_score, "m")
        self.assertIn("advice turns", row["error"])
        self.assertEqual(len(advisor.seen), eval_e10.MAX_ADVICE_TURNS)


class ErrorsAreNotUnresolvedTest(unittest.TestCase):
    def test_grading_error(self):
        agent = FakeAgent([{"terminated": True, "total_steps": 3}])
        row, _ = eval_e10.run_issue(issue(), "alone", agent, None,
                                    lambda p, i: (0.0, "ERROR", "Remote evaluation failed: boom"), "m")
        self.assertIn("grading failed", row["error"])
        self.assertEqual(row["status"], "error")

    def test_agent_error_cleans_up(self):
        agent = FakeAgent([{"terminated": True, "total_steps": 0, "error": "Rate limit hit"}])
        row, _ = eval_e10.run_issue(issue(), "alone", agent, None, resolved_score, "m")
        self.assertIn("Rate limit hit", row["error"])
        self.assertEqual(agent.cleaned, ["abcdef0123456789"])

    def test_advisor_error(self):
        class Broken:
            def complete(self, messages):
                raise ConnectionError("advisor down")
        agent = FakeAgent([])
        row, _ = eval_e10.run_issue(issue(), "untrained", agent, Broken(), resolved_score, "m")
        self.assertIn("advisor down", row["error"])


class LogprobTest(unittest.TestCase):
    def test_token_ids(self):
        choice = {"logprobs": {"content": [{"token": "token_id:42", "logprob": -0.5},
                                           {"token": "token_id:7", "logprob": -1.0}]}}
        self.assertEqual(eval_e10.parse_logprobs(choice), ([42, 7], [-0.5, -1.0]))

    def test_missing(self):
        self.assertEqual(eval_e10.parse_logprobs({}), (None, None))

    def test_advisor_request_uses_e7_eval_flags(self):
        resp = mock.Mock()
        resp.json.return_value = {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop",
                                               "logprobs": None}], "usage": {"prompt_tokens": 9}}
        with mock.patch.object(eval_e10.requests, "post", return_value=resp) as post:
            out = eval_e10.AdvisorClient("http://x/v1/", "advisor").complete([{"role": "user", "content": "q"}])
        body = post.call_args.kwargs["json"]
        self.assertEqual(post.call_args.args[0], "http://x/v1/chat/completions")
        for k, v in {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "max_tokens": 1024}.items():
            self.assertEqual(body[k], v)
        self.assertEqual(out["text"], "hi")
        self.assertEqual(out["prompt_tokens"], 9)


class RunPassTest(unittest.TestCase):
    def test_run_dir_and_compare_format(self):
        issues = [issue("i1"), issue("i2")]

        class PerIssueAgent(FakeAgent):
            def __init__(self):
                super().__init__([])

            def create_session(self, instance, model_name):
                return f"{instance['instance_id']}-session0000"

            def execute_step(self, session_id, advisor_feedback, max_steps=5):
                return {"terminated": True, "total_steps": 4}

        def score(patch, instance):
            if instance["instance_id"] == "i2":
                return 0.0, "ERROR", "Remote evaluation failed"
            return resolved_score(patch, instance)

        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp) / "agent-logs"
            logs.mkdir()
            (logs / "20261122_000000_i1_i1-sessi.jsonl").write_text("{}\n")
            run_dir = Path(tmp) / "out" / eval_e10.run_id("untrained", 1)
            summary = eval_e10.run_pass("untrained", 1, issues, run_dir, PerIssueAgent(),
                                        FakeAdvisor(["a", "b"]), score, "m", {"code_sha": "abc"},
                                        max_workers=2, agent_log_dir=logs)
            self.assertEqual(summary["errored"], 1)
            self.assertEqual(summary["resolved"], 1)
            self.assertEqual(summary["advice_records"], 2)
            self.assertEqual(summary["agent_logs"], 1)

            manifest = json.loads((run_dir / "manifest.json").read_text())
            self.assertEqual(manifest["run_id"], "exp-10_arm-untrained_split-tenacityval_seed-0")
            self.assertEqual(manifest["code_sha"], "abc")
            rows = compare_swe_arms.load_mapping(str(run_dir / "session_mapping.json"))
            self.assertEqual(set(rows), {"i1", "i2"})
            self.assertTrue(rows["i2"]["error"])
            with gzip.open(run_dir / "trajectories/eval.jsonl.gz", "rt") as f:
                recs = [json.loads(line) for line in f]
            self.assertEqual({r["issue_id"] for r in recs}, {"i1", "i2"})
            self.assertTrue((run_dir / "trajectories/students/i1.agent.jsonl").exists())
            self.assertTrue((run_dir / "trajectories/students/i1.test_report.txt").exists())

            with self.assertRaises(eval_e10.E10EvalError):
                eval_e10.run_pass("untrained", 1, issues, run_dir, PerIssueAgent(),
                                  FakeAdvisor([]), score, "m", {})


class GUTest(unittest.TestCase):
    TRAIN = str(ROOT / "data/swe_smith/train_jd__tenacity.json")

    def test_one_training_issue(self):
        issues = eval_e10.load_issues(self.TRAIN)
        self.assertGreater(len(issues), 1)
        self.assertEqual(eval_e10.select_issues("gusmokeuntrained", issues, None), issues[:1])
        last = issues[-1]["instance"]["instance_id"]
        self.assertEqual(eval_e10.select_issues("gusmokeuntrainedcodex", issues, last), issues[-1:])
        with self.assertRaises(eval_e10.E10EvalError):
            eval_e10.select_issues("gusmokeuntrained", issues, "nope")

    def test_issue_id_only_for_gu(self):
        issues = [issue("a"), issue("b")]
        self.assertEqual(eval_e10.select_issues("untrained", issues, None), issues)
        with self.assertRaises(eval_e10.E10EvalError):
            eval_e10.select_issues("untrained", issues, "a")

    def test_main_reads_train_split_and_marks_manifest(self):
        captured = {}

        def fake_run_pass(arm, pass_index, issues, run_dir, *a, **kw):
            captured.update(arm=arm, issues=issues, manifest=a[4])
            return {}

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(eval_e10, "server_info", return_value={"models": [
                    {"id": "advisor", "root": eval_e10.UNTRAINED_ADVISOR}]}), \
                mock.patch.object(eval_e10, "code_state", return_value={"code_sha": "x", "code_dirty": False}), \
                mock.patch.object(eval_e10, "AUTHORIZED", {"gusmokeuntrained": "TEST"}), \
                mock.patch.object(eval_e10, "run_pass", side_effect=fake_run_pass), \
                mock.patch.object(eval_e10.requests, "get") as get, \
                mock.patch.dict("sys.modules", {"advisor_models.swe_smith.config": mock.Mock(),
                                                "advisor_models.swe_smith.remote_agent_client": mock.Mock()}), \
                mock.patch.dict("os.environ", {k: "set" for k in eval_e10.REQUIRED_ENV}):
            get.return_value.json.return_value = {"harness": "mini"}
            code = eval_e10.main(["--arm", "gusmokeuntrained", "--pass", "1", "--out_root", tmp])
        self.assertEqual(code, 0)
        first = eval_e10.load_issues(self.TRAIN)[0]["instance"]["instance_id"]
        self.assertEqual([i["instance"]["instance_id"] for i in captured["issues"]], [first])
        m = captured["manifest"]
        self.assertEqual(m["split"], "tenacitytrain")
        self.assertEqual(m["issue_id"], first)
        self.assertEqual(m["purpose"], eval_e10.GU_PURPOSE)
        self.assertEqual(m["data_file"], "data/swe_smith/train_jd__tenacity.json")

    def test_main_refuses_pass_2(self):
        with mock.patch.object(eval_e10, "run_pass") as run_pass:
            self.assertEqual(eval_e10.main(["--arm", "gusmokeuntrained", "--pass", "2", "--check"]), 1)
        run_pass.assert_not_called()


def write_adapter(d, base="Qwen/Qwen2.5-7B-Instruct"):
    d.mkdir(parents=True)
    (d / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": base, "r": 32,
                                                       "lora_alpha": 32}))
    (d / "adapter_model.safetensors").write_bytes(b"lora")
    (d / "config.json").write_text("{}")   # upstream SkyRL also saves the base config
    return d


class TrainedExportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def lora_models(self, root, parent="base", base_root="Qwen/Qwen2.5-7B-Instruct"):
        return [{"id": "base", "root": base_root, "parent": None},
                {"id": "advisor", "root": root, "parent": parent}]

    def test_adapter_export(self):
        d = write_adapter(self.root / "exp-10_arm-grpolora_split-tenacitytrain_seed-0/global_step_295/policy")
        info = eval_e10.export_info(str(d))
        self.assertEqual(info["format"], "lora_adapter")
        self.assertEqual(info["global_step"], 295)
        self.assertEqual(info["base_model"], eval_e10.UNTRAINED_ADVISOR)
        self.assertEqual(sorted(info["files"]), ["adapter_config.json", "adapter_model.safetensors"])
        self.assertEqual(eval_e10.check_advisor("grpolora", self.lora_models(str(d)), "advisor", info), [])
        # served from a container that mounts the exports elsewhere
        moved = "/exports/exp-10_arm-grpolora_split-tenacitytrain_seed-0/global_step_295/policy"
        self.assertEqual(eval_e10.check_advisor("grpoloracodex", self.lora_models(moved), "advisor", info), [])

    def test_adapter_wrong_server(self):
        d = write_adapter(self.root / "run/global_step_3/policy")
        info = eval_e10.export_info(str(d))
        other = str(self.root / "run/global_step_2/policy")
        self.assertTrue(eval_e10.check_advisor("grpolora", self.lora_models(other), "advisor", info))
        self.assertTrue(eval_e10.check_advisor("grpolora", self.lora_models(str(d), base_root="Qwen/Qwen3-8B"),
                                               "advisor", info))
        self.assertTrue(eval_e10.check_advisor("grpolora", self.lora_models(str(d), parent=None),
                                               "advisor", info))
        self.assertTrue(eval_e10.check_advisor("grpolora", self.lora_models(str(d)), "missing", info))
        self.assertTrue(eval_e10.check_advisor("grpolora", self.lora_models(str(d)), "advisor", None))

    def test_adapter_on_wrong_base(self):
        d = write_adapter(self.root / "run/global_step_3/policy", base="Qwen/Qwen3-8B")
        info = eval_e10.export_info(str(d))
        self.assertTrue(eval_e10.check_advisor("grpolora", self.lora_models(str(d)), "advisor", info))

    def test_merged_export(self):
        d = self.root / "run/global_step_3/policy"
        d.mkdir(parents=True)
        (d / "config.json").write_text("{}")
        (d / "model-00001-of-00001.safetensors").write_bytes(b"w")
        info = eval_e10.export_info(str(d))
        self.assertEqual(info["format"], "merged")
        ok = [{"id": "advisor", "root": str(d)}]
        self.assertEqual(eval_e10.check_advisor("grpolora", ok, "advisor", info), [])
        bad = [{"id": "advisor", "root": eval_e10.UNTRAINED_ADVISOR}]
        self.assertTrue(eval_e10.check_advisor("grpolora", bad, "advisor", info))

    def test_not_an_export(self):
        for make in (lambda d: None, lambda d: (d / "adapter_config.json").write_text("{}"),
                     lambda d: (d / "config.json").write_text("{}")):
            d = Path(tempfile.mkdtemp(dir=self.tmp.name))
            make(d)
            with self.assertRaises(eval_e10.E10EvalError):
                eval_e10.export_info(str(d))
        with self.assertRaises(eval_e10.E10EvalError):
            eval_e10.export_info(str(self.root / "nonexistent"))

    def test_untrained_check_unchanged(self):
        ok = [{"id": "advisor", "root": eval_e10.UNTRAINED_ADVISOR}]
        self.assertEqual(eval_e10.check_advisor("untrained", ok, "advisor", None), [])
        self.assertTrue(eval_e10.check_advisor("untrainedcodex", [{"id": "advisor", "root": "x"}],
                                               "advisor", None))

    def test_main_needs_export_and_rejects_it_elsewhere(self):
        env = {k: "set" for k in eval_e10.REQUIRED_ENV}
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(eval_e10, "server_info", return_value={"models": []}), \
                mock.patch.object(eval_e10, "code_state", return_value={"code_sha": "x", "code_dirty": False}), \
                mock.patch.object(eval_e10, "run_pass") as run_pass, \
                mock.patch.dict("os.environ", env):
            self.assertEqual(eval_e10.main(["--arm", "grpolora", "--pass", "1", "--check", "--out_root", tmp]), 1)
            self.assertEqual(eval_e10.main(["--arm", "untrained", "--pass", "1", "--check",
                                            "--export", tmp, "--out_root", tmp]), 1)
        run_pass.assert_not_called()

    def test_main_trained_manifest(self):
        d = write_adapter(self.root / "run/global_step_7/policy")
        captured = {}
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(eval_e10, "server_info", return_value={"models": self.lora_models(str(d))}), \
                mock.patch.object(eval_e10, "code_state", return_value={"code_sha": "x", "code_dirty": False}), \
                mock.patch.object(eval_e10, "AUTHORIZED", {"grpoloracodex": "TEST"}), \
                mock.patch.object(eval_e10, "run_pass",
                                  side_effect=lambda *a, **kw: captured.update(manifest=a[8]) or {}), \
                mock.patch.object(eval_e10.requests, "get") as get, \
                mock.patch.dict("sys.modules", {"advisor_models.swe_smith.config": mock.Mock(),
                                                "advisor_models.swe_smith.remote_agent_client": mock.Mock()}), \
                mock.patch.dict("os.environ", {k: "set" for k in eval_e10.REQUIRED_ENV}):
            get.return_value.json.return_value = {"harness": "codex"}
            code = eval_e10.main(["--arm", "grpoloracodex", "--pass", "2", "--export", str(d), "--out_root", tmp])
        self.assertEqual(code, 0)
        adv = captured["manifest"]["advisor"]
        self.assertEqual(adv["export"]["global_step"], 7)
        self.assertEqual(adv["export"]["format"], "lora_adapter")
        self.assertEqual(captured["manifest"]["harness"], "codex")

    def test_trained_protocol_gives_advice(self):
        agent = FakeAgent([{"done": False, "steps_taken": 5}, {"done": True, "steps_taken": 3}])
        row, turns = eval_e10.run_issue(issue(), "grpolora", agent, FakeAdvisor(["a1", "a2"]),
                                        lambda *a: (1.0, "ok", "id"), "m")
        self.assertEqual(len(turns), 2)


class GuardTest(unittest.TestCase):
    def test_refuses_to_run_without_amendment(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(eval_e10, "server_info", return_value={"models": []}), \
                mock.patch.object(eval_e10, "code_state", return_value={"code_sha": "x", "code_dirty": False}), \
                mock.patch.object(eval_e10, "run_pass") as run_pass, \
                mock.patch.dict("os.environ", {k: "set" for k in eval_e10.REQUIRED_ENV}):
            code = eval_e10.main(["--arm", "alone", "--pass", "1", "--out_root", tmp])
        self.assertEqual(code, 1)
        run_pass.assert_not_called()

    def test_new_arms_stop_without_amendment(self):
        exports = tempfile.TemporaryDirectory()
        self.addCleanup(exports.cleanup)
        d = Path(exports.name)
        write_adapter(d / "run/global_step_1/policy")
        for argv in (["--arm", "gusmokeuntrained", "--pass", "1"],
                     ["--arm", "gusmokeuntrainedcodex", "--pass", "1"],
                     ["--arm", "grpolora", "--pass", "1", "--export", str(d / "run/global_step_1/policy")],
                     ["--arm", "grpoloracodex", "--pass", "1", "--export", str(d / "run/global_step_1/policy")]):
            with tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.object(eval_e10, "server_info", return_value={"models": []}), \
                    mock.patch.object(eval_e10, "code_state", return_value={"code_sha": "x", "code_dirty": False}), \
                    mock.patch.object(eval_e10, "run_pass") as run_pass, \
                    mock.patch.dict("os.environ", {k: "set" for k in eval_e10.REQUIRED_ENV}):
                self.assertEqual(eval_e10.main(argv + ["--out_root", tmp]), 1, argv)
            run_pass.assert_not_called()

    def test_test_split_has_49_issues(self):
        self.assertEqual(len(eval_e10.load_issues(str(ROOT / "data/swe_smith/validation_jd__tenacity.json"))),
                         eval_e10.N_TEST_ISSUES)


if __name__ == "__main__":
    unittest.main()
