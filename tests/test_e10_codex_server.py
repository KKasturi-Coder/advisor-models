"""Offline tests of codex_agent_server: the per-session proxy over real local
HTTP (held requests, SSE keep-alives, advice and tools in what reaches the
student, the step cap, upstream retries), CodexSession with Docker and Codex
mocked (container, Codex config, the session log name trajectories looks
for), and the Flask API. No GPU, Docker, Codex or network: the student is a
stdlib HTTP server on 127.0.0.1.

Needs Flask and requests (the server's own imports); skipped without them.
Run: ~/venvs/e10cx-agent/bin/python -m unittest discover -s tests -p "test_e10_codex_server.py"
"""

import http.client
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from advisor_models.swe_smith import codex_agent_server as srv
except Exception:  # pragma: no cover - depends on the machine
    srv = None

from advisor_models.swe_smith import codex_mini
from advisor_models.swe_smith import codex_session as cs
from advisor_models.swe_smith.codex_proxy import format_advice

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "codex"
WAIT = 5.0


def read_jsonl(name):
    return [json.loads(line) for line in (FIXTURES / name).read_text().splitlines()]


CALL = {"type": "function_call", "name": "exec_command", "call_id": "call_1", "arguments": '{"cmd": "ls"}'}


def completed_sse(text="ok", output_tokens=3, calls=(CALL,)):
    """A finished reply; by default with one exec_command call (a valid step)."""
    resp = {"id": "resp_1", "status": "completed",
            "output": [{"type": "message", "role": "assistant",
                        "content": [{"type": "output_text", "text": text}]}, *calls],
            "usage": {"input_tokens": 5, "output_tokens": output_tokens}}
    return (f"event: response.created\ndata: {json.dumps({'type': 'response.created', 'response': resp})}\n\n"
            f"event: response.completed\ndata: {json.dumps({'type': 'response.completed', 'response': resp})}\n\n").encode()


class FakeStudent:
    """The student vLLM: records bodies, answers with SSE (``sse``, default a
    plain message), or fails the first ``fail_first`` requests with ``fail_status``."""

    def __init__(self, fail_first=0, fail_status=503, sse=None, sse_seq=None):
        self.bodies, self.fail_first, self.fail_status = [], fail_first, fail_status
        self.sse = sse
        self.sse_seq = list(sse_seq or [])  # replies in order, then ``sse``
        owner = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.bodies.append((self.path, body))
                if len(owner.bodies) <= owner.fail_first:
                    data = b'{"error": "busy"}'
                    self.send_response(owner.fail_status)
                    self.send_header("Content-Type", "application/json")
                else:
                    data = (owner.sse_seq.pop(0) if owner.sse_seq else None) or owner.sse or completed_sse()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@unittest.skipIf(srv is None, "codex_agent_server imports (Flask, requests) not available")
class ProxyTest(unittest.TestCase):
    def setUp(self):
        self.student = FakeStudent()
        self.logs = []
        self.stepper = cs.CodexStepper(log_fn=self.logs.append)
        self.proxy = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_proxy_handler(self.stepper, self.student.url))
        threading.Thread(target=self.proxy.serve_forever, daemon=True).start()
        self.port = self.proxy.server_address[1]
        p = mock.patch.object(srv, "KEEPALIVE_S", 0.05)
        p.start()
        self.addCleanup(p.stop)

    def tearDown(self):
        self.stepper.finish("teardown")
        self.proxy.shutdown()
        self.proxy.server_close()
        self.student.close()

    def post(self, body):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=WAIT)
        data = json.dumps(body).encode()
        conn.request("POST", "/v1/responses", body=data,
                     headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        return conn, conn.getresponse()

    def read_all(self, resp):
        out = b""
        while True:
            chunk = resp.read1(65536)
            if not chunk:
                return out.decode()
            out += chunk

    def test_held_request_streams_keepalives_then_the_answer(self):
        body = read_jsonl("request_codex_config.jsonl")[0]
        conn, resp = self.post(body)  # headers come back while the request is held
        self.assertEqual(resp.status, 200)
        self.assertIn("text/event-stream", resp.getheader("Content-Type"))
        # Read until three keep-alives have come (not a fixed sleep: under load
        # the proxy thread may be late), all before any advice.
        first, deadline = "", time.time() + WAIT
        while first.count(": keepalive") < 3 and time.time() < deadline:
            first += resp.read1(65536).decode()
        self.assertGreaterEqual(first.count(": keepalive"), 3)
        self.assertNotIn("response.", first)
        self.assertEqual(self.student.bodies, [], "the held request reached the student")
        result = {}
        t = threading.Thread(target=lambda: result.update(self.stepper.step("ADV-X", 5, timeout=WAIT)))
        t.start()
        text = first + self.read_all(resp)
        conn.close()
        self.assertIn("response.completed", text)
        self.assertGreaterEqual(text.count(": keepalive"), 3)

        path, sent = self.student.bodies[0]
        self.assertEqual(path, "/v1/responses")
        self.assertEqual([tl["name"] for tl in sent["tools"]], ["exec_command"])
        self.assertEqual(sorted(sent["tools"][0]["parameters"]["properties"]), ["cmd", "workdir"])
        self.assertEqual(sent["model"], "student")
        self.assertFalse(sent["parallel_tool_calls"])
        self.assertNotIn("reasoning", sent)
        self.assertNotIn("include", sent)
        self.assertTrue(sent["input"][-1]["content"][-1]["text"].endswith(format_advice("ADV-X")))
        self.assertEqual(self.stepper.summary()["responses_ok"], 1)
        self.assertEqual(self.stepper.output_tokens, 3)
        self.stepper.finish("teardown")
        t.join(WAIT)

    def test_unheld_request_is_plain_passthrough(self):
        bodies = read_jsonl("session_shell.jsonl")
        threading.Thread(target=lambda: self.stepper.step("a", 5, timeout=WAIT), daemon=True).start()
        for body in bodies[:3]:
            conn, resp = self.post(body)
            text = self.read_all(resp)
            conn.close()
            self.assertIn("response.completed", text)
        self.assertEqual(len(self.student.bodies), 3)
        # advice from request 1 is re-applied on requests 2 and 3, once
        for _, sent in self.student.bodies:
            self.assertEqual(json.dumps(sent).count("advisor specializing"), 1)
        self.assertNotIn(": keepalive", text)

    def test_session_ended_gets_400(self):
        self.stepper.finish("codex_exit")
        conn, resp = self.post(read_jsonl("request_codex_config.jsonl")[0])
        self.assertEqual(resp.status, 400)
        self.assertIn("session ended", resp.read().decode())
        conn.close()

    def test_held_request_failed_in_stream_when_session_ends(self):
        conn, resp = self.post(read_jsonl("request_codex_config.jsonl")[0])
        self.assertEqual(resp.status, 200)
        time.sleep(0.1)
        self.stepper.finish("cleanup")
        text = self.read_all(resp)
        conn.close()
        self.assertIn("response.failed", text)
        self.assertIn("session ended", text)

    def test_tool_check_failure_reaches_codex(self):
        body = read_jsonl("request_codex_config.jsonl")[0]
        body["tools"] = [t for t in body["tools"] if t["name"] != "exec_command"]
        conn, resp = self.post(body)
        self.assertEqual(resp.status, 400)
        conn.close()
        self.assertIn("did not offer the shell tool", self.stepper.error)
        self.assertEqual(self.student.bodies, [])

    def test_unsupported_path(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=WAIT)
        conn.request("POST", "/v1/chat/completions", body=b"{}", headers={"Content-Type": "application/json"})
        self.assertEqual(conn.getresponse().status, 404)
        conn.close()


@unittest.skipIf(srv is None, "codex_agent_server imports (Flask, requests) not available")
class RetryTest(unittest.TestCase):
    def run_one(self, student):
        stepper = cs.CodexStepper(log_fn=lambda e: None)
        logs = []
        stepper.log = logs.append
        proxy = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_proxy_handler(stepper, student.url))
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        threading.Thread(target=lambda: stepper.step("a", 5, timeout=WAIT), daemon=True).start()
        try:
            with mock.patch.object(srv, "RETRY_BACKOFF_S", 0.01), mock.patch.object(srv, "KEEPALIVE_S", 0.05):
                conn = http.client.HTTPConnection("127.0.0.1", proxy.server_address[1], timeout=WAIT)
                conn.request("POST", "/v1/responses", body=json.dumps(read_jsonl("request_codex_config.jsonl")[0]),
                             headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                text = resp.read().decode()
                conn.close()
        finally:
            stepper.finish("teardown")
            proxy.shutdown()
            proxy.server_close()
            student.close()
        return stepper, logs, text

    def test_retryable_errors_are_retried_as_one_step(self):
        student = FakeStudent(fail_first=2, fail_status=503)
        stepper, logs, text = self.run_one(student)
        self.assertIn("response.completed", text)
        self.assertEqual(len(student.bodies), 3)
        self.assertEqual([e["attempt"] for e in logs if e.get("type") == "upstream_error"], [1, 2])
        self.assertEqual(stepper.n_requests, 1)
        self.assertEqual(stepper.summary()["failed_requests"], 0)

    def test_non_retryable_error_fails_the_request(self):
        student = FakeStudent(fail_first=5, fail_status=400)
        stepper, logs, text = self.run_one(student)
        self.assertEqual(len(student.bodies), 1)
        self.assertIn("model request failed", text)
        self.assertEqual(stepper.summary()["failed_requests"], 1)


@unittest.skipIf(srv is None, "codex_agent_server imports (Flask, requests) not available")
class VllmStreamTest(unittest.TestCase):
    """The proxy fixes vLLM 0.20's stream on the way to Codex (codex_stream)."""

    def run_case(self, case, then=None):
        sse = (FIXTURES / f"vllm_stream_{case}.sse").read_bytes()
        rest = (FIXTURES / f"vllm_stream_{then}.sse").read_bytes() if then else None
        student = FakeStudent(sse=rest or sse, sse_seq=[sse] if rest else None)
        self.student = student
        logs = []
        stepper = cs.CodexStepper(log_fn=logs.append)
        proxy = ThreadingHTTPServer(("127.0.0.1", 0), srv.make_proxy_handler(stepper, student.url))
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        threading.Thread(target=lambda: stepper.step("a", 5, timeout=WAIT), daemon=True).start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", proxy.server_address[1], timeout=WAIT)
            conn.request("POST", "/v1/responses", body=json.dumps(read_jsonl("request_codex_config.jsonl")[0]),
                         headers={"Content-Type": "application/json"})
            text = conn.getresponse().read().decode()
            conn.close()
        finally:
            stepper.finish("teardown")
            proxy.shutdown()
            proxy.server_close()
            student.close()
        done = [json.loads(line[5:]) for line in text.splitlines() if line.startswith("data:")]
        done = [e["item"] for e in done if e.get("type") == "response.output_item.done"]
        return stepper, logs, text, done

    def test_two_calls_are_a_format_error(self):
        # mini-swe-agent: two actions run nothing, cost a step, and the student
        # is told so; Codex only ever gets the next, valid reply.
        stepper, logs, text, done = self.run_case("two_calls", then="single")
        calls = [i for i in done if i["type"] == "function_call"]
        self.assertEqual(len(calls), 1)
        s = stepper.summary()
        self.assertEqual((s["format_errors"], s["responses_ok"], s["steps"]), (1, 2, 2))
        self.assertIn({"type": "format_error", "request": 1, "actions": 2,
                       "names": ["exec_command", "exec_command"]}, logs)
        second = self.student.bodies[1][1]["input"]
        self.assertIn("found 2 actions", json.dumps(second))
        self.assertEqual(json.dumps(second).count("found 2 actions"), 1)
        self.assertEqual(text.count("event: response.completed"), 1)

    def test_no_call_is_a_format_error(self):
        stepper, logs, text, done = self.run_case("no_call", then="single")
        self.assertEqual(len([i for i in done if i["type"] == "function_call"]), 1)
        self.assertEqual(stepper.summary()["format_errors"], 1)
        second = self.student.bodies[1][1]["input"]
        self.assertEqual(second[-1]["role"], "user")
        self.assertIn("found 0 actions", json.dumps(second[-1]))
        self.assertEqual(second[-2]["role"], "assistant")

    def test_text_before_call_reaches_codex(self):
        stepper, _, _, done = self.run_case("text_then_call")
        self.assertEqual(done[0]["content"][0]["text"], "I'll look at the file first.\n\n")
        self.assertEqual(stepper.summary()["messages_filled"], 1)
        self.assertEqual(stepper.output_tokens, 32)  # usage from vLLM's response.completed

    def test_clean_stream_only_gains_the_timeout(self):
        stepper, logs, text, done = self.run_case("single")
        calls = [i for i in done if i["type"] == "function_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(json.loads(calls[0]["arguments"])["timeout_ms"], cs.COMMAND_TIMEOUT_MS)
        # Everything except that call's done event passes byte for byte.
        sent = (FIXTURES / "vllm_stream_single.sse").read_bytes().split(b"\n\n")
        got = text.encode().split(b"\n\n")
        self.assertEqual(len(sent), len(got))
        changed = [g for s, g in zip(sent, got) if s != g]
        self.assertEqual(len(changed), 1)
        self.assertIn(b"response.output_item.done", changed[0])
        self.assertFalse([e for e in logs if e.get("type") == "stream_fix"])


class FakeProc:
    def __init__(self, *a, **kw):
        self.args = a[0] if a else kw.get("args")
        self.done = threading.Event()
        self.returncode = None

    def wait(self, timeout=None):
        if not self.done.wait(timeout):
            raise subprocess.TimeoutExpired(self.args, timeout)
        self.returncode = 0
        return 0

    def poll(self):
        return 0 if self.done.is_set() else None

    def kill(self):
        self.done.set()


@unittest.skipIf(srv is None, "codex_agent_server imports (Flask, requests) not available")
class CodexSessionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="e10cx-test-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        self.pkg = self.tmp / "codex-pkg"
        (self.pkg / "bin").mkdir(parents=True)
        (self.pkg / "bin" / "codex").write_text("")
        self.log_dir = self.tmp / "agent-sessions"
        self.docker_calls, self.procs, self.copied = [], [], {}

        def fake_docker(*args, timeout=300, check=True):
            self.docker_calls.append(args)
            if args[0] == "cp":
                self.copied[args[2]] = Path(args[1]).read_text()
            if args[0] == "exec" and "pkill" in args:
                for p in self.procs:
                    p.done.set()
            out = "c0ffee\n" if args[-2:] == ("rev-parse", "HEAD") else ""
            if "diff" in args:
                out = "diff --git a/x b/x\n"
            return subprocess.CompletedProcess(["docker", *args], 0, out, "")

        def fake_popen(*a, **kw):
            p = FakeProc(*a, **kw)
            self.procs.append(p)
            return p

        for target, new in (("_docker", fake_docker), ("resolve_image_name", lambda inst: "img:arm")):
            p = mock.patch.object(srv, target, new)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(srv.subprocess, "Popen", fake_popen)
        p.start()
        self.addCleanup(p.stop)

    def make(self, instance_id="owner__repo.abc123.func_pm__x1y2"):
        sid = "1234abcd-0000-4000-8000-000000000000"
        inst = {"instance_id": instance_id, "repo": "owner/repo", "problem_statement": "add() is wrong",
                "image_name": "img"}
        s = srv.CodexSession(sid, inst, "advisor", str(self.log_dir), str(self.pkg), "http://127.0.0.1:1/v1")
        self.addCleanup(s.cleanup)
        return s

    def test_container_and_codex_launch(self):
        s = self.make()
        run = next(c for c in self.docker_calls if c[0] == "run")
        self.assertIn("--network", run)
        self.assertEqual(run[run.index("--network") + 1], "host")
        self.assertEqual(run[run.index("--name") + 1], "e10cx-sess-1234abcd")
        self.assertIn(f"{self.pkg}:/opt/codex:ro", run)
        self.assertIn(("exec", "e10cx-sess-1234abcd", "git", "checkout", "owner__repo.abc123.func_pm__x1y2"),
                      self.docker_calls)
        self.assertEqual(s.original_commit, "c0ffee")
        cfg = self.copied["e10cx-sess-1234abcd:/opt/codexhome/config.toml"]
        self.assertIn(f'base_url = "http://127.0.0.1:{s.proxy.server_address[1]}/v1"', cfg)
        # unified_exec off, so exec_command kills a command at timeout_ms (60 s).
        self.assertEqual(self.copied["e10cx-sess-1234abcd:/etc/codex/requirements.toml"],
                         "[features]\nunified_exec = false\n")
        argv = self.procs[0].args
        self.assertEqual(argv[:2], ["docker", "exec"])
        self.assertIn("e10cx-sess-1234abcd", argv)
        i = argv.index("/opt/codex/bin/codex")
        self.assertEqual(argv[i + 1:i + 3], ["exec", "--json"])
        self.assertIn("--strict-config", argv)
        # mini-swe-agent's task message, not E7's instruction
        self.assertEqual(argv[-1], codex_mini.task_message("add() is wrong", ""))
        self.assertTrue(argv[-1].startswith("Please solve this issue: add() is wrong\n"))

    def test_session_log_name_matches_trajectories(self):
        s = self.make()
        name = s.log_file.name
        self.assertRegex(name, r"^\d{8}_\d{6}_owner__repo\.abc123\.func_pm__x1y2_1234abcd\.jsonl$")
        # trajectories.save_student_files: sorted(agent_log_dir.glob(f"*_{session_id[:8]}.jsonl"))
        self.assertEqual(sorted(self.log_dir.glob("*_1234abcd.jsonl")), [s.log_file])
        self.assertTrue(s.events_path.name.endswith("_1234abcd.codex_events.jsonl"))
        entries = [json.loads(l) for l in s.log_file.read_text().splitlines()]
        self.assertEqual(entries[0]["type"], "initialization")
        self.assertEqual(entries[0]["harness"], "codex")
        self.assertEqual(entries[0]["commit"], "c0ffee")
        self.assertEqual(entries[0]["max_steps"], 40)

    def test_step_logs_and_patch(self):
        s = self.make()
        bodies = read_jsonl("session_shell.jsonl")

        def codex():
            for b in bodies:
                if s.stepper.on_request(b) is None:
                    return
        threading.Thread(target=codex, daemon=True).start()
        res = s.execute_step("ADV-1", 5)
        self.assertEqual(res["total_steps"], 5)
        self.assertEqual(res["features"]["raw"]["steps_used"], 5)
        self.assertEqual(s.get_patch(), "diff --git a/x b/x\n")
        entries = [json.loads(l) for l in s.log_file.read_text().splitlines()]
        types = [e["type"] for e in entries]
        self.assertIn("codex_settings", types)
        self.assertLess(types.index("advisor_feedback"), types.index("step_completion"))
        done = entries[types.index("step_completion")]
        self.assertEqual(done["total_agent_steps"], 5)
        self.assertFalse(done["terminated"])
        actions = json.dumps(done["agent_actions"])
        self.assertIn('```bash\\nls\\n```', actions)  # mini-swe-agent's view of the call
        self.assertIn("2 passed in", actions)
        # As in agent_server.py, the advice is logged in advisor_feedback, not in agent_actions.
        self.assertNotIn("ADV-1", actions)
        self.assertEqual(entries[types.index("advisor_feedback")]["advisor_feedback"], "ADV-1")

    def test_codex_exit_ends_the_session(self):
        s = self.make()
        self.procs[0].done.set()
        for _ in range(100):
            if s.stepper.finished:
                break
            time.sleep(0.02)
        self.assertTrue(s.stepper.finished)
        entries = [json.loads(l) for l in s.log_file.read_text().splitlines()]
        exit_entry = next(e for e in entries if e["type"] == "codex_exit")
        self.assertEqual(exit_entry["exit_code"], 0)
        self.assertIn("no successful model response", exit_entry["error"])  # nothing reached the student
        self.assertTrue(s.execute_step("late", 5)["terminated"])

    def test_cleanup_removes_container(self):
        s = self.make()
        s.cleanup()
        self.assertIn(("rm", "-f", "e10cx-sess-1234abcd"), self.docker_calls)
        self.assertTrue(self.procs[0].done.is_set())
        self.assertFalse(s.work_dir.exists())
        s.cleanup()  # idempotent
        self.assertEqual(sum(1 for c in self.docker_calls if c[0] == "rm"), 1)

    def test_start_failure_cleans_up(self):
        with mock.patch.object(srv, "resolve_image_name", lambda inst: None):
            with self.assertRaises(ValueError):
                self.make()
        self.assertIn(("rm", "-f", "e10cx-sess-1234abcd"), self.docker_calls)


@unittest.skipIf(srv is None, "codex_agent_server imports (Flask, requests) not available")
class ApiTest(unittest.TestCase):
    def setUp(self):
        self.session = mock.Mock()
        self.session.execute_step.return_value = {"terminated": False, "total_steps": 5, "observation": "o"}
        self.session.get_patch.return_value = "PATCH"
        mgr = mock.Mock(sessions={"s1": self.session}, max_sessions=128)
        mgr.get_session.side_effect = lambda sid: {"s1": self.session}.get(sid)
        mgr.create_session.return_value = "s1"
        p = mock.patch.object(srv, "session_manager", mgr)
        p.start()
        self.addCleanup(p.stop)
        self.mgr = mgr
        self.client = srv.app.test_client()

    def test_health(self):
        data = self.client.get("/health").get_json()
        self.assertEqual(data["harness"], "codex")
        self.assertEqual(data["active_sessions"], 1)

    def test_create(self):
        r = self.client.post("/agent/session/create", json={"instance": {"instance_id": "i"}, "model_name": "m"})
        self.assertEqual(r.get_json()["session_id"], "s1")
        self.mgr.create_session.assert_called_once_with({"instance_id": "i"}, "m")
        self.assertEqual(self.client.post("/agent/session/create", json={}).status_code, 400)
        r = self.client.post("/agent/session/create", json={"instance": {}, "extra_instruction": "x"})
        self.assertEqual(r.status_code, 400)
        self.mgr.create_session.side_effect = RuntimeError("too many sessions")
        r = self.client.post("/agent/session/create", json={"instance": {}})
        self.assertEqual(r.status_code, 503)

    def test_step_patch_delete(self):
        r = self.client.post("/agent/session/s1/step", json={"advisor_feedback": "A", "max_steps": 5})
        self.assertEqual(r.get_json()["total_steps"], 5)
        self.session.execute_step.assert_called_once_with("A", 5)
        self.assertEqual(self.client.post("/agent/session/s1/step", json={}).status_code, 400)
        self.assertEqual(self.client.post("/agent/session/nope/step", json={"advisor_feedback": ""}).status_code, 404)
        self.assertEqual(self.client.get("/agent/session/s1/patch").get_json(), {"patch": "PATCH"})
        self.assertEqual(self.client.get("/agent/session/nope/patch").status_code, 404)
        self.assertEqual(self.client.delete("/agent/session/s1").get_json()["status"], "cleaned_up")
        self.mgr.cleanup_session.assert_called_once_with("s1")


if __name__ == "__main__":
    unittest.main()
