"""E10 agent server with a Codex student (same HTTP API as agent_server.py).

The training env (env.py), the trainer, the trajectory writer and eval_e10.py
talk to this server exactly as to agent_server.py; only AGENT_SERVER_URL
changes (http://127.0.0.1:8091 on the Spark). Endpoints:

    GET    /health                          adds "harness": "codex"
    POST   /agent/session/create            {instance, model_name} -> {session_id}
    POST   /agent/session/<id>/step         {advisor_feedback, max_steps} -> as agent_server
    GET    /agent/session/<id>/patch        {patch}: git diff from the instance commit
    DELETE /agent/session/<id>

Each session:
  - an ARM SWE-smith container ``e10cx-sess-<sid8>`` (``resolve_image_name``),
    checked out at the instance's branch, with the Codex package mounted
    read-only at /opt/codex (``--codex-pkg``), on the host network so Codex
    reaches the session's proxy on 127.0.0.1;
  - a proxy on a free local port: every Codex request goes through
    ``CodexStepper.on_request`` (codex_session.py), which counts the step,
    records features, holds the request at advice turns and shapes the body,
    then on to the student vLLM (``--student-url``, default
    http://127.0.0.1:8110/v1, served name "student") with E7's retry loop.
    While a request is held the proxy has already started its SSE response
    and sends ``: keepalive`` comments, so Codex does not time out;
  - ``codex exec`` started at create time with mini-swe-agent's task message
    (codex_mini); its first request waits for the first /step's advice;
  - /etc/codex/requirements.toml turning unified_exec off, so commands run
    with mini-swe-agent's 60 s timeout (codex_session.COMMAND_TIMEOUT_MS).

Session logs go to ``--log-dir`` as ``<YYYYmmdd_HHMMSS>_<instance>_<sid8>.jsonl``
(the name trajectories.save_student_files looks for), with agent_server.py's
entry types plus Codex's settings; Codex's own event stream is kept beside it
as ``….codex_events.jsonl``.

Usage (on the Spark, venv ~/venvs/e10cx-agent):
    SWESMITH_IMAGE_OVERRIDE=hecate/swesmith.arm64.jd_1776_tenacity.0d40e76f:e10 \\
    python -m advisor_models.swe_smith.codex_agent_server --host 127.0.0.1 --port 8091 \\
        --log-dir ~/e10-cx-logs/<gate>/agent-sessions --codex-pkg ~/e10-cx/codex-pkg
"""

import argparse
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from flask import Flask, jsonify, request

from .codex_proxy import (
    RETRY_BACKOFF_MAX_S,
    RETRY_BACKOFF_S,
    RETRY_STATUSES,
    UPSTREAM_ATTEMPTS,
    _completed_response,
)
from . import codex_mini
from .codex_session import (CODEX_REQUIREMENTS, CODEX_REQUIREMENTS_PATH, COMMAND_MAX_OUTPUT_TOKENS,
                            COMMAND_TIMEOUT_MS, CodexStepper, advisor_messages, codex_config, student_view)
from .codex_stream import StreamFixer
from .container_backend import KubeBackend, use_k8s
from .features import diff_hash
from .images import resolve_image_name

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

REPO_DIR = "/testbed"
CODEX_DIR = "/opt/codex"
CODEX_HOME = "/opt/codexhome"
STUDENT_MODEL = "student"
CODEX_TIMEOUT_S = 45 * 60
KEEPALIVE_S = 15.0

app = Flask(__name__)


def _docker(*args: str, timeout: int = 300, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
    if check and proc.returncode != 0:
        raise RuntimeError(f"docker {args[0]} failed: {proc.stderr.strip()[:500]}")
    return proc


def _sse_failed(message: str) -> bytes:
    payload = {"type": "response.failed",
               "response": {"id": f"resp_e10cx_{uuid.uuid4().hex[:8]}", "status": "failed",
                            "error": {"code": "server_error", "message": message}}}
    return f"event: response.failed\ndata: {json.dumps(payload)}\n\n".encode()


def _sse_final_message(text: str) -> bytes:
    """A complete response with one assistant message and no tool call: Codex
    takes it as the end of its turn and exits."""
    rid = f"resp_e10cx_{uuid.uuid4().hex[:8]}"
    item = {"type": "message", "id": f"msg_e10cx_{uuid.uuid4().hex[:8]}", "role": "assistant",
            "status": "completed", "content": [{"type": "output_text", "text": text, "annotations": []}]}
    events = [
        {"type": "response.created", "response": {"id": rid, "status": "in_progress", "output": []}},
        {"type": "response.output_item.added", "output_index": 0, "item": dict(item, content=[])},
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": "response.completed", "response": {
            "id": rid, "object": "response", "status": "completed", "output": [item],
            "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
                      "input_tokens_details": {"cached_tokens": 0},
                      "output_tokens_details": {"reasoning_tokens": 0}}}},
    ]
    return b"".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in events)


def turn_failures(events_path: Path) -> List[str]:
    """Messages of Codex turn.failed events (as eval_codex.turn_failures)."""
    out = []
    if not events_path.exists():
        return out
    for line in events_path.read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "turn.failed":
            out.append(str((event.get("error") or {}).get("message", "")))
    return out


def make_proxy_handler(stepper: CodexStepper, student_url: str):
    upstream_base = student_url.rstrip("/")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _upstream(self) -> str:
            path = self.path[len("/v1"):] if self.path.startswith("/v1") else self.path
            return upstream_base + path

        def _send_json(self, status: int, payload: Dict[str, Any]):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _start_stream(self, status: int = 200, content_type: str = "text/event-stream"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.flush()

        def _chunk(self, data: bytes) -> bool:
            try:
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError):
                return False

        def _end(self):
            try:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            self.close_connection = True

        def do_GET(self):
            try:
                resp = requests.get(self._upstream(), timeout=60)
                data = resp.content
                self.send_response(resp.status_code)
                self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except requests.RequestException as e:
                self._send_json(502, {"error": {"message": f"e10cx proxy: {e}"}})

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if not self.path.rstrip("/").endswith("/responses"):
                self._send_json(404, {"error": {"message": f"e10cx proxy: unsupported path {self.path}"}})
                return
            body = json.loads(raw)
            started = [False]

            def on_pause():
                if not started[0]:
                    self._start_stream()
                    started[0] = True

            def ask():
                return stepper.on_request(body, on_pause=on_pause,
                                          keepalive=lambda: self._chunk(b": keepalive\n\n"),
                                          keepalive_s=KEEPALIVE_S)

            # One Codex request can take several student steps: a reply that is
            # not exactly one exec_command call is a format error (as
            # mini-swe-agent's), shown to the student and asked again
            # (stepper.check_response). Each reply is therefore read whole
            # before any of it goes to Codex; the stream is opened first, so
            # Codex waits on an open stream (stream_idle_timeout_ms 1 h).
            out = ask()
            while True:
                if out is None:
                    if stepper.submitted:
                        # mini-swe-agent's Submitted: end Codex's turn cleanly.
                        if not started[0]:
                            self._start_stream()
                        self._chunk(_sse_final_message(codex_mini.SUBMIT_MARKERS[1]))
                        self._end()
                        return
                    message = "step cap reached" if stepper.cap_hit else "session ended"
                    if started[0]:
                        self._chunk(_sse_failed(message))
                        self._end()
                    else:
                        self._send_json(400, {"error": {"message": message, "type": "invalid_request_error"}})
                    return
                if not started[0]:
                    on_pause()

                # Model errors are retried here with backoff, as in E7's proxy; one
                # request to the student is one step however many attempts it takes.
                resp, detail = None, ""
                for attempt in range(1, UPSTREAM_ATTEMPTS + 1):
                    try:
                        resp = requests.post(self._upstream(), json=out, stream=True, timeout=600,
                                             headers={"Accept": "text/event-stream"})
                    except requests.RequestException as e:
                        resp, status, detail = None, None, repr(e)[:2000]
                    else:
                        if resp.status_code < 400 and "text/event-stream" in resp.headers.get("Content-Type", ""):
                            break
                        status, detail = resp.status_code, resp.text[:2000]
                    stepper.log({"type": "upstream_error", "status": status, "attempt": attempt, "body": detail})
                    if status is not None and status < 400:
                        break  # not an event stream: not retried
                    if status is not None and status not in RETRY_STATUSES:
                        break
                    if attempt < UPSTREAM_ATTEMPTS:
                        time.sleep(min(RETRY_BACKOFF_S * 2 ** (attempt - 1), RETRY_BACKOFF_MAX_S))

                if (resp is None or resp.status_code >= 400
                        or "text/event-stream" not in resp.headers.get("Content-Type", "")):
                    stepper.record_response(None, ok=False)
                    self._chunk(_sse_failed(f"e10cx proxy: model request failed: {detail[:500]}"))
                    self._end()
                    return

                raw_reply = b"".join(c for c in resp.iter_content(chunk_size=None) if c)
                completed = _completed_response(raw_reply.decode("utf-8", errors="replace"))
                stepper.record_response(completed, ok=completed is not None)
                if completed is None:
                    self._chunk(_sse_failed("e10cx proxy: model stream ended without response.completed"))
                    self._end()
                    return
                # vLLM's event stream is fixed on the way to Codex (codex_stream.py):
                # text before a tool call filled in, exec_command given the 60 s
                # command timeout and an uncut output.
                fixer = StreamFixer(COMMAND_TIMEOUT_MS, COMMAND_MAX_OUTPUT_TOKENS)
                data = fixer.feed(raw_reply) + fixer.finish()
                if stepper.check_response(completed, fixer.text):
                    stepper.record_stream_fixes(fixer.dropped_calls, fixer.filled_messages)
                    if data:
                        self._chunk(data)
                    self._end()
                    return
                out = ask()

    return Handler


class CodexSession:
    """One Codex student in one container, behind the agent-server API."""

    def __init__(self, session_id: str, instance: Dict[str, Any], model_name: str,
                 log_dir: Optional[str], codex_pkg: str, student_url: str):
        self.session_id = session_id
        self.instance = instance
        self.model_name = model_name
        self.codex_pkg = os.path.abspath(os.path.expanduser(codex_pkg))
        self.student_url = student_url
        self.container = f"e10cx-sess-{session_id[:8]}"
        self.created_at = self.last_accessed = time.time()
        self.original_commit: Optional[str] = None
        self.proc: Optional[subprocess.Popen] = None
        self.proxy: Optional[ThreadingHTTPServer] = None
        # As agent_server.py's step log: only messages after the system prompt
        # and the task (advisor_messages' first two).
        self.n_messages_logged = 2
        self._log_lock = threading.Lock()
        self._cleaned = False
        # E10 on Nautilus (E10_CONTAINER_BACKEND=k8s): the session container is a
        # pod; see container_backend.py. Otherwise Docker, as on the Spark.
        self.kube: Optional[KubeBackend] = KubeBackend() if use_k8s() else None

        self.log_dir = Path(log_dir).expanduser() if log_dir else None
        self.work_dir = Path(tempfile.mkdtemp(prefix=f"e10cx-{session_id[:8]}-"))
        stem = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_" \
               f"{instance.get('instance_id', 'unknown').replace('/', '_').replace(':', '_')}_{session_id[:8]}"
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.log_file: Optional[Path] = self.log_dir / f"{stem}.jsonl"
            self.events_path = self.log_dir / f"{stem}.codex_events.jsonl"
        else:
            self.log_file = None
            self.events_path = self.work_dir / "codex_events.jsonl"

        self.stepper = CodexStepper(model=STUDENT_MODEL, diff_hash_fn=self._diff_hash, log_fn=self._log)
        try:
            self._start()
        except Exception as e:
            logger.error(f"Session {session_id}: start failed: {e}", exc_info=True)
            self.cleanup()
            raise

    # ------------------------------------------------------------ setup

    def _start(self):
        instance_id = self.instance.get("instance_id", "")
        image = resolve_image_name(self.instance)
        if not image:
            raise ValueError(f"No image_name in instance {instance_id}")
        if self.kube:
            # The Codex package comes from E10_CODEX_IMAGE (initContainer), not a host path.
            self.kube.start(self.container, image, ["sleep", "4h"], role="sess", workdir=REPO_DIR,
                            with_codex=True)
        else:
            if not Path(self.codex_pkg, "bin", "codex").exists():
                raise FileNotFoundError(f"no Codex binary under {self.codex_pkg}")
            _docker("run", "-d", "--rm", "--network", "host", "--name", self.container,
                    "-v", f"{self.codex_pkg}:{CODEX_DIR}:ro", "-w", REPO_DIR, image, "sleep", "4h")
        self._exec("git", "fetch", "--all", timeout=120, check=False)
        self._exec("git", "checkout", instance_id)
        self.original_commit = self._exec("git", "rev-parse", "HEAD").stdout.strip()

        # On the Spark, Codex shares the host network and reaches the proxy on
        # 127.0.0.1. A session pod has its own network: the proxy listens on all
        # interfaces and Codex calls this pod's IP (E10_PROXY_HOST).
        bind_host, proxy_host = "127.0.0.1", "127.0.0.1"
        if self.kube:
            proxy_host = os.environ.get("E10_PROXY_HOST", "").strip()
            if not proxy_host:
                raise RuntimeError("E10_PROXY_HOST (this pod's IP) is not set; session pods cannot reach the proxy")
            bind_host = "0.0.0.0"
        self.proxy = ThreadingHTTPServer((bind_host, 0), make_proxy_handler(self.stepper, self.student_url))
        threading.Thread(target=self.proxy.serve_forever, daemon=True).start()
        cfg = self.work_dir / "config.toml"
        cfg.write_text(codex_config(self.proxy.server_address[1], host=proxy_host))
        # Managed requirements: unified_exec off, so exec_command runs a command
        # to completion and kills it at timeout_ms (codex_session.COMMAND_TIMEOUT_MS).
        req = self.work_dir / "requirements.toml"
        req.write_text(CODEX_REQUIREMENTS)
        self._exec("mkdir", "-p", CODEX_HOME, CODEX_REQUIREMENTS_PATH.rsplit("/", 1)[0])
        if self.kube:
            self.kube.copy_in(str(cfg), self.container, f"{CODEX_HOME}/config.toml")
            self.kube.copy_in(str(req), self.container, CODEX_REQUIREMENTS_PATH)
        else:
            _docker("cp", str(cfg), f"{self.container}:{CODEX_HOME}/config.toml")
            _docker("cp", str(req), f"{self.container}:{CODEX_REQUIREMENTS_PATH}")

        self._log({"type": "initialization", "timestamp": datetime.now().isoformat(),
                   "session_id": self.session_id, "instance_id": instance_id,
                   "repo": self.instance.get("repo", "unknown"), "model_name": self.model_name,
                   "harness": "codex", "student_model": STUDENT_MODEL, "image": image,
                   "commit": self.original_commit,
                   "problem_statement": self.instance.get("problem_statement", ""),
                   "max_steps": self.stepper.step_limit, "command_timeout_ms": COMMAND_TIMEOUT_MS})

        # mini-swe-agent's task message (codex_mini.INSTANCE_TEMPLATE), with the
        # container's uname as agent_server.py renders it.
        uname = self._exec("uname", "-srvm", check=False).stdout
        task = codex_mini.task_message(self.instance.get("problem_statement", ""), uname)
        self.events_file = open(self.events_path, "w")
        self.stderr_file = open(self.work_dir / "codex_stderr.log", "w")
        codex_env = {"CODEX_HOME": CODEX_HOME, "E10CX_PROXY_KEY": "unused",
                     "PATH": f"{CODEX_DIR}/codex-path:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"}
        codex_argv = [f"{CODEX_DIR}/bin/codex", "exec", "--json", "--strict-config",
                      "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check", task]
        if self.kube:
            argv = self.kube.exec_argv(self.container, codex_argv, workdir=REPO_DIR, env=codex_env)
        else:
            argv = ["docker", "exec", "-w", REPO_DIR]
            for k, v in codex_env.items():
                argv += ["-e", f"{k}={v}"]
            argv += [self.container, *codex_argv]
        self.proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=self.events_file,
                                     stderr=self.stderr_file)
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        timed_out = False
        try:
            self.proc.wait(timeout=CODEX_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            timed_out = True
            self._exec("pkill", "-f", "codex", check=False)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        for f in (self.events_file, self.stderr_file):
            try:
                f.close()
            except Exception:
                pass
        error = self.stepper.exit_error(self.proc.returncode, turn_failures(self.events_path), timed_out)
        self._log({"type": "codex_exit", "exit_code": self.proc.returncode, "timed_out": timed_out,
                   "error": error, "summary": self.stepper.summary()})
        self.stepper.finish("codex_exit", error)

    # ------------------------------------------------------------ helpers

    def _exec(self, *argv: str, workdir: Optional[str] = None, timeout: int = 300,
              check: bool = True) -> subprocess.CompletedProcess:
        """``docker exec`` on the Spark, ``kubectl exec`` on Nautilus."""
        if self.kube:
            return self.kube.exec(self.container, argv, workdir=workdir, timeout=timeout, check=check)
        wd = ("-w", workdir) if workdir else ()
        return _docker("exec", *wd, self.container, *argv, timeout=timeout, check=check)

    def _log(self, entry: Dict[str, Any]):
        if not self.log_file:
            return
        entry = {"timestamp": datetime.now().isoformat(), "session_id": self.session_id, **entry}
        with self._log_lock:
            try:
                with open(self.log_file, "a") as f:
                    f.write(json.dumps(entry) + "\n")
            except Exception as e:
                logger.error(f"Error writing to log file {self.log_file}: {e}")

    def _git_diff(self) -> Optional[str]:
        if not self.original_commit:
            return None
        try:
            proc = self._exec("git", "diff", self.original_commit, workdir=REPO_DIR, timeout=60, check=False)
        except Exception:
            return None
        return proc.stdout if proc.returncode == 0 else None

    def _diff_hash(self) -> Optional[str]:
        diff = self._git_diff()
        return None if diff is None else diff_hash(diff)

    # ------------------------------------------------------------ API

    def execute_step(self, advisor_feedback: str, max_steps_per_call: int = 5) -> Dict[str, Any]:
        self.last_accessed = time.time()
        self._log({"type": "advisor_feedback", "step": self.stepper.step_counter + 1,
                   "total_agent_steps": self.stepper.summary()["steps"],
                   "advisor_feedback": advisor_feedback})
        result = self.stepper.step(advisor_feedback, max_steps_per_call)
        with self.stepper.cond:
            view, _ = student_view(self.stepper.last_items, self.stepper.advice, self.stepper.hidden)
        messages = advisor_messages(view)
        self._log({"type": "step_completion", "step": self.stepper.step_counter,
                   "total_agent_steps": result.get("total_steps"),
                   "agent_actions": messages[self.n_messages_logged:],
                   "observation_returned": result.get("observation", ""),
                   "terminated": result.get("terminated"), "error": result.get("error"), "cost": 0.0})
        self.n_messages_logged = len(messages)
        self.last_accessed = time.time()
        return result

    def get_patch(self) -> str:
        self.last_accessed = time.time()
        return self._git_diff() or ""

    def cleanup(self):
        if self._cleaned:
            return
        self._cleaned = True
        self.stepper.finish("cleanup")
        if self.proc and self.proc.poll() is None:
            self._exec("pkill", "-f", "codex", check=False, timeout=30)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.kube:
            self.kube.delete(self.container)
        else:
            _docker("rm", "-f", self.container, check=False, timeout=60)
        if self.proxy:
            self.proxy.shutdown()
            self.proxy.server_close()
        shutil.rmtree(self.work_dir, ignore_errors=True)


class CodexSessionManager:
    """As agent_server.AgentSessionManager; sessions start outside the lock so
    32 containers do not start one after another."""

    def __init__(self, max_sessions: int = 128, session_timeout: int = 600, log_dir: Optional[str] = None,
                 codex_pkg: str = "~/e10-cx/codex-pkg", student_url: str = "http://127.0.0.1:8110/v1"):
        self.max_sessions = max_sessions
        self.session_timeout = session_timeout
        self.log_dir = log_dir
        self.codex_pkg = codex_pkg
        self.student_url = student_url
        self.sessions: Dict[str, CodexSession] = {}
        self.starting = 0
        self.lock = threading.Lock()
        threading.Thread(target=self._cleanup_loop, daemon=True).start()

    def create_session(self, instance: Dict[str, Any], model_name: str) -> str:
        with self.lock:
            if len(self.sessions) + self.starting >= self.max_sessions:
                raise RuntimeError(f"Maximum sessions ({self.max_sessions}) reached. Please try again later.")
            self.starting += 1
        session_id = str(uuid.uuid4())
        try:
            session = CodexSession(session_id, instance, model_name, self.log_dir, self.codex_pkg, self.student_url)
        finally:
            with self.lock:
                self.starting -= 1
        with self.lock:
            self.sessions[session_id] = session
        logger.info(f"Session {session_id} created ({len(self.sessions)} active)")
        return session_id

    def get_session(self, session_id: str) -> Optional[CodexSession]:
        with self.lock:
            return self.sessions.get(session_id)

    def cleanup_session(self, session_id: str):
        with self.lock:
            session = self.sessions.pop(session_id, None)
        if session:
            session.cleanup()

    def _cleanup_loop(self):
        while True:
            time.sleep(60)
            now = time.time()
            with self.lock:
                stale = [sid for sid, s in self.sessions.items() if now - s.last_accessed > self.session_timeout]
            for sid in stale:
                logger.info(f"Session {sid} timed out (inactive for {self.session_timeout}s)")
                self.cleanup_session(sid)


session_manager: Optional[CodexSessionManager] = None


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "harness": "codex",
                    "active_sessions": len(session_manager.sessions),
                    "max_sessions": session_manager.max_sessions})


@app.route("/agent/session/create", methods=["POST"])
def create_session():
    try:
        data = request.get_json()
        if not data or "instance" not in data:
            return jsonify({"error": "Missing 'instance' in request"}), 400
        if data.get("extra_instruction"):
            return jsonify({"error": "extra_instruction is not supported by the Codex harness"}), 400
        session_id = session_manager.create_session(data["instance"], data.get("model_name", STUDENT_MODEL))
        return jsonify({"session_id": session_id, "status": "created"})
    except RuntimeError as e:
        logger.warning(f"Session creation failed: {e}")
        return jsonify({"error": str(e)}), 503
    except Exception as e:
        logger.error(f"Error in /agent/session/create: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route("/agent/session/<session_id>/step", methods=["POST"])
def execute_step(session_id: str):
    try:
        data = request.get_json()
        if not data or "advisor_feedback" not in data:
            return jsonify({"error": "Missing 'advisor_feedback' in request"}), 400
        session = session_manager.get_session(session_id)
        if not session:
            return jsonify({"error": "Session not found"}), 404
        return jsonify(session.execute_step(data["advisor_feedback"], data.get("max_steps", 5)))
    except Exception as e:
        logger.error(f"Error in /agent/session/{session_id}/step: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route("/agent/session/<session_id>/patch", methods=["GET"])
def get_patch(session_id: str):
    try:
        session = session_manager.get_session(session_id)
        if not session:
            return jsonify({"error": "Session not found"}), 404
        return jsonify({"patch": session.get_patch()})
    except Exception as e:
        logger.error(f"Error in /agent/session/{session_id}/patch: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route("/agent/session/<session_id>", methods=["DELETE"])
def cleanup_session(session_id: str):
    try:
        session_manager.cleanup_session(session_id)
        return jsonify({"status": "cleaned_up"})
    except Exception as e:
        logger.error(f"Error in DELETE /agent/session/{session_id}: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


def main():
    parser = argparse.ArgumentParser(description="E10 agent server, Codex student")
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--codex-pkg", default=os.path.expanduser("~/e10-cx/codex-pkg"))
    parser.add_argument("--student-url", default="http://127.0.0.1:8110/v1")
    parser.add_argument("--session-timeout", type=int, default=600)
    parser.add_argument("--max-sessions", type=int, default=128)
    args = parser.parse_args()

    global session_manager
    session_manager = CodexSessionManager(args.max_sessions, args.session_timeout, args.log_dir,
                                          args.codex_pkg, args.student_url)
    logger.info(f"Codex agent server on {args.host}:{args.port}, student {args.student_url}, "
                f"Codex {args.codex_pkg}, logs {args.log_dir}")
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
