"""E10 Codex harness: the step protocol between Codex and the training env.

mini-swe-agent's agent server runs the student a few steps at a time: each
``/step`` call adds the advice to the last message, runs ``max_steps`` student
steps, and returns an observation for the next advice turn. Codex instead runs
on its own until it is done. ``CodexStepper`` makes it behave like the former.
Every request Codex sends to the model passes through the session's proxy,
which calls ``on_request``; one request to the student is one student step
(as in E7's Codex pilot), a format error included, as in mini-swe-agent. At a pause point the request is held until the next ``/step`` brings
the advice, so the advisor (the policy being trained) decides what the student
sees before its next step, exactly where mini-swe-agent's ``add_advice`` puts
it.

Pause points: request 1 (before the first student step), then every
``max_steps`` requests after the previous pause. ``step("", 40)`` (arm A) runs
the whole session with one empty advice block, as mini-swe-agent does.

What the request to the model looks like (``prepare_body``):
  - only the tools in ``ALLOWED_TOOLS`` (the one shell tool), with its
    parameters cut to ``SHELL_PARAMS``. Codex 0.164 ignores the config
    switches for this (stub findings, 22 Nov), so the proxy does it on every
    request; the tools Codex offered are logged;
  - one tool call per response (``parallel_tool_calls`` false); a reply with
    no call or several is a format error (``check_response``), as
    mini-swe-agent's parse_action wants exactly one bash block;
  - no reasoning fields (the student does not reason); at most
    MAX_REPLY_TOKENS (8,192) per reply, mini-swe-agent's;
  - the conversation mini-swe-agent's student would see (``student_view``,
    texts in ``codex_mini``): its system prompt and task message in place of
    Codex's, command results as its observations and timeout message, and
    the format errors, which Codex never sees, re-inserted;
  - every advice given so far re-applied: Codex resends its own history on each
    request, without the advice (``codex_proxy`` explains the keying);
  - the input reshaped for Qwen3-Coder's chat template as vLLM 0.20 renders it
    (``student_input``; ~/e10-cx-work/vllm-check/FINDINGS.md).

Commands run with mini-swe-agent's 60 s timeout (COMMAND_TIMEOUT_MS), and
Codex never compacts the history (CODEX_CONTEXT_WINDOW).

A session ends when the student submits (``echo
COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT``, as in mini-swe-agent; the proxy then
ends Codex's turn), the 40-step cap is hit (request 41 is refused, as in E7),
Codex exits, or ``fail`` is called. Errors E7's Codex runner treated as
infrastructure failures, not unresolved attempts, are session errors here too.

No Flask, Docker, Codex or network: unit-tested offline.
"""

import copy
import json
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import codex_mini
from .codex_features import _EXITED, _OUTPUT_MARK, parse_shell_call, record_new_items, tool_names
from .codex_proxy import OUTPUT_TYPES, _parts_text, append_text, format_advice, item_key
from .config import build_advisor_observation
from .features import FeatureTracker

STEP_LIMIT = 40
# The one tool the student gets, and the arguments it may pass: a command and
# where to run it, like mini-swe-agent's single bash block (stub findings
# option (a)).
ALLOWED_TOOLS = ("exec_command",)
SHELL_PARAMS = ("cmd", "workdir")
# Command timeout, mini-swe-agent's (agent_server.py: DockerEnvironment
# timeout=60): a command still running after 60 s is killed and counts as a
# timed-out step. Codex 0.164's exec_command would otherwise yield after 10 s
# and leave the command running behind a session id the student cannot poll.
# Two parts (Codex 0.164 source, core/src/tools/spec_plan.rs and
# tools/handlers/unified_exec/exec_command.rs):
#   - CODEX_REQUIREMENTS, written to /etc/codex/requirements.toml in the
#     session container, turns unified_exec off. That is the only setting that
#     does; exec_command is then registered "one-shot": it runs the command to
#     completion and kills it after timeout_ms (default 10 s, not clamped), and
#     write_stdin is not offered at all;
#   - the proxy's StreamFixer sets timeout_ms on every exec_command call the
#     student makes (the student is not offered the parameter), and
#     student_input takes it out of past calls again, so the student never sees
#     it, as mini-swe-agent's student never sees its timeout.
COMMAND_TIMEOUT_MS = 60_000
# Codex 0.164 cuts a command's output to its truncation limit (10,000 bytes
# for an unknown model) before the proxy sees it; mini-swe-agent shows the
# first and last 5,000 characters of anything over 10,000 with a warning. The
# call gets a large max_output_tokens and Codex a large tool_output_token_limit
# (codex_config), so the proxy sees the whole output and applies
# mini-swe-agent's rule itself (codex_mini.observation).
COMMAND_MAX_OUTPUT_TOKENS = 1_000_000
# mini-swe-agent's per-reply limit (LitellmModel's default max_tokens).
MAX_REPLY_TOKENS = 8192
CODEX_REQUIREMENTS_PATH = "/etc/codex/requirements.toml"
CODEX_REQUIREMENTS = "[features]\nunified_exec = false\n"
# Arguments the proxy adds to the student's calls, removed again before the
# student sees its own history.
INJECTED_ARGS = ("timeout_ms", "max_output_tokens")
# Private field: an item's advice/format-error key, computed on Codex's own
# list before anything is inserted; removed before the request goes out.
KEY_FIELD = "_e10_key"
_WALL_TIME = re.compile(r"^Wall time: ([0-9.]+) seconds", re.MULTILINE)
_ENV_CONTEXT = "<environment_context>"
# Below RemoteAgentClient's 600 s request timeout, so a slow step returns an
# error instead of the client timing out.
STEP_TIMEOUT_S = 570.0


def _items(body: Dict[str, Any]) -> List[Dict[str, Any]]:
    items = body.get("input")
    if isinstance(items, str):
        return [{"type": "message", "role": "user", "content": items}]
    return list(items or [])


def _user_message(text: str) -> Dict[str, Any]:
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


def filter_tools(tools: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """The allowed tools only, each shell tool cut to SHELL_PARAMS."""
    kept = []
    for tool in tools or []:
        if tool.get("name") not in ALLOWED_TOOLS:
            continue
        tool = copy.deepcopy(tool)
        params = tool.get("parameters")
        if isinstance(params, dict) and isinstance(params.get("properties"), dict):
            params["properties"] = {k: v for k, v in params["properties"].items() if k in SHELL_PARAMS}
            if isinstance(params.get("required"), list):
                params["required"] = [k for k in params["required"] if k in SHELL_PARAMS]
        kept.append(tool)
    return kept


def apply_advice(items: List[Dict[str, Any]], advice: List[Tuple[str, str]]) -> Tuple[List[Dict[str, Any]], int]:
    """Items with every past advice appended to the item it was given on.

    Same rule as codex_proxy.RunState.apply_advice: an item without text to
    extend gets the advice as a new user message right after it. Returns the
    items and how many advices were lost (their item is no longer in the input,
    e.g. after a Codex compaction).
    """
    items = copy.deepcopy(items)
    keys = {item.get(KEY_FIELD) or item_key(item, i): i for i, item in enumerate(items)}
    inserts, lost = [], 0
    for key, text in advice:
        if key not in keys:
            lost += 1
            continue
        idx = keys[key]
        if not append_text(items[idx], text):
            inserts.append((idx, text))
    for idx, text in sorted(inserts, reverse=True):
        items.insert(idx + 1, {"type": "message", "role": "user",
                               "content": [{"type": "input_text", "text": text}]})
    return items, lost


def tag_keys(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Shallow copies of Codex's items, each with its key (``item_key``) in KEY_FIELD."""
    return [dict(item, **{KEY_FIELD: item_key(item, i)}) for i, item in enumerate(items)]


def command_result(output: str, command: Optional[str]) -> Optional[str]:
    """A Codex exec_command result as mini-swe-agent shows it; None if not one.

    Codex's text is a header ("Wall time: …", "Process exited with code N")
    then "Output:" and the output. One-shot exec (unified_exec off) gives no
    exit code when it killed the command at timeout_ms; a run that reached the
    timeout counts as timed out either way.
    """
    mark = _OUTPUT_MARK.search(output)
    if not mark:
        return None
    head, body = output[:mark.start()], output[mark.end():]
    code = _EXITED.search(head)
    wall = _WALL_TIME.search(head)
    timed_out = code is None or (wall is not None and float(wall.group(1)) >= COMMAND_TIMEOUT_MS / 1000 - 0.5)
    if timed_out:
        return codex_mini.timeout_message(command or "", body)
    return codex_mini.observation(int(code.group(1)), body)


def mini_outputs(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Items with every shell result rewritten as mini-swe-agent's observation.

    Results Codex wrote itself without a command header (e.g. "failed to parse
    function arguments") are kept as they are.
    """
    commands: Dict[str, Optional[str]] = {}
    out = []
    for item in items:
        if item.get("type") == "function_call":
            commands[item.get("call_id")] = parse_shell_call(item)
        elif item.get("type") in OUTPUT_TYPES and item.get("call_id") in commands:
            text = command_result(_parts_text(item.get("output")), commands[item.get("call_id")])
            if text is not None:
                item = dict(item, output=text)
        out.append(item)
    return out


def insert_hidden(items: List[Dict[str, Any]], hidden: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Items with each format-error exchange put right after the item it followed."""
    out = []
    for item in items:
        out.append(item)
        extra = hidden.get(item.get(KEY_FIELD))
        if extra:
            out.extend(copy.deepcopy(extra))
    return out


def student_view(items: List[Dict[str, Any]], advice: List[Tuple[str, str]],
                 hidden: Dict[str, List[Dict[str, Any]]]) -> Tuple[List[Dict[str, Any]], int]:
    """Codex's items as the student's conversation, before student_input's
    reshaping: mini-swe-agent's results, the advice, the format errors."""
    items, lost = apply_advice(mini_outputs(tag_keys(items)), advice)
    return insert_hidden(items, hidden), lost


def advisor_messages(view: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """The student's conversation as mini-swe-agent's message list (role,
    content), for the advisor's observation and the session log: a tool call
    is shown as the ```bash block mini-swe-agent's student writes, its result
    as the user message that follows."""
    messages: List[Dict[str, str]] = []
    for m in student_input(view):
        role = m.get("role")
        if m.get("type") in OUTPUT_TYPES:
            messages.append({"role": "user", "content": _parts_text(m.get("output"))})
        elif role == "assistant":
            text = _parts_text(m.get("content"))
            for call in m.get("tool_calls") or []:
                try:
                    cmd = json.loads(call["function"]["arguments"]).get("cmd", "")
                except (ValueError, KeyError, AttributeError, TypeError):
                    cmd = call.get("function", {}).get("arguments", "")
                text = f"{text}\n\n```bash\n{cmd}\n```" if text else f"```bash\n{cmd}\n```"
            messages.append({"role": "assistant", "content": text})
        elif role in ("system", "user"):
            messages.append({"role": role, "content": _parts_text(m.get("content"))})
    return messages


def _tool_arguments(raw: Any) -> str:
    """A past call's arguments as a JSON object string vLLM can parse.

    vLLM 0.20 json.loads every past tool call's arguments before rendering the
    chat template (chat_utils._postprocess_messages); one call the student
    wrote malformed would otherwise fail every later request of the session
    (FINDINGS 2.3). Codex already answered such a call with "failed to parse
    function arguments"; the student sees its raw text under one key.
    Arguments the proxy added (INJECTED_ARGS) are removed.
    """
    if isinstance(raw, str):
        try:
            args = json.loads(raw)
        except ValueError:
            args = None
        if isinstance(args, dict):
            if not any(k in args for k in INJECTED_ARGS):
                return raw
            return json.dumps({k: v for k, v in args.items() if k not in INJECTED_ARGS})
    elif raw is None:
        return "{}"
    return json.dumps({"invalid_arguments": raw if isinstance(raw, str) else json.dumps(raw)})


def student_input(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The student's conversation (``student_view``) shaped for Qwen3-Coder under vLLM 0.20.

    - The system message is mini-swe-agent's (``codex_mini.system_prompt``),
      not Codex's: Codex's developer and system messages (its own prompt, the
      skills and permissions blocks) and its ``<environment_context>`` user
      message are left out, so the student sees what mini-swe-agent's sees: a
      system prompt, then the task. A single system message also matters for
      the template: Qwen3-Coder's only takes messages[0] as the system prompt
      if its role is "system", and has no "developer" role (FINDINGS 2.1).
    - An assistant message and the function calls after it become one chat-format
      assistant message with ``tool_calls`` (vLLM passes such dicts through
      unchanged): one assistant turn, text then ``<tool_call>``, as Qwen3-Coder
      generated it, instead of a separate (possibly empty) text turn
      (FINDINGS 2.2). Assistant messages left with no text and no calls are dropped.
    - Arguments are made parseable and the proxy's own (INJECTED_ARGS) removed
      (``_tool_arguments``); reasoning items are dropped (vLLM rejects
      encrypted reasoning; the student has none); KEY_FIELD is removed.
    Codex's own items are not modified.
    """
    out: List[Dict[str, Any]] = [{"type": "message", "role": "system", "content": codex_mini.system_prompt()}]
    turn: Optional[Dict[str, Any]] = None  # the assistant turn being built
    for item in items:
        item = {k: v for k, v in item.items() if k != KEY_FIELD}
        item_type = item.get("type", "message")
        if item_type == "reasoning":
            continue
        if item_type == "message" and item.get("role") in ("developer", "system"):
            continue
        if (item_type == "message" and item.get("role") == "user"
                and _parts_text(item.get("content")).lstrip().startswith(_ENV_CONTEXT)):
            continue
        if item_type == "message" and item.get("role") == "assistant":
            turn = {"role": "assistant", "content": _parts_text(item.get("content"))}
            out.append(turn)
            continue
        if item_type == "function_call":
            call = {"id": item.get("call_id"), "type": "function",
                    "function": {"name": item.get("name"), "arguments": _tool_arguments(item.get("arguments"))}}
            if turn is None:
                turn = {"role": "assistant", "content": ""}
                out.append(turn)
            turn.setdefault("tool_calls", []).append(call)
            continue
        turn = None
        out.append(copy.deepcopy(item))
    return [m for m in out
            if not ("type" not in m and m.get("role") == "assistant"
                    and not m.get("content") and not m.get("tool_calls"))]


def prepare_body(body: Dict[str, Any], items: List[Dict[str, Any]], model: str) -> Dict[str, Any]:
    out = dict(body)
    out["input"] = student_input(items)
    out["model"] = model
    out["tools"] = filter_tools(body.get("tools"))
    out["parallel_tool_calls"] = False
    out["max_output_tokens"] = MAX_REPLY_TOKENS
    out.pop("reasoning", None)
    include = [x for x in out.get("include") or [] if not str(x).startswith("reasoning")]
    if include:
        out["include"] = include
    else:
        out.pop("include", None)
    return out


class CodexStepper:
    """One Codex session's steps, advice and features, shared by the proxy's
    request threads and the ``/step`` caller."""

    def __init__(
        self,
        model: str = "student",
        step_limit: int = STEP_LIMIT,
        diff_hash_fn: Callable[[], Optional[str]] = lambda: None,
        log_fn: Callable[[Dict[str, Any]], None] = lambda entry: None,
    ):
        self.model = model
        self.step_limit = step_limit
        self.diff_hash_fn = diff_hash_fn
        self.log = log_fn
        self.cond = threading.Condition()
        self.features = FeatureTracker()

        self.n_requests = 0          # requests seen = student steps started
        self.pause_at = 1            # the request that waits for the next advice
        self.paused_n: Optional[int] = None
        self.pending_advice: Optional[str] = None
        self.advice: List[Tuple[str, str]] = []
        self.step_counter = 0        # /step calls, as agent_server's step_counter
        self.n_items_seen = 0
        self.last_items: List[Dict[str, Any]] = []

        self.finished = False
        self.cap_hit = False
        self.finish_reason: Optional[str] = None
        self.error: Optional[str] = None

        self.offered_tools: Optional[List[str]] = None
        self.responses_ok = 0
        self.output_tokens = 0
        self.failed_requests = 0
        self.disallowed_calls = 0
        self.extra_calls_dropped = 0   # calls the StreamFixer dropped (none since format errors: kept as a check)
        self.messages_filled = 0       # empty message items given their streamed text
        self.advice_lost = 0
        # Format errors (a reply with no exec_command call, or several): the
        # student's reply and mini-swe-agent's format error, which Codex never
        # sees, kept by the key of the item they follow (check_response).
        self.hidden: Dict[str, List[Dict[str, Any]]] = {}
        self.format_errors = 0
        self.submitted = False         # echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT ran

    # ------------------------------------------------------------ proxy side

    def on_request(
        self,
        body: Dict[str, Any],
        on_pause: Callable[[], None] = lambda: None,
        keepalive: Callable[[], None] = lambda: None,
        keepalive_s: float = 15.0,
    ) -> Optional[Dict[str, Any]]:
        """One Codex request: the body to send to the model, or None to refuse it.

        Blocks at a pause point until ``step`` brings advice. ``on_pause`` is
        called once before blocking (the proxy sends its stream headers then)
        and ``keepalive`` every ``keepalive_s`` while blocked.
        """
        with self.cond:
            if self.finished:
                return None
            items = _items(body)
            if self._submission(items[self.n_items_seen:]):
                # mini-swe-agent's Submitted: the session ends after that
                # command; the proxy tells Codex its turn is over.
                self.submitted = True
                self.finished = True
                self.finish_reason = "submitted"
                self.log({"type": "submitted", "request": self.n_requests})
                self.cond.notify_all()
                return None
            self.n_requests += 1
            n = self.n_requests
            if n > 1:
                record_new_items(self.features, items[self.n_items_seen:], self.diff_hash_fn)
            self.n_items_seen = len(items)
            self.last_items = items

            if body.get("previous_response_id"):
                self._fail("Codex sent previous_response_id; its history is not resent")
                return None
            if n == 1:
                self.offered_tools = tool_names(body.get("tools"))
                kept = tool_names(filter_tools(body.get("tools")))
                self.log({"type": "codex_settings", "offered_tools": self.offered_tools,
                          "tools_sent": kept, "model": body.get("model"),
                          "reasoning": body.get("reasoning")})
                if kept != list(ALLOWED_TOOLS):
                    self._fail(f"Codex did not offer the shell tool {ALLOWED_TOOLS}: {self.offered_tools}")
                    return None
            if n > self.step_limit:
                self.cap_hit = True
                self.log({"type": "cap", "request": n})
                self.cond.notify_all()
                return None

            if n == self.pause_at:
                self.paused_n = n
                self.cond.notify_all()
                on_pause()
                while self.pending_advice is None and not self.finished:
                    self.cond.wait(keepalive_s)
                    if self.pending_advice is None and not self.finished:
                        keepalive()
                if self.finished:
                    return None
                key = item_key(items[-1], len(items) - 1) if items else f"message@{len(items)}"
                # Empty advice still gets the wrapper, as mini-swe-agent's add_advice.
                # It goes on the last message the student saw: a format error
                # if the last reply was one, else Codex's last item.
                text = format_advice(self.pending_advice)
                tail = self.hidden.get(key)
                if tail:
                    if not append_text(tail[-1], text):
                        tail.append(_user_message(text))
                else:
                    self.advice.append((key, text))
                self.pending_advice = None
                self.paused_n = None

            view, lost = student_view(items, self.advice, self.hidden)
            self.advice_lost = max(self.advice_lost, lost)
            return prepare_body(body, view, self.model)

    def _submission(self, new_items: List[Dict[str, Any]]) -> bool:
        """A new shell result whose output's first line is the submit marker."""
        for item in new_items:
            if item.get("type") in OUTPUT_TYPES:
                text = _parts_text(item.get("output"))
                mark = _OUTPUT_MARK.search(text)
                if mark and codex_mini.is_submission(text[mark.end():]):
                    return True
        return False

    def check_response(self, response: Optional[Dict[str, Any]], text: str = "") -> bool:
        """True if the reply has exactly one exec_command call, as
        mini-swe-agent's parse_action wants exactly one bash block.

        Otherwise the reply is not passed to Codex: the reply (``text``, its
        streamed words, and its calls) and mini-swe-agent's format error are
        kept to show the student after the last item, and the proxy asks the
        student again, which is the next step, as mini-swe-agent's format
        error costs a step.
        """
        output = (response or {}).get("output") or []
        calls = [i for i in output if i.get("type") == "function_call"]
        if len(calls) == 1 and calls[0].get("name") in ALLOWED_TOOLS:
            return True
        with self.cond:
            items = self.last_items
            key = item_key(items[-1], len(items) - 1) if items else "message@0"
            extra: List[Dict[str, Any]] = []
            if text:
                extra.append({"type": "message", "role": "assistant",
                              "content": [{"type": "output_text", "text": text}]})
            error = codex_mini.format_error(len(calls))
            if calls:
                for i, call in enumerate(calls):
                    extra.append({"type": "function_call", "call_id": call.get("call_id"),
                                  "name": call.get("name"), "arguments": call.get("arguments")})
                for i, call in enumerate(calls):
                    extra.append({"type": "function_call_output", "call_id": call.get("call_id"),
                                  "output": error if i == 0 else ""})
            else:
                extra.append(_user_message(error))
            self.hidden.setdefault(key, []).extend(extra)
            self.format_errors += 1
            self.log({"type": "format_error", "request": self.n_requests, "actions": len(calls),
                      "names": [c.get("name") for c in calls]})
            return False

    def record_response(self, response: Optional[Dict[str, Any]], ok: bool) -> None:
        """A finished model response (``response.completed``), or a failed request."""
        with self.cond:
            if not ok or response is None:
                self.failed_requests += 1
                return
            self.responses_ok += 1
            self.output_tokens += (response.get("usage") or {}).get("output_tokens", 0) or 0
            for item in response.get("output") or []:
                if item.get("type") == "function_call" and item.get("name") not in ALLOWED_TOOLS:
                    self.disallowed_calls += 1

    def record_stream_fixes(self, dropped_calls: int, filled_messages: int) -> None:
        """What the proxy's StreamFixer changed in one response."""
        with self.cond:
            self.extra_calls_dropped += dropped_calls
            self.messages_filled += filled_messages
            if dropped_calls or filled_messages:
                self.log({"type": "stream_fix", "request": self.n_requests,
                          "dropped_calls": dropped_calls, "filled_messages": filled_messages})

    def finish(self, reason: str, error: Optional[str] = None) -> None:
        """Codex has exited (or the session is being torn down)."""
        with self.cond:
            if not self.finished:
                self.finished = True
                self.finish_reason = reason
                if error and not self.error:
                    self.error = error
            self.cond.notify_all()

    def _fail(self, error: str) -> None:
        if not self.error:
            self.error = error
        self.finished = True
        self.finish_reason = self.finish_reason or "error"
        self.log({"type": "error", "error": error})
        self.cond.notify_all()

    def fail(self, error: str) -> None:
        with self.cond:
            self._fail(error)

    def exit_error(self, exit_code: Optional[int], turn_failures: List[str], timed_out: bool) -> Optional[str]:
        """E7's checks on a finished Codex run (eval_codex.run_instance)."""
        with self.cond:
            if self.error:
                return self.error
            if self.output_tokens == 0:
                return f"no successful model response ({self.failed_requests} failed requests)"
            if self.failed_requests:
                return f"model request failed after retries ({self.failed_requests} requests)"
            if turn_failures and not self.cap_hit:
                return f"Codex turn failed: {turn_failures[-1][:300]}"
            if timed_out:
                return "Codex exceeded its time limit"
            return None

    # ------------------------------------------------------------ /step side

    def _ended(self) -> bool:
        return self.finished or self.cap_hit

    def _wait(self, predicate: Callable[[], bool], deadline: float) -> bool:
        while not predicate():
            remaining = deadline - time.time()
            if remaining <= 0:
                return False
            self.cond.wait(min(remaining, 1.0))
        return True

    def step(self, advice: str, max_steps: int = 5, timeout: float = STEP_TIMEOUT_S) -> Dict[str, Any]:
        """Give the advice, run up to max_steps student steps, return as agent_server does."""
        deadline = time.time() + timeout
        with self.cond:
            self.step_counter += 1
            if self._ended():
                return self._result(error=self.error or "Session already terminated")
            # The first call can come before Codex has sent its first request.
            if not self._wait(lambda: self.paused_n == self.pause_at or self._ended(), deadline):
                self._fail(f"Codex did not reach advice turn {self.step_counter} within {timeout:.0f} s")
                return self._result()
            if self._ended():
                return self._result()
            self.pending_advice = advice
            self.pause_at += max(1, int(max_steps))
            self.cond.notify_all()
            if not self._wait(lambda: self.paused_n == self.pause_at or self._ended(), deadline):
                self._fail(f"{max_steps} student steps took longer than {timeout:.0f} s")
            return self._result()

    def _result(self, error: Optional[str] = None) -> Dict[str, Any]:
        # Called with self.cond held.
        terminated = self._ended()
        steps = (self.paused_n - 1) if (self.paused_n is not None and not terminated) else min(self.n_requests, self.step_limit)
        result: Dict[str, Any] = {
            "terminated": terminated,
            "total_steps": steps,
            "cost": 0.0,
            "rolling_summary": "",
            "last_summarized_step": 0,
        }
        error = error or self.error
        if error:
            result["error"] = error
        if not terminated:
            items, _ = student_view(self.last_items, self.advice, self.hidden)
            result["observation"], _, _, _ = build_advisor_observation(
                agent_history=advisor_messages(items), rolling_summary="",
                last_summarized_step=0, current_step=steps)
            result["features"] = self.features.snapshot(advice_turn=self.step_counter)
        else:
            result["observation"] = ""
        return result

    def summary(self) -> Dict[str, Any]:
        with self.cond:
            return {
                "steps": min(self.n_requests, self.step_limit),
                "cap_hit": self.cap_hit,
                "finish_reason": self.finish_reason,
                "error": self.error,
                "advice_delivered": len(self.advice),
                "advice_lost": self.advice_lost,
                "format_errors": self.format_errors,
                "submitted": self.submitted,
                "offered_tools": self.offered_tools,
                "responses_ok": self.responses_ok,
                "output_tokens": self.output_tokens,
                "failed_requests": self.failed_requests,
                "disallowed_calls": self.disallowed_calls,
                "extra_calls_dropped": self.extra_calls_dropped,
                "messages_filled": self.messages_filled,
            }


# What Codex is told the model's context window is. Codex compacts (summarizes
# and drops) history at 90% of it, and no setting turns that off; mini-swe-agent
# never compacts. Far above the student's real 65,536 (vLLM --max-model-len),
# so Codex never compacts and an over-long conversation fails at vLLM, as
# under mini-swe-agent.
CODEX_CONTEXT_WINDOW = 100_000_000
# Codex's cut of a command's output (COMMAND_MAX_OUTPUT_TOKENS explains).
CODEX_TOOL_OUTPUT_TOKEN_LIMIT = 1_000_000


def codex_config(proxy_port: int, model: str = "student", context_window: int = CODEX_CONTEXT_WINDOW,
                 host: str = "127.0.0.1") -> str:
    """config.toml for the student's Codex.

    No model catalog: Codex uses its fallback metadata for "student" (no
    apply_patch; a 17k-character system prompt, against 21.5k for the gpt-5.5
    entry, which also calls the model GPT-5 and sets a reasoning effort).
    Stub findings (22 Nov, ~/e10-cx-work/stub/FINDINGS.md): no config switch in
    0.164 removes write_stdin (unified_exec cannot be turned off), so the tool
    set is enforced by prepare_body, not here. These switches only remove what
    they can, so fewer tools are offered at all: request_user_input (the
    [tools] table; a bare false fails --strict-config), web search, and the
    feature-gated tools. context_window is CODEX_CONTEXT_WINDOW (no
    compaction), tool_output_token_limit CODEX_TOOL_OUTPUT_TOKEN_LIMIT. The
    system prompt Codex sends is replaced by the proxy (student_input), and
    unified_exec is turned off by CODEX_REQUIREMENTS, not here.
    host is where Codex reaches the proxy: 127.0.0.1 on the Spark (host network),
    the agent pod's IP on Nautilus (E10_PROXY_HOST).
    """
    disabled = ["multi_agent", "goals", "image_generation", "computer_use", "browser_use",
                "browser_use_external", "apps", "memories", "view_image", "sleep_tool",
                "tool_suggest", "skill_search", "shell_snapshot"]
    features = "".join(f"{name} = false\n" for name in disabled)
    return f"""model = "{model}"
model_provider = "e10cx"
web_search = "disabled"
model_context_window = {context_window}
tool_output_token_limit = {CODEX_TOOL_OUTPUT_TOKEN_LIMIT}

[features]
{features}
[tools]
experimental_request_user_input = {{ enabled = false }}

[model_providers.e10cx]
name = "e10cx-proxy"
base_url = "http://{host}:{proxy_port}/v1"
wire_api = "responses"
env_key = "E10CX_PROXY_KEY"
request_max_retries = 0
stream_max_retries = 0
stream_idle_timeout_ms = 3600000
"""
