"""E10 Codex harness: the step protocol between Codex and the training env.

mini-swe-agent's agent server runs the student a few steps at a time: each
``/step`` call adds the advice to the last message, runs ``max_steps`` student
steps, and returns an observation for the next advice turn. Codex instead runs
on its own until it is done. ``CodexStepper`` makes it behave like the former.
Every request Codex sends to the model passes through the session's proxy,
which calls ``on_request``; one request is one student step (as in E7's Codex
pilot). At a pause point the request is held until the next ``/step`` brings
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
  - one tool call per response (``parallel_tool_calls`` false), so a step has at
    most one command, as in mini-swe-agent;
  - no reasoning fields (the student does not reason);
  - every advice given so far re-applied: Codex resends its own history on each
    request, without the advice (``codex_proxy`` explains the keying);
  - the input reshaped for Qwen3-Coder's chat template as vLLM 0.20 renders it
    (``student_input``; ~/e10-cx-work/vllm-check/FINDINGS.md).

A session ends when Codex exits, the 40-step cap is hit (request 41 is refused,
as in E7), or ``fail`` is called. Errors E7's Codex runner treated as
infrastructure failures, not unresolved attempts, are session errors here too.

No Flask, Docker, Codex or network: unit-tested offline.
"""

import copy
import json
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .codex_features import record_new_items, tool_names
from .codex_proxy import _parts_text, append_text, format_advice, history_to_messages, item_key
from .config import build_advisor_observation
from .features import FeatureTracker

STEP_LIMIT = 40
# The one tool the student gets, and the arguments it may pass: a command and
# where to run it, like mini-swe-agent's single bash block (stub findings
# option (a)). write_stdin, tty and yield_time_ms are not offered, so a command
# still running after exec_command's default yield (10 s) comes back as a
# session id the student cannot poll: it counts as a timed-out command, where
# mini-swe-agent waits 60 s. Codex executes the call, so the proxy cannot
# change that default.
ALLOWED_TOOLS = ("exec_command",)
SHELL_PARAMS = ("cmd", "workdir")
# Below RemoteAgentClient's 600 s request timeout, so a slow step returns an
# error instead of the client timing out.
STEP_TIMEOUT_S = 570.0


def _items(body: Dict[str, Any]) -> List[Dict[str, Any]]:
    items = body.get("input")
    if isinstance(items, str):
        return [{"type": "message", "role": "user", "content": items}]
    return list(items or [])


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
    keys = {item_key(item, i): i for i, item in enumerate(items)}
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


def _tool_arguments(raw: Any) -> str:
    """A past call's arguments as a JSON object string vLLM can parse.

    vLLM 0.20 json.loads every past tool call's arguments before rendering the
    chat template (chat_utils._postprocess_messages); one call the student
    wrote malformed would otherwise fail every later request of the session
    (FINDINGS 2.3). Codex already answered such a call with "failed to parse
    function arguments"; the student sees its raw text under one key.
    """
    if isinstance(raw, str):
        try:
            if isinstance(json.loads(raw), dict):
                return raw
        except ValueError:
            pass
    elif raw is None:
        return "{}"
    return json.dumps({"invalid_arguments": raw if isinstance(raw, str) else json.dumps(raw)})


def student_input(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Codex's input items reshaped for Qwen3-Coder under vLLM 0.20.

    - The leading developer (and system) messages, Codex's instructions, become
      one system message. Qwen3-Coder's template only takes messages[0] as the
      system prompt if its role is "system"; otherwise it writes its own ("You
      are Qwen, ...") and renders "<|im_start|>developer" turns, a role the model
      was not trained on (FINDINGS 2.1). Later developer messages become system.
    - An assistant message and the function calls after it become one chat-format
      assistant message with ``tool_calls`` (vLLM passes such dicts through
      unchanged): one assistant turn, text then ``<tool_call>``, as Qwen3-Coder
      generated it, instead of a separate (possibly empty) text turn
      (FINDINGS 2.2). Assistant messages left with no text and no calls are dropped.
    - Arguments are made parseable (``_tool_arguments``); reasoning items are
      dropped (vLLM rejects encrypted reasoning; the student has none).
    Codex's own items are not modified.
    """
    out: List[Dict[str, Any]] = []
    i = 0
    system_texts = []
    while (i < len(items) and items[i].get("type", "message") == "message"
           and items[i].get("role") in ("developer", "system")):
        system_texts.append(_parts_text(items[i].get("content")))
        i += 1
    if system_texts:
        out.append({"type": "message", "role": "system",
                    "content": "\n\n".join(t for t in system_texts if t)})
    turn: Optional[Dict[str, Any]] = None  # the assistant turn being built
    for item in items[i:]:
        item_type = item.get("type", "message")
        if item_type == "reasoning":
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
        if item_type == "message" and item.get("role") == "developer":
            item = dict(item, role="system")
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
        self.extra_calls_dropped = 0   # tool calls after the first in a response (codex_stream)
        self.messages_filled = 0       # empty message items given their streamed text
        self.advice_lost = 0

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
            self.n_requests += 1
            n = self.n_requests
            items = _items(body)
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
                self.advice.append((key, format_advice(self.pending_advice)))
                self.pending_advice = None
                self.paused_n = None

            with_advice, lost = apply_advice(items, self.advice)
            self.advice_lost = max(self.advice_lost, lost)
            return prepare_body(body, with_advice, self.model)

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
            items, _ = apply_advice(self.last_items, self.advice)
            result["observation"], _, _, _ = build_advisor_observation(
                agent_history=history_to_messages(items), rolling_summary="",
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
                "offered_tools": self.offered_tools,
                "responses_ok": self.responses_ok,
                "output_tokens": self.output_tokens,
                "failed_requests": self.failed_requests,
                "disallowed_calls": self.disallowed_calls,
                "extra_calls_dropped": self.extra_calls_dropped,
                "messages_filled": self.messages_filled,
            }


def codex_config(proxy_port: int, model: str = "student", context_window: int = 65536,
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
    feature-gated tools. context_window is the student's --max-model-len.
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
