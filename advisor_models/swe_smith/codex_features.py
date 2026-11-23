"""E10 six-feature state (spec §3.1) from a Codex student's tool calls.

mini-swe-agent's agent server calls ``FeatureTracker.record_step(command,
returncode, output, diff_hash)`` once per student step. This module gives the
same four values from the Responses API items Codex resends on every request:
the shell call the student made (a ``function_call`` item) and its result (the
matching ``function_call_output``). The feature definitions and the tracker are
``features.py``'s, unchanged.

One request to the model is one student step, as E7's Codex pilot counted
them. The proxy asks for one tool call per response (``parallel_tool_calls``
off), so a step has at most one command, as in mini-swe-agent. The step's
command is the last shell call among the items new since the previous request;
a step whose response made no call records ``command=None``.

Shell output formats handled (Codex 0.164; the first is ``exec_command``'s):

  Process exited with code 0        unified exec: finished
  Process running with session ID 3 unified exec: still running when the
                                    yield time ran out; counted as a timeout
  {"output": ..., "metadata": {"exit_code": 0, ...}}   classic shell tool
  Exit code: 0 ... Output:          shell_command text form

A timed-out command gives ``returncode=None``, which ``FeatureTracker`` counts
as a failure, as mini-swe-agent's server does.

Pure Python, no Docker or network, so it is unit-tested offline.
"""

import json
import re
import shlex
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .features import FeatureTracker

CALL_TYPES = ("function_call", "local_shell_call")
OUTPUT_TYPES = ("function_call_output", "local_shell_call_output")
SHELL_TOOLS = ("exec_command", "shell", "shell_command", "local_shell")

_EXITED = re.compile(r"^Process exited with code (-?\d+)\s*$", re.MULTILINE)
_RUNNING = re.compile(r"^Process running with session ID \S+", re.MULTILINE)
_EXIT_CODE = re.compile(r"^Exit code: (-?\d+)\s*$", re.MULTILINE)
_OUTPUT_MARK = re.compile(r"^Output:\n", re.MULTILINE)
_TIMED_OUT = re.compile(r"\btimed out\b", re.IGNORECASE)


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(p["text"] for p in value if isinstance(p, dict) and isinstance(p.get("text"), str))
    if isinstance(value, dict) and isinstance(value.get("content"), (str, list)):
        return _text(value["content"])
    return json.dumps(value)


def _command_string(cmd: Any) -> Optional[str]:
    if isinstance(cmd, str):
        return cmd
    if isinstance(cmd, list) and all(isinstance(c, str) for c in cmd):
        # ["bash", "-lc", "<script>"] is how Codex wraps a shell command.
        if len(cmd) >= 3 and cmd[0].rsplit("/", 1)[-1] in ("bash", "sh", "zsh") and cmd[1] in ("-c", "-lc"):
            return cmd[2]
        return shlex.join(cmd)
    return None


def parse_shell_call(item: Dict[str, Any]) -> Optional[str]:
    """The shell command of a call item, or None if it is not a shell call."""
    item_type = item.get("type")
    if item_type == "function_call":
        if item.get("name") not in SHELL_TOOLS:
            return None
        try:
            args = json.loads(item.get("arguments") or "{}")
        except (TypeError, ValueError):
            return None
        if not isinstance(args, dict):
            return None
        return _command_string(args.get("cmd", args.get("command")))
    if item_type == "local_shell_call":
        return _command_string((item.get("action") or {}).get("command"))
    return None


def parse_shell_output(output: Any) -> Tuple[Optional[int], str, bool]:
    """(returncode, output the student saw, timed_out) of a shell call's output.

    returncode is None when the command timed out or no exit code is given.
    """
    text = _text(output)
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        data = None
    if isinstance(data, dict) and "output" in data:
        meta = data.get("metadata") or {}
        code = meta.get("exit_code")
        body = _text(data.get("output"))
        timed_out = bool(meta.get("timed_out")) or (code is None and bool(_TIMED_OUT.search(body)))
        return (None if timed_out or not isinstance(code, int) else code), body, timed_out

    mark = _OUTPUT_MARK.search(text)
    head = text[:mark.start()] if mark else text
    body = text[mark.end():] if mark else text
    if _RUNNING.search(head):
        return None, body, True
    m = _EXITED.search(head) or _EXIT_CODE.search(head)
    if m:
        return int(m.group(1)), body, False
    return None, body, bool(_TIMED_OUT.search(head))


def last_shell_step(items: Sequence[Dict[str, Any]]) -> Optional[Tuple[str, Optional[int], str]]:
    """(command, returncode, output) of the last shell call with a result among items."""
    calls: Dict[str, str] = {}
    last = None
    for item in items:
        item_type = item.get("type")
        if item_type in CALL_TYPES:
            command = parse_shell_call(item)
            call_id = item.get("call_id") or item.get("id")
            if command is not None and call_id:
                calls[call_id] = command
        elif item_type in OUTPUT_TYPES:
            call_id = item.get("call_id")
            if call_id in calls:
                returncode, body, _ = parse_shell_output(item.get("output"))
                last = (calls[call_id], returncode, body)
    return last


def record_new_items(
    tracker: FeatureTracker,
    new_items: Sequence[Dict[str, Any]],
    diff_hash_fn: Callable[[], Optional[str]],
) -> Optional[str]:
    """Record one student step from the items new since the previous request.

    Returns the step's command (None if it ran none). Never raises: features
    are for analysis only, as in agent_server._record_features.
    """
    try:
        step = last_shell_step(new_items)
        diff = diff_hash_fn()
        if step is None:
            tracker.record_step(None, None, None, diff)
            return None
        command, returncode, output = step
        tracker.record_step(command, returncode, output, diff)
        return command
    except Exception:
        return None


def tool_names(tools: Optional[List[Dict[str, Any]]]) -> List[str]:
    """Names of the tools in a request (type for unnamed built-ins such as web_search)."""
    return [str(t.get("name") or t.get("type")) for t in tools or []]
