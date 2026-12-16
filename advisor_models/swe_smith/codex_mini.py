"""E10 Codex harness: what the student sees, made as close to mini-swe-agent's
as a tool-calling Codex allows.

The student's conversation under mini-swe-agent (``agent_server.py`` with
``minisweagent/config/default.yaml``) is: a short system prompt, one user
message with the task and the workflow, then per step the student's reply
(a THOUGHT and one ```bash block) and a user message with the command's
result. Under Codex the student instead sees Codex's own 17k-character system
prompt, its skills and permissions blocks, an ``<environment_context>``
message, and Codex's tool-output format. The proxy (``codex_session``) rewrites
every request to the student so it sees this module's texts instead:

  system prompt      mini-swe-agent's, with "one bash code block" read as "one
                     exec_command tool call" (SYSTEM_TEMPLATE)
  task message       mini-swe-agent's instance template, the same edit
                     (INSTANCE_TEMPLATE); rendered with the container's
                     ``uname -srvm``, as agent_server.py does
  command result     mini-swe-agent's action_observation_template, verbatim:
                     ``<returncode>`` and ``<output>``, and over 10,000
                     characters the first and last 5,000 with its warning
  timed-out command  mini-swe-agent's timeout_template, verbatim
  no / several calls mini-swe-agent's format_error_template, the same edit
  finishing          ``echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT``, checked on
                     the command's output as DefaultAgent.has_finished does

What cannot match: the student acts through a tool call
(``<tool_call><function=exec_command>…``) rather than a ```bash block in its
text, because Codex runs only tool calls; and the result comes back as a tool
response, not a user message. The edited lines say so and nothing else.

Templates are rendered with Jinja2, like mini-swe-agent's, so whitespace
matches. Pure Python, unit-tested offline.
"""

from typing import Any, Dict, Optional

from jinja2 import StrictUndefined, Template

SUBMIT_MARKERS = ("MINI_SWE_AGENT_FINAL_OUTPUT", "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")

# default.yaml's system_template; lines 3, 4 and the example's action edited
# for the tool call.
SYSTEM_TEMPLATE = """You are a helpful assistant that can interact with a computer.

Your response must contain exactly ONE exec_command tool call with ONE command (or commands connected with && or ||).
Include a THOUGHT section before your tool call where you explain your reasoning process.
Format your response as shown in <format_example>.

<format_example>
Your reasoning and analysis here. Explain why you want to perform the action.

[exec_command tool call, cmd: your_command_here]
</format_example>

Failure to follow these rules will cause your response to be rejected. You will receive advice from time to time on your progress.
"""

# default.yaml's instance_template; Important Rules 1-2 and the example
# response edited for the tool call. The command examples are unchanged: they
# show commands, which go in the call's cmd.
INSTANCE_TEMPLATE = """Please solve this issue: {{task}}

You can execute bash commands and edit files to implement the necessary changes.

## Recommended Workflow

This workflows should be done step-by-step so that you can iterate on your changes and any possible problems.

1. Analyze the codebase by finding and reading relevant files
2. Edit the source code to resolve the issue
3. Verify your fix works by running your script again
4. Test edge cases to ensure your fix is robust
5. Submit your changes and finish your work by issuing the following command: `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`.
   Do not combine it with any other command. <important>After this command, you cannot continue working on this task.</important>

## Important Rules

1. Every response must contain exactly one action
2. The action must be one exec_command tool call
3. Directory or environment variable changes are not persistent. Every action is executed in a new subshell.
   However, you can prefix any action with `MY_ENV_VAR=MY_VALUE cd /path/to/working/dir && ...` or write/load environment variables from files

<system_information>
{{system}} {{release}} {{version}} {{machine}}
</system_information>

## Formatting your response

Here is an example of a correct response:

<example_response>
THOUGHT: I need to understand the structure of the repository first. Let me check what files are in the current directory to get a better understanding of the codebase.

[exec_command tool call, cmd: ls -la]
</example_response>

## Useful command examples

### Create a new file:

```bash
cat <<'EOF' > newfile.py
import numpy as np
hello = "world"
print(hello)
EOF
```

### Edit files with sed:

{%- if system == "Darwin" -%}
<important>
You are on MacOS. For all the below examples, you need to use `sed -i ''` instead of `sed -i`.
</important>
{%- endif -%}

<important>
When editing specific lines with sed, ALWAYS verify the line numbers first by viewing the file.
Line numbers can shift after edits, so re-check before each edit operation.
</important>

```bash
# Replace all occurrences
sed -i 's/old_string/new_string/g' filename.py

# Replace only first occurrence
sed -i 's/old_string/new_string/' filename.py

# Replace first occurrence on line 1
sed -i '1s/old_string/new_string/' filename.py

# Replace all occurrences in lines 1-10
sed -i '1,10s/old_string/new_string/g' filename.py

# BEST PRACTICE: View the exact lines before editing
sed -n '10,20p' filename.py  # View lines 10-20 first
sed -i '10,20s/old/new/g' filename.py  # Then edit those lines
```

### View file content:

```bash
# View specific lines with numbers
nl -ba filename.py | sed -n '10,20p'
```

### Any other command you want to run

```bash
anything
```
"""

# default.yaml's action_observation_template, verbatim.
OBSERVATION_TEMPLATE = """<returncode>{{output.returncode}}</returncode>
{% if output.output | length < 10000 -%}
<output>
{{ output.output -}}
</output>
{%- else -%}
<warning>
The output of your last command was too long.
Please try a different command that produces less output.
If you're looking at a file you can try use head, tail or sed to view a smaller number of lines selectively.
If you're using grep or find and it produced too much output, you can use a more selective search pattern.
If you really need to see something from the full command's output, you can redirect output to a file and then search in that file.
</warning>
{%- set elided_chars = output.output | length - 10000 -%}
<output_head>
{{ output.output[:5000] }}
</output_head>
<elided_chars>
{{ elided_chars }} characters elided
</elided_chars>
<output_tail>
{{ output.output[-5000:] }}
</output_tail>
{%- endif -%}
"""

# AgentConfig.timeout_template (default.yaml does not set one), verbatim.
TIMEOUT_TEMPLATE = (
    "The last command <command>{{action['action']}}</command> timed out and has been killed.\n"
    "The output of the command was:\n <output>\n{{output}}\n</output>\n"
    "Please try another command and make sure to avoid those requiring interactive input."
)

# default.yaml's format_error_template; "in triple backticks" and the example
# edited for the tool call, and the TRIPLEBACKTICKSBASH note (about writing
# backticks inside a bash block) left out.
FORMAT_ERROR_TEMPLATE = """Please always provide EXACTLY ONE action as one exec_command tool call, found {{actions|length}} actions.
If you want to end the task, please issue the following command: `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`
without any other command.
Else, please format your response exactly as follows:

<response_example>
Here are some thoughts about why you want to perform the action.

[exec_command tool call, cmd: <action>]
</response_example>
"""


def _render(template: str, **kwargs: Any) -> str:
    return Template(template, undefined=StrictUndefined).render(**kwargs)


def uname_vars(uname_output: str) -> Dict[str, str]:
    """agent_server.py's system_vars from ``uname -srvm``."""
    parts = uname_output.strip().split()
    return {
        "system": parts[0] if len(parts) > 0 else "Linux",
        "release": parts[1] if len(parts) > 1 else "",
        "version": parts[2] if len(parts) > 2 else "",
        "machine": parts[3] if len(parts) > 3 else "x86_64",
    }


def system_prompt() -> str:
    return _render(SYSTEM_TEMPLATE)


def task_message(task: str, uname_output: str) -> str:
    return _render(INSTANCE_TEMPLATE, task=task, **uname_vars(uname_output))


def observation(returncode: Optional[int], output: str) -> str:
    return _render(OBSERVATION_TEMPLATE, output={"returncode": returncode, "output": output})


def timeout_message(command: str, output: str) -> str:
    return _render(TIMEOUT_TEMPLATE, action={"action": command}, output=output)


def format_error(n_actions: int) -> str:
    return _render(FORMAT_ERROR_TEMPLATE, actions=[None] * n_actions)


def is_submission(output: str) -> bool:
    """DefaultAgent.has_finished: the output's first line is a submit marker."""
    lines = output.lstrip().splitlines(keepends=True)
    return bool(lines) and lines[0].strip() in SUBMIT_MARKERS
