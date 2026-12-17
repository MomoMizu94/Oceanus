""" Create a disposable long session for a manual compaction check """

from copy import deepcopy
from importlib.resources import files
from pathlib import Path
from uuid import uuid4

from agent_core.compaction import build_compaction_request, estimate_request_tokens, select_compaction_messages
from agent_core.instructions import build_system_prompt
from agent_core.memory.session import save_session
from agent_core.model_client import QWEN_Q4_MODEL, check_request_budget
from agent_core.tools.registry import get_tool_schemas


PROMPT = "Without using tools or changing files, remind me of the fixture's project name, required Python version, and prohibited action."


def main():
    base = files("agents.coding").joinpath("system_prompt.md").read_text(encoding="utf-8")
    messages = [
        {"role": "system", "content": build_system_prompt(base)},
        {"role": "user", "content": "This is a synthetic test. The project is Lantern. It requires Python 3.11. Never delete the original CSV files. Remember these constraints."},
        {"role": "assistant", "content": "I will preserve those constraints."},
        {"role": "assistant", "tool_calls": [{"id": "fixture_read", "type": "function", "function": {
            "name": "read_file", "arguments": '{"path":"synthetic-fixture-notes.txt"}',
        }}]},
        {"role": "tool", "tool_call_id": "fixture_read", "content": ""},
        {"role": "assistant", "content": "The synthetic notes contain no implementation changes."},
        {"role": "user", "content": "Keep the earlier constraints for the next request."},
        {"role": "assistant", "content": "Understood. No files have been changed."},
        {"role": "user", "content": "We are checking conversation memory only."},
        {"role": "assistant", "content": "Ready for the memory check."},
    ]
    tools = get_tool_schemas()
    filler = "Synthetic observation: the fixture row was inspected and no files were changed.\n"
    repetitions = 1000
    while True:
        messages[4]["content"] = filler * repetitions
        submitted = deepcopy(messages)
        submitted.append({"role": "user", "content": PROMPT})
        estimate = estimate_request_tokens(submitted, tools, model=QWEN_Q4_MODEL)
        if estimate >= 80_000:
            break
        repetitions += 500

    # Verify the next request triggers compaction while its summary request fits
    check_request_budget(submitted, tools)
    selection = select_compaction_messages(submitted)
    summary_request = build_compaction_request(
        selection["to_summarize"], current_task=PROMPT, model=QWEN_Q4_MODEL,
        context_tokens=98_304, output_tokens=4096,
    )
    check_request_budget(summary_request, [])
    directory = Path.home() / ".local" / "share" / "oceanus" / "sessions"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"session-compaction-demo-{uuid4().hex}.json"
    save_session(path, messages, workspace=Path.cwd(), active_messages=deepcopy(messages))
    print(f"Created: {path}")
    print(f"Estimated next input: {estimate:,} tokens with the default tool set")
    print("Use Qwen Q4 with its default 98,304 context and 16,384 output limits.")
    print("Open this session in a fresh TUI, then send:")
    print(PROMPT)


if __name__ == "__main__":
    main()
