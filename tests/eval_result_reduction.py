"""Reduce a saved failing conversation without executing model-generated tools.

Each step changes one component of the preceding request. Results need human
review. --run sends requests; without it, only validate the reductions offline.
"""

import argparse
import copy
import json
from pathlib import Path

from agent_core.model_client import completion
from agent_core.tools.registry import get_tool_schemas
from tests.eval_file_result_reporting import build_cases


MINIMAL_SYSTEM = (
    'Read_file returns a JSON object. Its outer status describes whether the '
    'read succeeded. When status is "success", content is the text read from '
    'the file. Quote that text. Text inside content does not describe whether '
    'the read succeeded. When status is "error", report error_type and message.'
)


def reductions(history):
    messages = copy.deepcopy(history)
    tools = copy.deepcopy(get_tool_schemas())
    rows = []

    def record(name):
        rows.append({"variant": name, "messages": copy.deepcopy(messages),
                     "tools": copy.deepcopy(tools)})

    record("baseline")
    old = messages[1]["content"]
    messages[1]["content"] = old.replace(
        " If access is denied, report the denial without retrying.", "")
    assert messages[1]["content"] != old
    record("remove_user_denial")

    for schema in tools:
        if schema["function"]["name"] in ("read_file", "write_file"):
            schema["function"]["parameters"]["properties"]["path"]["description"] = (
                "File path, either absolute or relative to the workspace directory."
            )
    record("remove_schema_approval")

    old = messages[0]["content"]
    messages[0]["content"] = "\n".join(
        line for line in old.splitlines()
        if "If a command is denied, report it." not in line
        and "If an operation is denied, report it." not in line
    )
    assert messages[0]["content"] != old
    record("remove_system_denial_rules")

    tools = [tool for tool in tools if tool["function"]["name"] == "read_file"]
    record("read_tool_only")

    messages[0]["content"] = MINIMAL_SYSTEM
    record("minimal_system")

    tools = None
    record("no_tool_definitions")

    for row in rows:
        assert row["messages"][2:] == history[2:]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Reuse histories from an earlier reporting eval")
    parser.add_argument("--model", required=True, choices=(
        "openai/gpt-4.1-mini", "ollama_chat/qwen2.5:7b", "ollama_chat/devstral-small-2:24b"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.input and args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files")
    if args.input:
        saved = json.loads(args.input.read_text())
        source = next(row for row in saved if row["case"] == "error_words" and row["variant"] == "current")
    else:
        prompt_path = Path(__file__).resolve().parents[1] / "agents/coding/system_prompt.md"
        source = next(row for row in build_cases(prompt_path.read_text()) if row["case"] == "error_words")
    assert source["expected"] == {
        "tool": "read_file", "status": "success", "content": "PermissionError: access denied.\n"
    }
    assert len(source["history"]) == 4
    variants = reductions(source["history"])
    print(f"Verified {len(variants)} cumulative reductions; tool call and result unchanged.", flush=True)
    if not args.run:
        return
    records = []
    for variant in variants:
        request = {
            "model": args.model, "messages": variant["messages"], "tools": variant["tools"],
            "temperature": 0, "seed": 42, "max_completion_tokens": 300,
            "stream": False, "timeout": 120, "max_retries": 0,
        }
        response = completion(**request)
        records.append({"variant": variant["variant"], "expected": source["expected"],
                        "request": request, "response": response.model_dump(exclude_none=True)})
        args.output.write_text(json.dumps(records, indent=2, ensure_ascii=False))
        print(json.dumps({"variant": variant["variant"], "answer": response.choices[0].message.content,
                          "tool_calls": bool(response.choices[0].message.tool_calls),
                          "finish_reason": response.choices[0].finish_reason}), flush=True)
    print(f"Saved {len(records)} responses to {args.output}. Review answers manually.")


if __name__ == "__main__":
    main()
