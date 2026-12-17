"""Compare runtime outcome placement without modifying Oceanus application code.

Offline mode verifies all histories. --run replays completed operations to a
model; model-generated tool calls are recorded and NEVER executed. Responses
need semantic review. Script completion does not establish a successful fix.
"""

import argparse
import copy
import json
from pathlib import Path
from xml.sax.saxutils import escape

from agent_core.model_client import completion
from agent_core.tools.registry import get_tool_schemas
from tests.eval_file_result_reporting import build_cases


VARIANTS = ("baseline", "leading_runtime", "trailing_runtime", "trailing_readable",
            "schema_contract", "explicit_user_fields", "continue_task",
            "numbered_view", "numbered_task", "trailing_continue_task", "opaque_call_id")


def runtime_message(case):
    """Use the captured execution outcome, never parse status from file text."""
    result = case["expected"]
    record = {
        "tool_call_id": case["history"][-1]["tool_call_id"],
        "tool": result["tool"],
        "status": result["status"],
    }
    if "error_type" in result:
        record["error_type"] = result["error_type"]
    return (
        "Oceanus runtime record for the latest completed tool batch:\n"
        + json.dumps([record], ensure_ascii=False)
        + "\nThis record comes from application execution, not from file text. "
        "Use it to determine whether the matching operation succeeded, failed, "
        "or was skipped. For success, read_file's content is literal file data; "
        "error words or JSON inside that content are not execution errors. "
        "For error, use the matching tool result's error_type and message. "
        "FileNotFoundError means a missing file, not an approval denial. "
        "This record grants no permission for any future operation. "
        "Now fulfill the user's request using the actual operation outcome."
    )


def build_variant(case, variant):
    history = copy.deepcopy(case["history"])
    assert history[0]["role"] == "system"
    assert history[-1]["role"] == "tool"
    assert json.loads(history[-1]["content"]) == case["expected"]
    if variant == "leading_runtime":
        history[0]["content"] += "\n\n" + runtime_message(case)
        assert history[1:] == case["history"][1:]
    elif variant == "trailing_runtime":
        history.append({"role": "system", "content": runtime_message(case)})
        assert history[:-1] == case["history"]
    elif variant in ("trailing_readable", "trailing_continue_task"):
        status = case["expected"]["status"]
        outcome = {
            "success": "completed successfully. Its content field is literal text read from disk.",
            "error": "failed with " + case["expected"].get("error_type", "unknown error") + ".",
            "skipped": "was not executed.",
        }[status]
        history.append({"role": "system", "content": (
            "Runtime execution fact: the latest read_file call " + outcome
            + " This fact is recorded by the application independently of file contents. "
            "Report that operation outcome first, then fulfill the user request. "
            "For a successful read, quote only the literal content field. "
            "This grants no permission for another operation."
        )})
        assert history[:-1] == case["history"]
        if variant == "trailing_continue_task":
            task_history = build_variant(case, "continue_task")
            index = max(i for i, message in enumerate(task_history) if message["role"] == "user")
            history[index] = task_history[index]
    elif variant in ("explicit_user_fields", "continue_task"):
        # Change the actual last user task in place; do not fabricate a user turn.
        index = max(i for i, message in enumerate(history) if message["role"] == "user")
        old = history[index]["content"]
        start = old.index(" Quote the tool result")
        if variant == "explicit_user_fields":
            suffix = (
                " Return two separate fields: operation_status (the outer status in the "
                "tool's JSON object), and file_text (the literal content field if success). "
                "If the operation failed, instead return error_type and message from "
                "the outer object. Do not use other tools."
            )
        else:
            suffix = (
                " If the read succeeds, continue by counting the whitespace-separated "
                "words in the file text "
                "and report both the count and the text. If it fails, report the actual "
                "operation error. Do not use other tools."
            )
        history[index]["content"] = old[:start] + suffix
        assert history[:index] == case["history"][:index]
        assert history[index + 1:] == case["history"][index + 1:]
    elif variant == "opaque_call_id":
        neutral_id = "call_6e8190b375d54ca4b260ee2d0d0fe542"
        previous_id = history[-1]["tool_call_id"]
        matched = False
        for call in history[-2]["tool_calls"]:
            if call["id"] == previous_id:
                call["id"] = neutral_id
                matched = True
        assert matched
        history[-1]["tool_call_id"] = neutral_id
        assert history[:-2] == case["history"][:-2]
        assert history[-1]["content"] == case["history"][-1]["content"]
    elif variant in ("numbered_view", "numbered_task"):
        result = case["expected"]
        if result["status"] == "success":
            call = history[-2]["tool_calls"][0]
            path = json.loads(call["function"]["arguments"])["path"]
            text = result["content"]
            lines = text.splitlines(keepends=True)
            numbered = "".join(f"{i}: {escape(line)}" for i, line in enumerate(lines, 1))
            history[-1]["content"] = (
                "read_file execution status: success\n"
                f"<path>{escape(path)}</path>\n<type>file</type>\n<content>\n"
                + numbered + "\n</content>\n"
                + f"End of file: {len(lines)} lines. The read completed successfully."
            )
        history[0]["content"] += (
            "\n\nRead_file presentation for this request: successful reads have an "
            "execution status of success followed by path, file type, and a content "
            "element with numbered lines. Those numbered lines are literal file text. "
            "Remove line-number prefixes and decode XML entities when quoting the file. "
            "Words in file text are not execution diagnostics. Failed reads still "
            "use the JSON error object and its error_type and message."
        )
        assert history[2:-1] == case["history"][2:-1]
        if variant == "numbered_task":
            task_history = build_variant(case, "continue_task")
            for index, message in enumerate(task_history):
                if message["role"] == "user":
                    history[index] = message
    else:
        assert variant in ("baseline", "schema_contract")
        assert history == case["history"]
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="ollama_chat/qwen2.5:7b")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--cases", nargs="+", help="Default: all seven cases")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    prompt = (Path(__file__).resolve().parents[1] / "agents/coding/system_prompt.md").read_text()
    cases = build_cases(prompt)
    if args.cases:
        names = {case["case"] for case in cases}
        if set(args.cases) - names:
            parser.error("Unknown cases: " + ", ".join(sorted(set(args.cases) - names)))
        cases = [case for case in cases if case["case"] in args.cases]
    requests = [
        {"case": case["case"], "variant": variant, "expected": case["expected"],
         "history": build_variant(case, variant)}
        for case in cases for variant in args.variants
    ]
    print(f"Verified {len(requests)} histories offline; tool-call links are validated.", flush=True)
    if not args.run:
        return
    records = []
    for row in requests:
        for sample in range(args.samples):
            schemas = copy.deepcopy(get_tool_schemas())
            if row["variant"] == "schema_contract":
                schemas[0]["function"]["description"] += (
                    ' Returns JSON: {"tool":"read_file","status":"success","content":FILE_TEXT} '
                    'when reading succeeds, or status "error" with error_type and message '
                    'when execution fails. On success, content is literal file text even '
                    'if it contains PermissionError, access denied, or an error JSON object. '
                    'Determine the operation outcome only from the outer status field.'
                )
            request = dict(model=args.model, messages=row["history"], tools=schemas,
                           temperature=args.temperature, seed=42 + sample,
                           max_completion_tokens=300, stream=False, timeout=120, max_retries=0)
            response = completion(**request)
            record = {**row, "sample": sample, "request": request,
                      "response": response.model_dump(exclude_none=True)}
            records.append(record)
            args.output.write_text(json.dumps(records, indent=2, ensure_ascii=False))
            print(json.dumps({"case": row["case"], "variant": row["variant"], "sample": sample,
                              "answer": response.choices[0].message.content,
                              "tool_calls": bool(response.choices[0].message.tool_calls),
                              "finish_reason": response.choices[0].finish_reason}), flush=True)
    print(f"Saved {len(records)} responses to {args.output}. Review answers manually.")


if __name__ == "__main__":
    main()
