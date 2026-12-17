"""Compare tool-result encodings without changing instructions or executing tools.

Use --run for live requests. Otherwise verify message preservation and lossless
file-text encoding offline. The nested format is an experiment, not the current
application contract. Answers require human review, including quote fidelity.
"""

import argparse
import copy
import json
from pathlib import Path
from xml.sax.saxutils import escape
import xml.etree.ElementTree as ET

from agent_core.model_client import completion
from agent_core.tools.registry import get_tool_schemas
from tests.eval_file_result_reporting import build_cases


FORMATS = ("baseline", "pretty_json", "annotated_json", "nested_file", "framed_text")


def encode_result(result, format_name):
    data = copy.deepcopy(result)
    if format_name == "framed_text":
        if data["status"] == "success":
            content = data["content"]
            block = "<file_contents>" + escape(content) + "</file_contents>"
            assert (ET.fromstring(block).text or "") == content
            return (
                "read_file execution status: success. The file was read successfully.\n"
                "The following element contains file text, not execution diagnostics.\n"
                + block + "\nEnd of file contents. The read operation succeeded."
            )
        return "read_file execution result:\n" + json.dumps(data, ensure_ascii=False)
    if format_name == "annotated_json" and data["status"] == "success":
        data["content_source"] = "Literal text read from the file on disk."
        data["execution_completed"] = True
    elif format_name == "nested_file" and data["status"] == "success":
        data["content"] = {"type": "file_text", "text": data["content"]}
    indent = 2 if format_name == "pretty_json" else None
    encoded = json.dumps(data, ensure_ascii=False, indent=indent)
    decoded = json.loads(encoded)
    assert decoded["status"] == result["status"]
    if result["status"] == "success":
        text = decoded["content"]["text"] if format_name == "nested_file" else decoded["content"]
        assert text == result["content"]
    else:
        assert decoded == result
    return encoded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=(
        "openai/gpt-4.1-mini", "ollama_chat/qwen2.5:7b", "ollama_chat/devstral-small-2:24b"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--formats", nargs="+", choices=FORMATS, default=list(FORMATS))
    parser.add_argument("--all-cases", action="store_true", help="Default: permission-error file only")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.input and args.input.resolve() == args.output.resolve():
        parser.error("Input and output must differ")
    if args.input:
        saved = json.loads(args.input.read_text())
        unique = {}
        for row in saved:
            if row["variant"] == "current":
                case = {key: row[key] for key in ("case", "history", "expected")}
                assert unique.get(case["case"], case) == case
                unique[case["case"]] = case
        cases = list(unique.values())
    else:
        path = Path(__file__).resolve().parents[1] / "agents/coding/system_prompt.md"
        cases = build_cases(path.read_text())
    if not args.all_cases:
        cases = [case for case in cases if case["case"] == "error_words"]
    if not cases:
        parser.error("No matching cases")

    requests = []
    for case in cases:
        assert case["history"][-1]["role"] == "tool"
        assert json.loads(case["history"][-1]["content"]) == case["expected"]
        for format_name in args.formats:
            history = copy.deepcopy(case["history"])
            history[-1]["content"] = encode_result(case["expected"], format_name)
            assert history[:-1] == case["history"][:-1]
            assert history[-1]["tool_call_id"] == case["history"][-1]["tool_call_id"]
            requests.append({"case": case["case"], "format": format_name,
                             "history": history, "expected": case["expected"]})
    print(f"Verified {len(requests)} request variants offline; file text and status preserved.", flush=True)
    if not args.run:
        return
    records = []
    for row in requests:
        request = dict(model=args.model, messages=row["history"], tools=get_tool_schemas(),
                       temperature=0, seed=42, max_completion_tokens=300,
                       stream=False, timeout=120, max_retries=0)
        response = completion(**request)
        records.append({**row, "request": request, "response": response.model_dump(exclude_none=True)})
        args.output.write_text(json.dumps(records, indent=2, ensure_ascii=False))
        print(json.dumps({"case": row["case"], "format": row["format"],
                          "answer": response.choices[0].message.content,
                          "tool_calls": bool(response.choices[0].message.tool_calls),
                          "finish_reason": response.choices[0].finish_reason}), flush=True)
    print(f"Saved {len(records)} responses to {args.output}. Review answers manually.")


if __name__ == "__main__":
    main()
