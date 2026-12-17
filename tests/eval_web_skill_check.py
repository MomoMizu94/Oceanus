"""Live web check for Stage 3: does local Qwen load web-research by itself?

Runs three plain web tasks through the same prompt, skill catalog and agent loop
the TUI uses, in Ask mode. Web approvals are granted and logged; any other
approval is denied. Uses the live internet, Tavily and the local Ollama server.

Run with HOME pointing at a scratch folder so feed reads don't change the real
feed history; the user's skills folder is passed through OCEANUS_SKILL_DIRS:

    HOME=<scratch> OCEANUS_SKILL_DIRS=$HOME/.oceanus/skills \\
        .venv/bin/python -m tests.eval_web_skill_check --run --batch web-skill-check-20261202
"""
import argparse
import json
from pathlib import Path

from agent_core.instructions import build_system_prompt
from agent_core.loop import run_agent
from agent_core.memory.session import save_session
from agent_core.model_client import QWEN_Q4_MODEL
from agent_core.permissions import PermissionMode, permission_instructions
from agent_core.skills import add_skill_catalog, prepare_skill_prompt
from agent_core.tools.registry import CORE_TOOLS, TOOL_REGISTRY


ROOT = Path(__file__).resolve().parents[1]
RUNS = 2
TASKS = {
    "feed": (
        "What's new on the Arch Linux news feed (https://archlinux.org/feeds/news/)? "
        "Give me the three most recent items with their dates and links."
    ),
    "search": "What is the latest stable Python release, and when was it released? Cite your source.",
    "reddit": "What have people been discussing on r/archlinux this week? Give me three threads with links.",
}
WEB_TOOLS = {"web_search", "fetch_page", "render_page", "search_reddit", "fetch_pdf"}


def summarize(history: list[dict]) -> dict:
    """Which tools ran, in order, with their status, and where load_skill came"""
    statuses = {}
    for message in history:
        if message.get("role") == "tool":
            try:
                statuses[message["tool_call_id"]] = json.loads(message["content"]).get("status")
            except (ValueError, AttributeError):
                statuses[message["tool_call_id"]] = "text"
    calls = []
    for message in history:
        for call in message.get("tool_calls") or []:
            arguments = json.loads(call["function"]["arguments"] or "{}")
            calls.append({"tool": call["function"]["name"], "arguments": arguments,
                          "status": statuses.get(call["id"])})
    loads = [call["arguments"].get("name") for call in calls if call["tool"] == "load_skill"]
    web_calls = [call for call in calls if call["tool"] in WEB_TOOLS]
    first_web = next((i for i, c in enumerate(calls) if c["tool"] in WEB_TOOLS), None)
    first_load = next((i for i, c in enumerate(calls)
                       if c["tool"] == "load_skill" and c["arguments"].get("name") == "web-research"), None)
    return {
        "loaded_skills": loads,
        "loaded_web_research_before_web_tools": first_load is not None and (first_web is None or first_load < first_web),
        "web_calls_succeeded": sum(1 for c in web_calls if c["status"] == "success"),
        "web_calls_failed": [c["tool"] for c in web_calls if c["status"] != "success"],
        "calls": calls,
    }


def run_task(name: str, task: str, directory: Path) -> dict:
    workspace = directory / "workspace"
    workspace.mkdir(parents=True)
    base = (ROOT / "agents/coding/system_prompt.md").read_text(encoding="utf-8")
    prompt = build_system_prompt(base, workspace=workspace)
    prompt, _ = prepare_skill_prompt(prompt, task, available_tools=TOOL_REGISTRY, workspace=workspace)
    prompt, skill_loader, _ = add_skill_catalog(prompt, task, core_tools=CORE_TOOLS, workspace=workspace)
    prompt += permission_instructions(PermissionMode.ASK)
    approvals = []

    def approve_web(subject):
        approvals.append({"kind": "web", "subject": subject, "approved": True})
        print(json.dumps({"approved_web": subject}), flush=True)
        return True

    def deny(*details):
        approvals.append({"kind": "other", "subject": [str(d) for d in details], "approved": False})
        print(json.dumps({"denied": [str(d) for d in details]}), flush=True)
        return False

    history = []
    answer = run_agent(
        task, model=QWEN_Q4_MODEL, system_prompt=prompt, conversation_history=history,
        workspace=workspace, skill_loader=skill_loader, permission_mode=PermissionMode.ASK,
        on_progress=lambda message: print(message, flush=True),
        on_web_approval=approve_web, on_fetch_approval=approve_web,
        on_render_approval=approve_web, on_pdf_fetch_approval=approve_web,
        on_approval=deny, on_file_approval=deny, on_sensitive_approval=deny,
        on_edit_approval=deny, on_search_approval=deny, on_discovery_approval=deny,
    )
    save_session(directory / "session.json", history, workspace=workspace, active_messages=history)
    result = {"task": name, "answer": answer, "approvals": approvals, **summarize(history)}
    (directory / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--batch", required=True)
    arguments = parser.parse_args()
    if not arguments.run:
        parser.error("pass --run to use the live web and the local model")
    batch = ROOT / "tests/eval_workspaces" / arguments.batch
    batch.mkdir(parents=True)  # Refuse to replace an earlier check
    for run in range(1, RUNS + 1):
        for name, task in TASKS.items():
            directory = batch / f"{name}-run{run}"
            print(json.dumps({"starting": directory.name}), flush=True)
            result = run_task(name, task, directory)
            printed = {key: value for key, value in result.items() if key not in ("calls", "answer", "approvals")}
            print(json.dumps({"finished": directory.name, **printed}), flush=True)


if __name__ == "__main__":
    main()
