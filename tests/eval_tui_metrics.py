"""Launch the normal TUI with local-model measurements saved separately"""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from unittest.mock import patch

from tests.model_metrics import build_model_metrics


class MetricsRecorder:
    def __init__(self, output: Path, model: str, *, max_turns: int = 10):
        if type(max_turns) is not int or max_turns < 1:
            raise ValueError("max_turns must be a positive integer")
        self.output = output
        self.model = model
        self.max_turns = max_turns
        self.task_number = None
        self.write_failed = False
        self.report = {
            "version": 1,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "expected_model": model,
            "max_turns": max_turns,
            "tasks": [],
            "requests": [],
            "measurement_write_failed": False,
            "notes": [
                "Request time includes model loading and any OpenAI retries.",
                "Tool execution, approval waits, and report writes are excluded from request time.",
                "Token counts come from the model server's reported usage, not billing records.",
                "Repeated input history counts again for each request.",
                "A received response can still be rejected by Oceanus.",
                "GPU memory, effective context, and individual retry attempts are not measured.",
            ],
        }

        # Reserve a new report so an earlier experiment cannot be overwritten
        with output.open("x", encoding="utf-8") as stream:
            json.dump(self.report, stream, indent=2)
            stream.write("\n")

    def save(self):
        temporary_path = None
        try:
            # Replace the report only after its complete JSON has been written
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.output.parent,
                prefix=".metrics-", suffix=".tmp", delete=False,
            ) as stream:
                temporary_path = Path(stream.name)
                json.dump(self.report, stream, indent=2)
                stream.write("\n")
            temporary_path.replace(self.output)
        except OSError as error:
            self.write_failed = True
            self.report["measurement_write_failed"] = True
            logging.getLogger(__name__).warning(
                "Could not save evaluation measurements (%s)", type(error).__name__,
            )
        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError as error:
                    self.write_failed = True
                    self.report["measurement_write_failed"] = True
                    logging.getLogger(__name__).warning(
                        "Could not remove temporary measurement file (%s)",
                        type(error).__name__,
                    )

    def measure_completion(self, complete, *args, **kwargs):
        if kwargs.get("model") != self.model:
            raise ValueError("Select the evaluation model before submitting a task")

        response = None
        error_type = None
        started = perf_counter()
        try:
            response = complete(*args, **kwargs)
            return response
        except BaseException as error:
            error_type = type(error).__name__
            raise
        finally:
            elapsed = perf_counter() - started
            record = build_model_metrics(self.model, elapsed, response)
            record["task_number"] = self.task_number
            record["response_received"] = response is not None
            record["request_error_type"] = error_type
            record["max_completion_tokens"] = kwargs.get("max_completion_tokens")
            self.report["requests"].append(record)
            self.save()

    def measure_task(self, run_agent, *args, **kwargs):
        if kwargs.get("model") != self.model:
            raise ValueError("Select the evaluation model before submitting a task")

        # Apply the experiment's limit only inside this launcher
        kwargs["max_turns"] = self.max_turns
        task = args[0] if args else kwargs["task"]
        self.task_number = len(self.report["tasks"]) + 1
        record = {
            "task_number": self.task_number,
            "max_turns": self.max_turns,
            "prompt_sha256": hashlib.sha256(task.encode()).hexdigest(),
            "system_prompt_sha256": hashlib.sha256(
                kwargs.get("system_prompt", "").encode(),
            ).hexdigest(),
            "request_start": len(self.report["requests"]),
            "status": "running",
        }
        self.report["tasks"].append(record)
        self.save()
        started = perf_counter()
        try:
            answer = run_agent(*args, **kwargs)
            record["status"] = "returned"
            return answer
        except BaseException as error:
            record["status"] = "raised"
            record["error_type"] = type(error).__name__
            raise
        finally:
            # Task time includes tools and approvals; it is not model speed
            record["task_seconds_including_approvals"] = perf_counter() - started
            record["request_end"] = len(self.report["requests"])
            self.task_number = None
            self.save()


@contextmanager
def capture_metrics(recorder):
    from agent_core import model_client, tui

    original_completion = model_client.completion
    original_agent = tui.run_agent

    def complete(*args, **kwargs):
        return recorder.measure_completion(original_completion, *args, **kwargs)

    def run_agent(*args, **kwargs):
        return recorder.measure_task(original_agent, *args, **kwargs)

    # These replacements exist only inside this launcher's process
    with patch.object(model_client, "completion", complete):
        with patch.object(tui, "run_agent", run_agent):
            yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="ollama_chat/qwen3.8:27b-q4_K_M")
    parser.add_argument("--max-turns", type=int, default=10,
                        help="Model requests allowed per task (default: 10)")
    arguments = parser.parse_args()
    if arguments.max_turns < 1:
        parser.error("--max-turns must be a positive integer")
    workspace = arguments.workspace.resolve()
    output = arguments.output.resolve()
    if not arguments.model.startswith("ollama_chat/"):
        parser.error("This evaluation launcher only permits local Ollama models")
    if not workspace.is_dir():
        parser.error("The workspace must be an existing directory")
    if output.is_relative_to(workspace):
        parser.error("Keep the report outside the agent's exercise workspace")
    if not output.parent.is_dir():
        parser.error("The report's parent directory must already exist")

    # Import after argument parsing so --help needs no model dependencies
    from agent_core.tui import OceanusApp

    try:
        recorder = MetricsRecorder(output, arguments.model, max_turns=arguments.max_turns)
    except OSError as error:
        parser.error(f"Cannot create a new report: {type(error).__name__}")

    original_directory = Path.cwd()
    try:
        os.chdir(workspace)
        app = OceanusApp()
        with capture_metrics(recorder):
            try:
                app.run()
            finally:
                recorder.report["session_file"] = str(app.session_path)
                recorder.report["session_saved"] = app.session_path.is_file()
                recorder.save()
    finally:
        os.chdir(original_directory)

    print(f"Evaluation report: {output}")
    if recorder.write_failed:
        print("A report write failed during this run; check the report before using it.")


if __name__ == "__main__":
    main()
