"""Run every tests/check_*.py module and summarize the results.

Each module runs in its own Python process. Some checks read sys.argv when
they are imported, so they can't share one unittest process. Every process
also starts in a new empty folder, so the AGENTS.md in the repository root
doesn't leak into checks that build the system prompt. Each process also gets
its own empty home folder, so checks that start the app can't save
conversations into the user's real conversation list.
Running one module directly, such as `python -m tests.check_tui_metrics`,
uses your real home folder.

Run it from the repository root with the project's interpreter:

    .venv/bin/python tests/run_checks.py
    .venv/bin/python tests/run_checks.py sandbox compaction
    .venv/bin/python tests/run_checks.py --jobs 4 --timeout 300

Names after the script select modules whose name contains any of them.
"""
import argparse
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


TESTS_DIRECTORY = Path(__file__).resolve().parent
REPOSITORY_ROOT = TESTS_DIRECTORY.parent
DEFAULT_TIMEOUT_SECONDS = 120
FAILURE_PREVIEW_LINES = 5

STATUS_LABELS = {
    "passed": "PASS",
    "failed": "FAIL",
    "timed out": "TIMEOUT",
}

# Checks that are still running, so Ctrl+C can stop them
running_processes: set[subprocess.Popen] = set()
running_processes_lock = threading.Lock()
stop_requested = threading.Event()


@dataclass
class CheckResult:
    module_name: str
    status: str
    exit_code: int | None
    seconds: float
    log_path: Path


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Oceanus check modules one process at a time.")
    parser.add_argument(
        "names", nargs="*",
        help="Run only modules whose name contains one of these words, such as sandbox or check_skills.",
    )
    parser.add_argument(
        "--timeout", type=int, default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Seconds before one module is stopped (default {DEFAULT_TIMEOUT_SECONDS}).",
    )
    parser.add_argument(
        "--jobs", type=int, default=1,
        help="How many modules run at the same time (default 1).",
    )
    arguments = parser.parse_args()
    if arguments.timeout < 1:
        parser.error("--timeout must be at least 1")
    if arguments.jobs < 1:
        parser.error("--jobs must be at least 1")
    return arguments


def find_check_modules(name_filters: list[str]) -> list[str]:
    """Return module names such as check_permissions in alphabetical order"""
    module_names = []
    for path in sorted(TESTS_DIRECTORY.glob("check_*.py")):
        module_name = path.stem
        if name_filters and not any(name in module_name for name in name_filters):
            continue
        module_names.append(module_name)
    return module_names


def build_check_environment() -> dict[str, str]:
    environment = os.environ.copy()

    # Checks run from an empty folder, so Python needs the repository root to import agent_core
    existing_path = environment.get("PYTHONPATH")
    if existing_path:
        environment["PYTHONPATH"] = str(REPOSITORY_ROOT) + os.pathsep + existing_path
    else:
        environment["PYTHONPATH"] = str(REPOSITORY_ROOT)

    # Each check gets an empty home folder (see run_check), so the browser download needs its real place
    if "PLAYWRIGHT_BROWSERS_PATH" not in environment:
        environment["PLAYWRIGHT_BROWSERS_PATH"] = str(Path.home() / ".cache" / "ms-playwright")

    return environment


def isolated_environment(environment: dict[str, str], home_directory: str) -> dict[str, str]:
    """ Give one check its own empty home folder """
    # Oceanus saves conversations, attachments and settings under the home folder.
    # Without this, a test that starts the app autosaves into the user's real conversation list.
    # The home folder is separate from the working folder, because Oceanus refuses
    # a workspace that contains the home folder.
    home = Path(home_directory)
    isolated = dict(environment)
    isolated["HOME"] = str(home)
    isolated["XDG_CONFIG_HOME"] = str(home / ".config")
    isolated["XDG_CACHE_HOME"] = str(home / ".cache")
    isolated["XDG_DATA_HOME"] = str(home / ".local" / "share")
    return isolated


def stop_process_group(process: subprocess.Popen) -> None:
    # Each check has its own process group, so this also stops the helpers it started
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def stop_all_running_checks() -> None:
    with running_processes_lock:
        stop_requested.set()
        for process in running_processes:
            stop_process_group(process)


def tests_would_not_run(module_name: str) -> bool:
    """True for a module with test classes but no unittest.main() call.

    Running such a module defines its tests and exits without running them,
    which would look like a pass.
    """
    source = (TESTS_DIRECTORY / f"{module_name}.py").read_text(encoding="utf-8")
    defines_test_class = re.search(r"^class \w+\([^)]*Test", source, re.MULTILINE) is not None
    return defines_test_class and "unittest.main(" not in source


def run_check(module_name: str, timeout_seconds: int, log_directory: Path,
              environment: dict[str, str]) -> CheckResult:
    log_path = log_directory / f"{module_name}.log"
    command = [sys.executable, "-m", f"tests.{module_name}"]
    started = time.monotonic()
    timed_out = False

    if tests_would_not_run(module_name):
        message = (
            "This module defines test classes but never calls unittest.main(), so running it "
            "would skip every test. Add `if __name__ == \"__main__\": unittest.main()` at the end.\n"
        )
        log_path.write_text(message, encoding="utf-8")
        return CheckResult(module_name, "failed", None, 0.0, log_path)

    with (
        tempfile.TemporaryDirectory(prefix="oceanus-check-", ignore_cleanup_errors=True) as working_directory,
        tempfile.TemporaryDirectory(prefix="oceanus-check-home-", ignore_cleanup_errors=True) as home_directory,
    ):
        with log_path.open("w", encoding="utf-8") as log_file:
            # A new session keeps the check and its helpers in one group we can stop together
            process = subprocess.Popen(
                command,
                cwd=working_directory,
                env=isolated_environment(environment, home_directory),
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            with running_processes_lock:
                running_processes.add(process)
                # Ctrl+C may have arrived while this process was starting
                if stop_requested.is_set():
                    stop_process_group(process)

            try:
                exit_code = process.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                stop_process_group(process)
                process.wait()
                exit_code = None
                timed_out = True
            finally:
                with running_processes_lock:
                    running_processes.discard(process)
                # Remove helper processes that outlived a finished check
                stop_process_group(process)

    seconds = time.monotonic() - started
    if timed_out:
        status = "timed out"
    elif exit_code == 0:
        status = "passed"
    else:
        status = "failed"
    return CheckResult(module_name, status, exit_code, seconds, log_path)


def failure_preview(log_path: Path) -> list[str]:
    """Pick the lines that name failing tests, or the end of the output"""
    text = log_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    # unittest starts each failure report with a FAIL: or ERROR: header
    headers = []
    for line in lines:
        if line.startswith("FAIL:") or line.startswith("ERROR:"):
            headers.append(line)

    if not headers:
        return lines[-FAILURE_PREVIEW_LINES:]

    preview = headers[:FAILURE_PREVIEW_LINES]
    hidden_count = len(headers) - len(preview)
    if hidden_count > 0:
        preview.append(f"... and {hidden_count} more")
    return preview


def print_progress(result: CheckResult, finished_count: int, total_count: int) -> None:
    label = STATUS_LABELS[result.status]
    counter = f"[{finished_count:>{len(str(total_count))}}/{total_count}]"
    print(f"{counter} {label:<7} {result.module_name} ({result.seconds:.1f}s)", flush=True)


def print_summary(results: list[CheckResult], total_seconds: float, log_directory: Path) -> None:
    passed = [result for result in results if result.status == "passed"]
    failed = [result for result in results if result.status == "failed"]
    timed_out = [result for result in results if result.status == "timed out"]

    print()
    print(
        f"{len(passed)} passed, {len(failed)} failed, {len(timed_out)} timed out, "
        f"{len(results)} total in {total_seconds:.1f}s"
    )

    problems = sorted(failed + timed_out, key=lambda result: result.module_name)
    if problems:
        print()
        print("Checks that need attention:")
        for result in problems:
            if result.status == "timed out":
                reason = "timed out"
            elif result.exit_code is None:
                reason = "not run"
            else:
                reason = f"exit code {result.exit_code}"
            print(f"  {result.module_name} ({reason})")
            for line in failure_preview(result.log_path):
                print(f"      {line}")
            print(f"      log: {result.log_path}")

    print()
    print(f"Full logs: {log_directory}")


def main() -> int:
    arguments = parse_arguments()
    module_names = find_check_modules(arguments.names)
    if not module_names:
        print("No check modules match those names.")
        return 1

    log_directory = Path(tempfile.mkdtemp(prefix="oceanus-check-logs-"))
    environment = build_check_environment()
    print(f"Running {len(module_names)} check modules, {arguments.jobs} at a time.", flush=True)

    results = []
    started = time.monotonic()
    executor = ThreadPoolExecutor(max_workers=arguments.jobs)
    try:
        futures = []
        for module_name in module_names:
            future = executor.submit(run_check, module_name, arguments.timeout, log_directory, environment)
            futures.append(future)

        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print_progress(result, len(results), len(module_names))
    except KeyboardInterrupt:
        print("\nInterrupted. Stopping the checks that are still running.", flush=True)
        executor.shutdown(wait=False, cancel_futures=True)
        stop_all_running_checks()
        print(f"Logs so far: {log_directory}")
        return 130

    executor.shutdown()
    print_summary(results, time.monotonic() - started, log_directory)

    for result in results:
        if result.status != "passed":
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
