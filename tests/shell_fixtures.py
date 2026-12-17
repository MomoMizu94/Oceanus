"""Result fixtures for tests that mock the shell reader."""
from agent_core.output_store import MAX_OUTPUT_CHARS


def captured_result(stdout="", stderr="", *, returncode=0, timed_out=False,
                    capture_incomplete=False, max_chars=MAX_OUTPUT_CHARS):
    def stream(text):
        retained = text[:max_chars]
        return {
            "content": retained, "stored_chars": len(retained),
            "original_chars": len(text), "truncated": len(retained) < len(text),
        }
    return {
        "returncode": returncode, "timed_out": timed_out,
        "capture_incomplete": capture_incomplete,
        "stdout": stream(stdout), "stderr": stream(stderr),
    }
