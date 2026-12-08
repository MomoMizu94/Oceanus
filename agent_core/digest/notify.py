""" Show desktop notifications for the scheduled digest, with buttons when needed """

# notify-send shows the notification. With buttons, it waits until one is pressed
# or the notification closes, then prints the pressed button's name.
from collections.abc import Callable
import shutil
import subprocess


APP_NAME = "Oceanus"
# Without buttons, notify-send returns at once. This only guards against a stuck call.
QUICK_WAIT_SECONDS = 10


def notify(
        summary: str, body: str, *, urgency: str = "normal",
        actions: dict[str, str] | None = None, expire_seconds: int | None = None,
        wait_seconds: float = QUICK_WAIT_SECONDS, run: Callable = subprocess.run,
) -> str | None:
    """ Show a notification, and return the name of the button pressed, if any """
    # actions maps each button's name to its text, such as {"write": "Write now"}.
    # A button named "default" has no button. Clicking the notification presses it.
    path = shutil.which("notify-send")
    if path is None:
        return None
    command = [path, f"--app-name={APP_NAME}", f"--urgency={urgency}"]
    if expire_seconds is not None:
        command.append(f"--expire-time={expire_seconds * 1000}")
    for name, text in (actions or {}).items():
        command.append(f"--action={name}={text}")
    command += [summary, body]
    try:
        result = run(command, capture_output=True, text=True, timeout=wait_seconds)
    except (OSError, subprocess.TimeoutExpired):
        return None
    chosen = result.stdout.strip()
    if not chosen:
        return None
    return chosen
