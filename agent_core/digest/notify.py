""" Show desktop notifications for the scheduled digest, with buttons when needed """

# notify-send shows the notification. With buttons, it waits until one is pressed
# or the notification closes, then prints the pressed button's name.
from collections.abc import Callable
from importlib.resources import files
from pathlib import Path
import shutil
import subprocess


APP_NAME = "Oceanus"
# Returned when the notification couldn't be shown at all, so nobody could answer it
NOT_SHOWN = "not shown"
# Without buttons, notify-send returns at once. This only guards against a stuck call.
QUICK_WAIT_SECONDS = 10


def notification_image() -> Path | None:
    """ Return the start screen's picture, which notifications show beside their text """
    # The picture ships inside the package. notify-send needs it as a file on disk.
    picture = Path(str(files("agent_core").joinpath("assets", "greeting.png")))
    if not picture.is_file():
        return None
    return picture


def notify(
        summary: str, body: str, *, urgency: str = "normal",
        actions: dict[str, str] | None = None, expire_seconds: int | None = None,
        wait_seconds: float = QUICK_WAIT_SECONDS, run: Callable = subprocess.run,
) -> str | None:
    """ Show a notification, and return the name of the button pressed, if any """
    # actions maps each button's name to its text, such as {"write": "Write now"}.
    # A button named "default" has no button. Clicking the notification presses it.
    # Closing the notification returns None. A notification that never showed returns NOT_SHOWN.
    path = shutil.which("notify-send")
    if path is None:
        return NOT_SHOWN
    command = [path, f"--app-name={APP_NAME}", f"--urgency={urgency}"]
    if expire_seconds is not None:
        command.append(f"--expire-time={expire_seconds * 1000}")
    # A file path as the icon makes most notification servers show that picture
    picture = notification_image()
    if picture is not None:
        command.append(f"--icon={picture}")
    for name, text in (actions or {}).items():
        command.append(f"--action={name}={text}")
    command += [summary, body]
    try:
        result = run(command, capture_output=True, text=True, timeout=wait_seconds)
    except subprocess.TimeoutExpired:
        return None
    except OSError:
        return NOT_SHOWN
    # notify-send fails when no notification server is running
    if result.returncode != 0:
        return NOT_SHOWN
    chosen = result.stdout.strip()
    if not chosen:
        return None
    return chosen
