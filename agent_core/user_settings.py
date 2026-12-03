""" Remember the user's display choices between launches """

# The choices live in ~/.oceanus/settings.json, for example {"expand_thinking": true}.
# A missing file means every choice is at its default.
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


# Each setting's default. The default also gives the setting's type.
DEFAULTS = {
    # Whether the model's thinking blocks start open
    "expand_thinking": False,
}


def settings_path() -> Path:
    """ Return where the settings file lives """
    # Read the home folder on each call, so tests can point it at a scratch folder
    return Path.home() / ".oceanus" / "settings.json"


def read_saved_file(path: Path) -> dict:
    """ Return the saved file as a dictionary, or an empty one when there's no file """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("it must hold one {...} object")
    return data


def load_settings() -> tuple[dict, str | None]:
    """ Return the settings and a warning when the file couldn't be used """
    settings = dict(DEFAULTS)
    path = settings_path()
    try:
        saved = read_saved_file(path)
    except (OSError, ValueError) as error:
        # A broken file shouldn't stop Oceanus from starting
        return settings, f"Couldn't read {path}: {error}. Using the default settings."

    for name, default in DEFAULTS.items():
        if name not in saved:
            continue
        value = saved[name]
        # A value of the wrong type, such as "yes" for a true/false setting, keeps the default
        if type(value) is type(default):
            settings[name] = value
    return settings, None


def save_setting(name: str, value) -> None:
    """ Save one setting and keep the others in the file as they are """
    if name not in DEFAULTS:
        raise ValueError(f"Unknown setting: {name}")
    if type(value) is not type(DEFAULTS[name]):
        raise ValueError(f"{name} must be {type(DEFAULTS[name]).__name__}")

    path = settings_path()
    try:
        saved = read_saved_file(path)
    except ValueError:
        # Replace a broken file instead of refusing to save
        saved = {}
    saved[name] = value
    write_json_file(path, saved)


def write_json_file(path: Path, data: dict) -> None:
    """ Save data as JSON without ever leaving a half-written file """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2) + "\n"
    # Write a temporary file first, then swap it in.
    # A crash halfway through then leaves the old file whole.
    temporary_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                prefix=f".{path.stem}-", delete=False) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(text)
        temporary_path.replace(path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
