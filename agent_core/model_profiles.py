""" Settings that depend on which local model runs """

# Each Ollama model can have a profile in ~/.oceanus/model-profiles.json, for example:
#   {"ollama": {"qwen3.8:27b-q4_K_M": {"context_tokens": 98304, "output_tokens": 16384}}}
# A value missing from the file comes from TESTED_PROFILES, then from BASIC_PROFILE.
# Models without any profile, and all OpenAI models, get BASIC_PROFILE, which matches
# how Oceanus treated them before profiles existed.
# The file is read on every lookup, so a hand edit applies to the next request.
from http.client import HTTPException
import json
import re
from pathlib import Path

from agent_core.context_estimate import estimate_context_tokens, read_free_graphics_memory
from agent_core.model_discovery import (
    get_ollama_model_info, ollama_loaded_graphics_memory, ollama_model_size,
)
from agent_core.user_settings import write_json_file


OLLAMA_PREFIX = "ollama_chat/"

# Every setting a profile can hold, with its value for a model that has no profile
BASIC_PROFILE = {
    # The context size Ollama sets aside, in tokens. None leaves it to Ollama and turns
    # off automatic compaction, because Oceanus can't tell when the context is nearly full.
    "context_tokens": None,
    # The most tokens one reply may use. None means the general default of 4,096.
    "output_tokens": None,
    # The thinking level when the user leaves the picker on its default, such as "medium".
    # None lets the model decide.
    "default_reasoning": None,
    # Tokens counted for each pasted image when checking whether the context is full.
    # None means Oceanus doesn't know, so compaction is skipped while images are in the conversation.
    "image_token_reserve": None,
    # After a reply is cut off at the output limit: drop earlier thinking, turn thinking off,
    # and finish without tools on the last turn. This keeps Qwen from running out of room again.
    "careful_output_recovery": False,
    # The most thinking tokens one reply may use. Past this, Oceanus stops the reply and
    # retries the turn as if it had been cut off. None means no limit.
    "thinking_budget_tokens": None,
    # Sets how long the task's replies keep their thinking in a request.
    # Every this many + 5 replies, all of it is left out at once.
    # Thinking from earlier tasks is always left out. None sends all of it.
    "recent_thinking_turns": None,
    # The terminal app picks this model at startup when it's installed
    "preferred_at_startup": False,
    # True when Oceanus wrote this profile from its own estimate, so the values are untested
    "created_automatically": False,
    # How the profile's values were found, for the person reading the file
    "note": None,
}

# The output limit for a new model that thinks before answering.
# Qwen needed this much room for thinking and code in one reply.
THINKING_OUTPUT_TOKENS = 16_384

# Values that were tested on real hardware. A profile in the user's file can change any of them.
TESTED_PROFILES = {
    # Qwen 3.8 27B in 4-bit, tested on a 32 GB graphics card with one 96K Ollama slot
    "qwen3.8:27b-q4_K_M": {
        "context_tokens": 98_304,
        # Qwen thinks before answering, so it needs room for thinking and code in one reply.
        # With 16K, long planning replies were cut off. 24K was tested on a long Pygame task.
        "output_tokens": 24_576,
        "default_reasoning": "medium",
        # Measured for Qwen's image reader, with some room to spare
        "image_token_reserve": 16_896,
        "careful_output_recovery": True,
        # On its first planning turn, Qwen sometimes thought for over 20K tokens and left
        # no room for the answer. Past 16K, the reply is stopped and the turn is retried.
        "thinking_budget_tokens": 16_384,
        # Ollama sends old thinking back to Qwen, and over a long task it filled the context
        "recent_thinking_turns": 3,
        "preferred_at_startup": True,
        "note": "Tested values that come with Oceanus.",
    },
}


def profiles_path() -> Path:
    """ Return where the user's model profiles live """
    # Read the home folder on each call, so tests can point it at a scratch folder
    return Path.home() / ".oceanus" / "model-profiles.json"


def check_positive_whole_number(name: str, value) -> None:
    """ Refuse a value that isn't a whole number above zero """
    # bool counts as a number in Python, so true and false are refused separately
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a whole number above 0")


def check_profile_value(name: str, value) -> None:
    """ Refuse a profile value of the wrong kind """
    if name not in BASIC_PROFILE:
        known = ", ".join(BASIC_PROFILE)
        raise ValueError(f"{name} isn't a profile setting. Known settings: {known}")
    if name in ("context_tokens", "output_tokens", "image_token_reserve", "thinking_budget_tokens"):
        if value is not None:
            check_positive_whole_number(name, value)
    elif name == "recent_thinking_turns":
        # 0 is allowed and leaves out all earlier thinking
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError("recent_thinking_turns must be null or a whole number of 0 or more")
    elif name == "note":
        if value is not None and not isinstance(value, str):
            raise ValueError("note must be text or null")
    elif name == "default_reasoning":
        # The same kinds of value Ollama's think field takes
        is_level = isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", value)
        if value is not None and type(value) is not bool and not is_level:
            raise ValueError("default_reasoning must be null, true, false or a level such as \"medium\"")
    elif type(value) is not bool:
        raise ValueError(f"{name} must be true or false")


def read_user_profiles() -> dict:
    """ Return the Ollama profiles from the user's file, or an empty dictionary without a file """
    path = profiles_path()
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} isn't valid JSON: {error}. Fix or delete the file.") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path} must hold one {{...}} object. Fix or delete the file.")
    ollama_profiles = data.get("ollama", {})
    if not isinstance(ollama_profiles, dict):
        raise ValueError(f"\"ollama\" in {path} must be an object of model profiles.")

    # Check every profile, so a mistake is reported even for a model that isn't in use
    for model_name, profile in ollama_profiles.items():
        if not isinstance(profile, dict):
            raise ValueError(f"The profile for {model_name} in {path} must be an object.")
        for name, value in profile.items():
            try:
                check_profile_value(name, value)
            except ValueError as error:
                raise ValueError(f"The profile for {model_name} in {path} is wrong: {error}.") from None
    return ollama_profiles


def get_model_profile(model: str) -> dict:
    """ Return every profile setting for this model """
    profile = dict(BASIC_PROFILE)
    if not model.startswith(OLLAMA_PREFIX):
        return profile
    # The file names models the way Ollama lists them, without Oceanus's prefix
    model_name = model.removeprefix(OLLAMA_PREFIX)
    profile.update(TESTED_PROFILES.get(model_name, {}))
    profile.update(read_user_profiles().get(model_name, {}))
    return profile


def preferred_startup_model(models: list[str]) -> str | None:
    """ Return the first of these models whose profile asks to be picked at startup """
    for model in models:
        if get_model_profile(model)["preferred_at_startup"]:
            return model
    return None


def build_basic_profile(model_name: str) -> tuple[dict, list[str]]:
    """ Make a first profile for a new Ollama model, with notes for the user """
    details = get_ollama_model_info(model_name)
    model_info = details.get("model_info")
    if not isinstance(model_info, dict):
        model_info = {}
    capabilities = details.get("capabilities")
    if not isinstance(capabilities, list):
        capabilities = []

    # Memory that Ollama's loaded models hold is freed when this model loads
    free_bytes = read_free_graphics_memory()
    if free_bytes is not None:
        free_bytes += ollama_loaded_graphics_memory()
    context_tokens, note = estimate_context_tokens(model_info, ollama_model_size(model_name), free_bytes)

    output_tokens = 4096
    if "thinking" in capabilities:
        # Keep three quarters of the context for the conversation itself
        output_tokens = min(THINKING_OUTPUT_TOKENS, context_tokens // 4)

    profile = dict(BASIC_PROFILE)
    profile.update({
        "context_tokens": context_tokens,
        "output_tokens": output_tokens,
        "created_automatically": True,
        "note": note,
    })
    notes = [
        f"Made a model profile for {model_name}: {context_tokens:,} tokens of context, "
        f"{output_tokens:,} tokens per reply. You can change it in {profiles_path()}.",
    ]
    if "tools" not in capabilities:
        notes.append(
            f"{model_name} doesn't report tool support. Oceanus needs tools for most tasks, "
            "so this model may only be able to answer in text."
        )
    return profile, notes


def save_user_profile(model_name: str, profile: dict) -> None:
    """ Add one model's profile to the user's file and keep everything else in it """
    path = profiles_path()
    # Check the whole file first, so a broken file is reported instead of overwritten
    read_user_profiles()
    data = {}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    ollama_profiles = data.setdefault("ollama", {})
    ollama_profiles[model_name] = profile
    write_json_file(path, data)


def ensure_model_profile(model: str) -> list[str]:
    """ Write a profile the first time an Ollama model is used, and return notes for the user """
    if not model.startswith(OLLAMA_PREFIX):
        return []
    model_name = model.removeprefix(OLLAMA_PREFIX)
    if model_name in read_user_profiles():
        return []

    if model_name in TESTED_PROFILES:
        # A model with tested values starts from them, so the file shows every setting
        profile = dict(BASIC_PROFILE)
        profile.update(TESTED_PROFILES[model_name])
        notes = [f"Saved the tested model profile for {model_name} to {profiles_path()}."]
    else:
        try:
            profile, notes = build_basic_profile(model_name)
        except (OSError, ValueError, HTTPException):
            # Ollama isn't reachable. The request will report that, and the profile is made next time.
            return []
    save_user_profile(model_name, profile)
    return notes
