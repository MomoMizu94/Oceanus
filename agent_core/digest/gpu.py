""" Check whether the graphics card has room for the model that writes the report """

# Other programs, such as Blender or a game, can fill the card's memory.
# Then part of the model runs on the processor, and writing takes several times longer.
from collections.abc import Callable
import shutil
import subprocess

import httpx

from agent_core.ollama_chat import model_name, ollama_base_url


def free_gpu_memory_gb(run: Callable = subprocess.run) -> float | None:
    """ Return the free memory of the emptiest NVIDIA card in GB, or None when it can't be read """
    path = shutil.which("nvidia-smi")
    if path is None:
        return None
    command = [path, "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    try:
        result = run(command, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    # One line per card, in MiB
    values = []
    for line in result.stdout.splitlines():
        try:
            values.append(float(line.strip()))
        except ValueError:
            continue
    if not values:
        return None
    return max(values) / 1024


def model_already_loaded(model: str, get: Callable = httpx.get) -> bool:
    """ Say whether Ollama already holds the model fully in the card's memory """
    # A loaded model needs no more room, so the report can be written at once
    try:
        response = get(f"{ollama_base_url()}/api/ps", timeout=5)
        loaded = response.json().get("models") or []
    except (httpx.HTTPError, ValueError, AttributeError):
        return False
    wanted = model_name(model)
    for entry in loaded:
        if not isinstance(entry, dict) or entry.get("name") != wanted:
            continue
        size = entry.get("size") or 0
        in_card = entry.get("size_vram") or 0
        if size and in_card >= size:
            return True
    return False


def card_has_room(
        min_free_gb: float | None, model: str, *,
        free_memory: Callable[[], float | None] = free_gpu_memory_gb,
        loaded: Callable[[str], bool] = model_already_loaded,
) -> tuple[bool, str]:
    """ Say whether the report can be written now, and why """
    if min_free_gb is None:
        return True, "the card isn't checked"
    if loaded(model):
        return True, "the model is already loaded"
    free = free_memory()
    # Without a reading, waiting could last all evening, so the report is written
    if free is None:
        return True, "the card's free memory couldn't be read"
    if free >= min_free_gb:
        return True, f"{free:.1f} GB free"
    return False, f"{free:.1f} GB free, {min_free_gb:g} GB needed"
