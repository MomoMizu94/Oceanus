""" Check whether the graphics card has room for the model that writes the report """

# Other programs, such as Blender or a game, can fill the card's memory.
# Then part of the model runs on the processor, and writing takes several times longer.
from collections.abc import Callable
from urllib.error import URLError

from agent_core.context_estimate import read_free_graphics_memory
from agent_core.model_discovery import ollama_loaded_graphics_memory


GIGABYTE = 1024 ** 3


def free_memory_for_ollama() -> int | None:
    """ Return the card memory Ollama could use in bytes, or None when it can't be read """
    free = read_free_graphics_memory()
    if free is None:
        return None
    # Ollama unloads its idle models when another model needs the room.
    # So their memory counts as free, and an already loaded writer counts too.
    try:
        free += ollama_loaded_graphics_memory()
    except (URLError, OSError, ValueError):
        pass
    return free


def card_has_room(
        min_free_gb: float | None, *,
        free_memory: Callable[[], int | None] = free_memory_for_ollama,
) -> tuple[bool, str]:
    """ Say whether the report can be written now, and why """
    if min_free_gb is None:
        return True, "the card isn't checked"
    free_bytes = free_memory()
    # Without a reading, waiting could last all evening, so the report is written
    if free_bytes is None:
        return True, "the card's free memory couldn't be read"
    free = free_bytes / GIGABYTE
    if free >= min_free_gb:
        return True, f"{free:.1f} GB free"
    return False, f"{free:.1f} GB free, {min_free_gb:g} GB needed"
