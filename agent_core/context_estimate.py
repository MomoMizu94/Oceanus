""" Estimate how much context fits in the graphics card's memory """

# A model on the graphics card needs memory for two things.
# The first is its weights, which take about the size of its files.
# The second is the history of every token in the context, which grows with the context size.
# Ollama reports each model's layers, and the history size per token follows from them.
# On a 32 GB card, measured use matched this to within a few percent for Qwen and Devstral.
import math
import subprocess
from datetime import date
from pathlib import Path


MEBIBYTE = 2**20
# Used when the memory or the model's layers can't be read
FALLBACK_CONTEXT_TOKENS = 32_768
# Large contexts make every request slower to start, so automatic profiles stop here
MAX_AUTOMATIC_CONTEXT_TOKENS = 131_072
# Below this, Oceanus has too little room for its instructions and tool results
MIN_CONTEXT_TOKENS = 8_192
# Contexts are rounded down to a multiple of this
CONTEXT_STEP = 4_096
# Part of the free memory is kept spare, for the desktop and other programs
SPARE_SHARE = 0.10
# Ollama stores the history as 16-bit numbers by default, which is 2 bytes each
BYTES_PER_HISTORY_VALUE = 2


def read_nvidia_free_memory() -> int | None:
    """ Return the free memory of all NVIDIA cards in bytes, or None without nvidia-smi """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    total = 0
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        try:
            # nvidia-smi reports mebibytes
            total += int(line.strip()) * MEBIBYTE
        except ValueError:
            return None
    if total == 0:
        return None
    return total


def read_amd_free_memory(drm_folder: Path = Path("/sys/class/drm")) -> int | None:
    """ Return the free memory of all AMD cards in bytes, or None when Linux doesn't report it """
    total = 0
    for device in sorted(drm_folder.glob("card*/device")):
        try:
            capacity = int((device / "mem_info_vram_total").read_text())
            used = int((device / "mem_info_vram_used").read_text())
        except (OSError, ValueError):
            continue
        total += max(0, capacity - used)
    if total == 0:
        return None
    return total


def read_free_graphics_memory() -> int | None:
    """ Return the free graphics memory in bytes, or None when it can't be read """
    # Macs and computers without a supported card return None, and the estimate falls back
    free = read_nvidia_free_memory()
    if free is None:
        free = read_amd_free_memory()
    return free


def read_whole_number(model_info: dict, key: str) -> int | None:
    """ Return one whole-number field from Ollama's model details, or None """
    value = model_info.get(key)
    if type(value) is int and value > 0:
        return value
    return None


def history_sizes(model_info: dict) -> tuple[int, int] | None:
    """ Return the history bytes per context token, and the bytes for short-window layers """
    # Returns None when the details don't say enough to estimate
    architecture = model_info.get("general.architecture")
    if not isinstance(architecture, str):
        return None
    prefix = architecture + "."
    layers = read_whole_number(model_info, prefix + "block_count")
    if layers is None:
        return None

    # Each layer stores a key and a value for every token. Their length can be given directly.
    key_length = read_whole_number(model_info, prefix + "attention.key_length")
    value_length = read_whole_number(model_info, prefix + "attention.value_length")
    if key_length is None or value_length is None:
        # Otherwise it's the model's width split across its attention heads
        width = read_whole_number(model_info, prefix + "embedding_length")
        heads = read_whole_number(model_info, prefix + "attention.head_count")
        if width is None or heads is None:
            return None
        key_length = width // heads
        value_length = width // heads

    # The number of stored heads can be one number, or one number for each layer
    stored_heads = model_info.get(prefix + "attention.head_count_kv")
    if type(stored_heads) is int and stored_heads > 0:
        heads_per_layer = [stored_heads] * layers
    elif isinstance(stored_heads, list) and len(stored_heads) == layers:
        heads_per_layer = stored_heads
        for value in heads_per_layer:
            if type(value) is not int or value < 0:
                return None
    else:
        return None

    # Some models look back only a short window in most layers, such as Gemma.
    # Those layers need memory for the window only, however long the context is.
    window_pattern = model_info.get(prefix + "attention.sliding_window_pattern")
    window = read_whole_number(model_info, prefix + "attention.sliding_window")
    uses_windows = (
        isinstance(window_pattern, list) and len(window_pattern) == layers and window is not None
    )
    window_key_length = read_whole_number(model_info, prefix + "attention.key_length_swa") or key_length
    window_value_length = read_whole_number(model_info, prefix + "attention.value_length_swa") or value_length
    # Other models keep a full history only in every few layers, such as Qwen 3.8.
    # The layers in between keep a small fixed state, which is left out here.
    full_history_interval = read_whole_number(model_info, prefix + "full_attention_interval")

    bytes_per_token = 0
    window_bytes = 0
    for layer in range(layers):
        heads = heads_per_layer[layer]
        if uses_windows and window_pattern[layer] is True:
            layer_bytes = heads * (window_key_length + window_value_length) * BYTES_PER_HISTORY_VALUE
            window_bytes += layer_bytes * window
            continue
        if full_history_interval is not None and (layer + 1) % full_history_interval != 0:
            continue
        bytes_per_token += heads * (key_length + value_length) * BYTES_PER_HISTORY_VALUE
    if bytes_per_token == 0:
        return None
    return bytes_per_token, window_bytes


def estimate_context_tokens(model_info: dict, weights_bytes: int | None,
                            free_bytes: int | None) -> tuple[int, str]:
    """ Return a context size that should fit, and a note that says how it was found """
    architecture = model_info.get("general.architecture", "")
    trained = read_whole_number(model_info, f"{architecture}.context_length")
    upper_limit = MAX_AUTOMATIC_CONTEXT_TOKENS
    if trained is not None:
        upper_limit = min(upper_limit, trained)
    today = date.today().isoformat()

    sizes = history_sizes(model_info)
    if free_bytes is None or weights_bytes is None or sizes is None:
        tokens = min(FALLBACK_CONTEXT_TOKENS, upper_limit)
        if free_bytes is None:
            reason = "the graphics memory couldn't be read"
        elif weights_bytes is None:
            reason = "Ollama didn't report the model's size"
        else:
            reason = "Ollama's model details didn't say enough"
        return tokens, f"Default of {tokens:,} tokens on {today}, because {reason}."

    bytes_per_token, window_bytes = sizes
    usable = free_bytes * (1 - SPARE_SHARE) - weights_bytes - window_bytes
    fitting = math.floor(usable / bytes_per_token) if usable > 0 else 0
    tokens = fitting // CONTEXT_STEP * CONTEXT_STEP
    tokens = max(MIN_CONTEXT_TOKENS, min(tokens, upper_limit))

    note = (
        f"Estimated on {today}: {free_bytes // MEBIBYTE:,} MiB free graphics memory, "
        f"{weights_bytes // MEBIBYTE:,} MiB for the model, "
        f"{bytes_per_token / 1024:,.0f} KiB per context token, "
        f"{SPARE_SHARE:.0%} of free memory kept spare."
    )
    if fitting < MIN_CONTEXT_TOKENS:
        note += " The model may not fit in graphics memory, so it can run slowly."
    return tokens, note
