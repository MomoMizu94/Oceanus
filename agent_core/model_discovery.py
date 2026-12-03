""" Read installed ollama models from Ollama service """
import json
from urllib.request import urlopen, Request
import re

from agent_core.ollama_chat import ollama_base_url


MAX_MODEL_INFO_BYTES = 1024 * 1024

def list_ollama_models() -> list[str]:
    """ Read installed model tags """
    # Listing models and running them use the same server, set by OLLAMA_API_BASE
    with urlopen(f"{ollama_base_url()}/api/tags", timeout=3) as response:
        payload = json.load(response)

    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        raise ValueError("Invalid Ollama model list")

    names = set()
    for model in payload["models"]:
        if not isinstance(model, dict):
            raise ValueError("Invalid Ollama model entry.")

        name = model.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Invalid Ollama model name.")

        names.add(name)

    return sorted(names)

def get_ollama_model_info(model_name: str) -> dict:
    """ Read bounded model metadata from the configured Ollama service """
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("An Ollama model name is required!")

    api_base = ollama_base_url()

    payload = {"model": model_name, "verbose": False}
    body = json.dumps(payload).encode("utf-8")
    request = Request(f"{api_base}/api/show", data=body, headers={"Content-Type": "application/json"}, method="POST")

    with urlopen(request, timeout=3) as response:
        raw = response.read(MAX_MODEL_INFO_BYTES + 1)
    if len(raw) > MAX_MODEL_INFO_BYTES:
        raise ValueError("Ollama model information is too large!")

    details = json.loads(raw.decode("utf-8"))
    if not isinstance(details, dict):
        raise ValueError("Invalid Ollama model information!")

    return details


def ollama_reasoning_modes(model_name: str) -> list[str | bool]:
    """ Return only reasoning modes explicitly reported by the model """
    details = get_ollama_model_info(model_name)
    thinking = details.get("thinking")
    if thinking is None:
        return []
    if not isinstance(thinking, dict):
        raise ValueError("Invalid model thinking information")
    values = thinking.get("values")
    if not isinstance(values, list) or len(values) > 16:
        raise ValueError("Invalid model thinking modes")
    modes = []
    for value in values:
        if not isinstance(value, bool):
            if not isinstance(value, str) or re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", value) is None:
                raise ValueError("Invalid model thinking mode")
        if value not in modes:
            modes.append(value)
    return modes


def ollama_supports_images(model_name: str) -> bool:
    """ Ask Ollama whether this model reports image support """
    details = get_ollama_model_info(model_name)

    capabilities = details.get("capabilities")
    if not isinstance(capabilities, list):
        raise ValueError("Ollama did not provide model capabilities!")

    for capability in capabilities:
        if not isinstance(capability, str):
            raise ValueError("Invalid Ollama capability!")

    return "vision" in capabilities


def ollama_model_size(model_name: str) -> int | None:
    """ Return the size of a model's files in bytes, or None when Ollama doesn't list it """
    with urlopen(f"{ollama_base_url()}/api/tags", timeout=3) as response:
        payload = json.load(response)
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        raise ValueError("Invalid Ollama model list")
    for model in models:
        if isinstance(model, dict) and model.get("name") == model_name:
            size = model.get("size")
            if type(size) is int and size > 0:
                return size
    return None


def ollama_loaded_graphics_memory() -> int:
    """ Return the graphics memory, in bytes, that Ollama's loaded models hold right now """
    # Ollama unloads these when another model needs the room, so that memory counts as free
    with urlopen(f"{ollama_base_url()}/api/ps", timeout=3) as response:
        payload = json.load(response)
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        raise ValueError("Invalid list of loaded Ollama models")
    total = 0
    for model in models:
        size = model.get("size_vram") if isinstance(model, dict) else None
        if type(size) is int and size > 0:
            total += size
    return total
