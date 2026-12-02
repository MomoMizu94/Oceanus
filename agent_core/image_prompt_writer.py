""" Let a separate local model write the final image prompt """

# The user can name a prompt-writing model in ~/.oceanus/image-generation.json.
# It reads the user's own words and the chat model's notes, then writes the prompt ComfyUI gets.
import json
import time

from agent_core import ollama_chat
from agent_core.chat_reply import ModelConnectionError
from agent_core.local_image_config import SIZES, get_image_profile, validate_image_request
from agent_core.local_image_runtime import unload_active_ollama


# Long pasted messages are cut to this many characters. The end is kept, because the request is usually there.
MAX_USER_REQUEST_CHARS = 20_000
CONTEXT_TOKENS = 16_384
# Room for two prompts of up to 4,000 characters each
OUTPUT_TOKENS = 4_096
# Ollama makes the model answer in exactly this shape
PROMPT_SCHEMA = {
    "type": "object",
    "properties": {
        "prompt": {"type": "string"},
        "negative_prompt": {"type": "string"},
    },
    "required": ["prompt", "negative_prompt"],
}
SHARED_RULES = """You write prompts for a local text-to-image model.
You get the user's request and notes from a chat assistant. Write the prompt that best produces the picture the user asked for.
- When the user's words and the notes disagree, follow the user's words.
- Use the notes for details from the conversation that the request leaves out.
- Fit the composition to the aspect ratio you're given.
- Each field has at most 4000 characters.
Answer only with the JSON object."""
# Z-Image reads whole sentences, so it gets a description
SENTENCE_RULES = """
- Write the prompt in English, in plain descriptive sentences: subject, setting, composition, style, lighting and colors.
- Put any text that must appear in the picture in double quotes.
- negative_prompt lists things to keep out of the picture. Leave it empty when nothing needs excluding."""
# Illustrious models learned from tagged anime art, so they follow short tags better than sentences
TAG_RULES = """
- Write the prompt in English as comma-separated tags in the Danbooru style, for example: 1girl, solo, long hair, lighthouse, storm, night, rain, dramatic lighting.
- Start with quality tags: masterpiece, best quality, amazing quality.
- Order the tags: subject and count, appearance, clothing, pose and action, setting, lighting, style.
- Use underscores only where a tag normally has them. Don't write full sentences.
- negative_prompt is also tags. Start with: lowres, worst quality, low quality, bad anatomy, bad hands, extra digits, jpeg artifacts, signature, watermark. Add tags for anything else to keep out."""
WRITER_INSTRUCTIONS = {
    "sentences": SHARED_RULES + SENTENCE_RULES,
    "tags": SHARED_RULES + TAG_RULES,
}


def build_writer_messages(
    user_request: str, notes: str, negative_notes: str, size: str, prompt_style: str = "sentences",
) -> list[dict]:
    """ Build the messages the prompt-writing model reads """
    request = user_request.strip()
    if len(request) > MAX_USER_REQUEST_CHARS:
        request = "[...]" + request[-MAX_USER_REQUEST_CHARS:]
    width, height = SIZES[size]
    content = (
        f"User's request:\n{request or '(none)'}\n\n"
        f"Chat assistant's notes for this picture:\n{notes.strip() or '(none)'}\n\n"
        f"Things the chat assistant wants kept out:\n{negative_notes.strip() or '(none)'}\n\n"
        f"Aspect: {size}, {width}x{height} pixels"
    )
    return [
        {"role": "system", "content": WRITER_INSTRUCTIONS[prompt_style]},
        {"role": "user", "content": content},
    ]


def read_written_prompt(reply, size: str, seed: int) -> tuple[str, str]:
    """ Take the prompt and negative prompt out of the writer's answer """
    status = reply.ollama_status
    if status is None or status.stop_reason != "stop":
        raise ValueError("The prompt-writing model's answer was cut off or unfinished. No image was generated.")
    try:
        answer = json.loads(reply.choices[0].message.content or "")
    except json.JSONDecodeError:
        raise ValueError("The prompt-writing model didn't answer with JSON. No image was generated.") from None
    if not isinstance(answer, dict):
        raise ValueError("The prompt-writing model's answer wasn't a JSON object. No image was generated.")
    prompt = answer.get("prompt")
    negative_prompt = answer.get("negative_prompt")
    if not isinstance(prompt, str) or not isinstance(negative_prompt, str):
        raise ValueError("The prompt-writing model's answer is missing its prompt fields. No image was generated.")
    prompt = prompt.strip()
    negative_prompt = negative_prompt.strip()
    # The same limits apply as for a prompt the chat model writes
    validate_image_request(prompt, negative_prompt, size, seed)
    return prompt, negative_prompt


def write_image_prompt(
    config: dict, user_request: str, notes: str, negative_notes: str, size: str, seed: int, *,
    active_model: str = "", should_cancel=None, on_progress=None,
) -> tuple[str, str]:
    """ Unload the chat model, let the writer model write the prompt, then unload the writer """
    model = config["prompt_model"]
    deadline = time.monotonic() + config["timeout_seconds"]

    # Two large models don't fit on the GPU together, so the chat model goes first
    if config["unload_ollama"]:
        unload_active_ollama(active_model, deadline, should_cancel)
    if should_cancel is not None and should_cancel():
        raise InterruptedError("Image generation was cancelled before the prompt was written.")
    if on_progress is not None:
        on_progress(f"Writing the image prompt with {model}.")

    prompt_style = get_image_profile(config)["prompt_style"]
    messages = build_writer_messages(user_request, notes, negative_notes, size, prompt_style)
    try:
        # keep_alive=0 tells Ollama to unload the writer right after it answers.
        # The image seed also makes the written prompt repeatable.
        # With a cancel check, the request streams so that Esc can stop it halfway.
        reply = ollama_chat.complete(
            "ollama_chat/" + model, messages, max_completion_tokens=OUTPUT_TOKENS,
            num_ctx=CONTEXT_TOKENS, think=False, keep_alive=0, answer_schema=PROMPT_SCHEMA,
            timeout=max(1.0, deadline - time.monotonic()), seed=seed,
            stream=should_cancel is not None, should_cancel=should_cancel,
        )
    except ModelConnectionError as error:
        # The tool loop reports OSError to the chat model instead of stopping the task
        raise OSError(
            f"The prompt-writing model {model} didn't answer: {error}. "
            f"If it isn't installed, the user can run `ollama pull {model}`. No image was generated."
        ) from None

    prompt, negative_prompt = read_written_prompt(reply, size, seed)
    # Wait until the writer is really gone, so ComfyUI gets the GPU memory
    unload_active_ollama("ollama_chat/" + model, deadline, should_cancel)
    return prompt, negative_prompt
