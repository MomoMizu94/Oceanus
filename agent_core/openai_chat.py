""" Send chat requests to OpenAI """

# Oceanus already saves conversations in OpenAI's format, so messages are sent unchanged.
# The official openai package reads OPENAI_API_KEY and OPENAI_BASE_URL from the environment.
import openai

from agent_core.chat_reply import (
    ChatResponse, Choice, ModelConnectionError, ModelTimeoutError, ReplyMessage, ToolCall,
    ToolFunction, Usage,
)


# The openai package retries a failed request twice by default. LiteLLM used the same setting.
DEFAULT_RETRIES = 2
# Settings that change how the model picks words. Any other setting name is a mistake.
SAMPLING_OPTIONS = ("temperature", "top_p", "seed")
# Model families that can read images. Other models are treated as text only.
IMAGE_MODEL_PREFIXES = ("gpt-4.1", "gpt-4o", "gpt-4-turbo", "gpt-5", "o3", "o4")


def model_name(model: str) -> str:
    """ Turn openai/gpt-4.1 into gpt-4.1 """
    return model.removeprefix("openai/")


def supports_images(model: str) -> bool:
    """ Tell whether an OpenAI model can read pasted images """
    name = model_name(model)
    for prefix in IMAGE_MODEL_PREFIXES:
        if name.startswith(prefix):
            return True
    return False


def build_request(model: str, messages: list[dict], *, tools: list[dict] | None,
                  max_completion_tokens: int, sampling: dict | None = None) -> dict:
    """ Build the request body for OpenAI's chat API """
    request = {
        "messages": messages,
        "model": model_name(model),
        "max_completion_tokens": max_completion_tokens,
    }
    if tools:
        request["tools"] = tools
    request.update(sampling or {})
    return request


def send_request(request: dict, timeout_seconds: float | None, max_retries: int) -> dict:
    """ Send one chat request and return OpenAI's answer as a dictionary """
    # This is the only function here that uses the network.
    # Tests replace it to fake answers without contacting OpenAI.
    try:
        client = openai.OpenAI(max_retries=max_retries)
        options = {}
        if timeout_seconds is not None:
            options["timeout"] = timeout_seconds
        response = client.chat.completions.create(**request, **options)
    except openai.APITimeoutError as error:
        raise ModelTimeoutError(f"OpenAI did not answer in time: {error}") from error
    except openai.APIConnectionError as error:
        raise ModelConnectionError(f"Could not reach OpenAI: {error}") from error
    except openai.APIStatusError as error:
        raise ModelConnectionError(f"OpenAI returned HTTP {error.status_code}: {error.message}") from error
    except openai.OpenAIError as error:
        # For example, OPENAI_API_KEY isn't set
        raise ModelConnectionError(f"OpenAI request failed: {error}") from error
    return response.model_dump()


def parse_reply(data: dict) -> ChatResponse:
    """ Turn OpenAI's answer into a reply object """
    choice = data["choices"][0]
    message = choice.get("message") or {}

    tool_calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        tool_calls.append(ToolCall(
            id=call["id"],
            function=ToolFunction(name=function.get("name") or "", arguments=function.get("arguments") or "{}"),
        ))

    reply = ReplyMessage(content=message.get("content"), tool_calls=tool_calls or None)
    usage = None
    if data.get("usage"):
        usage = Usage(
            prompt_tokens=data["usage"].get("prompt_tokens") or 0,
            completion_tokens=data["usage"].get("completion_tokens") or 0,
            total_tokens=data["usage"].get("total_tokens") or 0,
        )
    finish_reason = choice.get("finish_reason") or "stop"
    return ChatResponse(model=data.get("model") or "", choices=[Choice(message=reply, finish_reason=finish_reason)],
                        usage=usage)


def complete(
    model: str, messages: list[dict], tools: list[dict] | None = None, *,
    max_completion_tokens: int, stream: bool = False, timeout: float | None = None,
    max_retries: int | None = None, num_retries: int | None = None, retry_policy: dict | None = None,
    **sampling,
) -> ChatResponse:
    """ Send one chat request to OpenAI and return the reply """
    # The parameters match the ones LiteLLM accepted, so the code that calls this didn't change.
    # max_retries=0 turns retries off. num_retries and retry_policy were LiteLLM settings and are ignored.
    if stream:
        raise ValueError("Streaming isn't supported yet")
    unknown = sorted(set(sampling) - set(SAMPLING_OPTIONS))
    if unknown:
        raise TypeError(f"Unsupported OpenAI options: {', '.join(unknown)}")

    request = build_request(model, messages, tools=tools, max_completion_tokens=max_completion_tokens,
                            sampling=sampling)
    retries = DEFAULT_RETRIES if max_retries is None else max_retries
    data = send_request(request, timeout, retries)
    return parse_reply(data)
