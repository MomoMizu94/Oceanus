""" Send chat requests to OpenAI """

# Oceanus already saves conversations in OpenAI's format, so messages are sent unchanged.
# The official openai package reads OPENAI_API_KEY and OPENAI_BASE_URL from the environment.
import os
import time

import httpx
import openai

from agent_core.cancellable_http import CancellableClient, cancel_when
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


class OpenAIHttpClient(CancellableClient, openai.DefaultHttpxClient):
    """ The openai package's usual HTTP client, with connections that Esc can cut """

    # DefaultHttpxClient gives the openai package's own timeouts and connection limits

    def cancelled_error(self, request: httpx.Request) -> Exception:
        # The openai package retries network errors after a pause of up to 8 seconds.
        # It passes its own errors on at once, so Esc doesn't wait for those pauses.
        return openai.APIConnectionError(message="The request was cancelled", request=request)


def oceanus_error(error: openai.OpenAIError) -> Exception:
    """ Turn an error from the openai package into the error Oceanus shows """
    # A timeout is also a connection error, so it's checked first
    if isinstance(error, openai.APITimeoutError):
        return ModelTimeoutError(f"OpenAI did not answer in time: {error}")
    if isinstance(error, openai.APIConnectionError):
        return ModelConnectionError(f"Could not reach OpenAI: {error}")
    if isinstance(error, openai.APIStatusError):
        return ModelConnectionError(f"OpenAI returned HTTP {error.status_code}: {error.message}")
    # For example, OPENAI_API_KEY isn't set
    return ModelConnectionError(f"OpenAI request failed: {error}")


def send_request(request: dict, timeout_seconds: float | None, max_retries: int) -> dict:
    """ Send one chat request and return OpenAI's answer as a dictionary """
    # This is the only function here that waits for a whole answer.
    # Tests replace it to fake answers without contacting OpenAI.
    try:
        client = openai.OpenAI(max_retries=max_retries)
        options = {}
        if timeout_seconds is not None:
            options["timeout"] = timeout_seconds
        response = client.chat.completions.create(**request, **options)
    except openai.OpenAIError as error:
        raise oceanus_error(error) from error
    return response.model_dump()


def is_openai_server() -> bool:
    """ Tell whether requests go to OpenAI's own server """
    # OPENAI_BASE_URL can point at another server that speaks the same API
    base_url = os.environ.get("OPENAI_BASE_URL") or ""
    if not base_url:
        return True
    return httpx.URL(base_url).host == "api.openai.com"


def open_chat_stream(request: dict, timeout_seconds: float | None, max_retries: int, should_cancel=None):
    """ Send a streaming chat request and yield each piece OpenAI sends, as a dictionary """
    # This is the only streaming function here that uses the network.
    # Tests replace it with a list of recorded pieces.
    # When should_cancel turns true, the connection is cut and InterruptedError is raised.
    # timeout_seconds, when given, limits the whole request.
    options = {"stream": True}
    # include_usage adds a last piece with the token counts.
    # Some other servers refuse fields they don't know, so only OpenAI gets it.
    if is_openai_server():
        options["stream_options"] = {"include_usage": True}
    deadline = None
    if timeout_seconds is not None:
        options["timeout"] = timeout_seconds
        deadline = time.monotonic() + timeout_seconds
    http_client = OpenAIHttpClient()
    try:
        with http_client, cancel_when(should_cancel, http_client, deadline):
            client = openai.OpenAI(max_retries=max_retries, http_client=http_client)
            with client.chat.completions.create(**request, **options) as stream:
                for chunk in stream:
                    if http_client.cancelled:
                        break
                    yield chunk.model_dump()
    except openai.OpenAIError as error:
        if http_client.cancelled:
            raise stopped_error(http_client, timeout_seconds) from None
        raise oceanus_error(error) from error
    except httpx.HTTPError as error:
        # A connection that breaks after the answer started arrives here
        if http_client.cancelled:
            raise stopped_error(http_client, timeout_seconds) from None
        raise ModelConnectionError(f"Lost the connection to OpenAI: {error}") from error
    if http_client.cancelled:
        raise stopped_error(http_client, timeout_seconds)


def stopped_error(http_client: CancellableClient, timeout_seconds: float | None) -> Exception:
    """ Return the error for a request that Esc or the time limit stopped """
    if http_client.timed_out:
        return ModelTimeoutError(f"OpenAI did not finish within {timeout_seconds:g} seconds")
    return InterruptedError("The model request was cancelled")


def add_tool_call_piece(calls_by_index: dict, piece: dict) -> None:
    """ Add one streamed piece of a tool call to the call it belongs to """
    # OpenAI sends the call's id and name first. The arguments follow in many small pieces.
    # index tells which call a piece belongs to when the model asks for several tools.
    index = piece.get("index", 0)
    if index not in calls_by_index:
        calls_by_index[index] = {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
    call = calls_by_index[index]
    if piece.get("id"):
        call["id"] = piece["id"]
    function = piece.get("function") or {}
    if function.get("name"):
        call["function"]["name"] += function["name"]
    if function.get("arguments"):
        call["function"]["arguments"] += function["arguments"]


def read_stream(chunks, on_delta=None) -> dict:
    """ Join OpenAI's streamed pieces into the same answer a non-streamed request gets """
    # on_delta("content", text) gets each new piece of text as it arrives
    content_parts = []
    calls_by_index = {}
    finish_reason = None
    usage = None
    model = ""
    for chunk in chunks:
        model = chunk.get("model") or model
        # With include_usage, the token counts come in one last piece that has no choices
        if chunk.get("usage"):
            usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            # Oceanus asks for one answer, which is choice 0
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta") or {}
            text = delta.get("content")
            if text:
                content_parts.append(text)
                if on_delta is not None:
                    on_delta("content", text)
            for piece in delta.get("tool_calls") or []:
                add_tool_call_piece(calls_by_index, piece)
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]

    # A stream that stopped early has no finish reason, and its tool calls may be cut off
    if finish_reason is None:
        raise ModelConnectionError("OpenAI's answer stopped before it was finished")
    content = None
    if content_parts:
        content = "".join(content_parts)
    message = {"role": "assistant", "content": content}
    if calls_by_index:
        tool_calls = []
        for index in sorted(calls_by_index):
            call = calls_by_index[index]
            if not call["id"]:
                raise ModelConnectionError("OpenAI sent a tool call without an id")
            tool_calls.append(call)
        message["tool_calls"] = tool_calls
    return {"model": model, "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": usage}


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
    max_retries: int | None = None, on_delta=None, should_cancel=None, **sampling,
) -> ChatResponse:
    """ Send one chat request to OpenAI and return the reply """
    # max_retries=0 turns retries off. Without it, a failed request is tried twice more.
    # With stream=True, on_delta(kind, text) sees the reply as it's written,
    # and should_cancel() can stop the request at any moment.
    unknown = sorted(set(sampling) - set(SAMPLING_OPTIONS))
    if unknown:
        raise TypeError(f"Unsupported OpenAI options: {', '.join(unknown)}")

    request = build_request(model, messages, tools=tools, max_completion_tokens=max_completion_tokens,
                            sampling=sampling)
    retries = DEFAULT_RETRIES if max_retries is None else max_retries
    if stream:
        chunks = open_chat_stream(request, timeout, retries, should_cancel)
        try:
            data = read_stream(chunks, on_delta)
        finally:
            # Close the connection now, even when a broken piece stopped the reading
            chunks.close()
        return parse_reply(data)
    data = send_request(request, timeout, retries)
    return parse_reply(data)
