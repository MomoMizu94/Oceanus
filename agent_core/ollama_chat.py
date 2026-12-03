""" Send chat requests straight to Ollama """

# Oceanus saves conversations in the OpenAI chat format, and Ollama uses its own
# format. The functions below convert between the two exactly the way LiteLLM
# did, so Ollama gets the same requests as before.
import json
import os
import time

import httpx

from agent_core.cancellable_http import CancellableClient, cancel_when
from agent_core.chat_reply import (
    ChatResponse, Choice, ModelConnectionError, ModelTimeoutError, OllamaStatus, ReplyMessage,
    ToolCall, ToolFunction, Usage, new_tool_call_id,
)


DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
# LiteLLM waited this long too, so long local answers aren't cut off
DEFAULT_TIMEOUT_SECONDS = 6000
CONNECT_TIMEOUT_SECONDS = 10
# Settings that change how the model picks words. Any other setting name is a mistake.
SAMPLING_OPTIONS = ("temperature", "top_p", "top_k", "min_p", "seed", "repeat_penalty", "presence_penalty")


def ollama_base_url() -> str:
    """ Return the address of the Ollama server """
    configured = os.environ.get("OLLAMA_API_BASE") or DEFAULT_OLLAMA_URL
    url = configured.strip().rstrip("/")
    # Some people set the variable to the chat address instead of the server address
    if url.endswith("/api/chat"):
        url = url.removesuffix("/api/chat")
    return url


def model_name(model: str) -> str:
    """ Turn ollama_chat/qwen:27b into qwen:27b """
    for prefix in ("ollama_chat/", "ollama/"):
        if model.startswith(prefix):
            return model.removeprefix(prefix)
    return model


def _content_text(content) -> str:
    """ Return the text of a message """
    if isinstance(content, str):
        return content
    # A message with images is a list of parts. Its text parts are joined with nothing between them.
    text = ""
    if isinstance(content, list):
        for part in content:
            part_text = part.get("text")
            if part_text:
                text += part_text
    return text


def _content_images(content) -> list[str]:
    """ Return the images in a message as base64 text """
    images = []
    if not isinstance(content, list):
        return images
    for part in content:
        image_url = part.get("image_url")
        if isinstance(image_url, dict):
            image_url = image_url.get("url")
        if not isinstance(image_url, str):
            continue
        # Ollama wants only the image data, without the "data:image/png;base64," part in front
        if image_url.startswith("data:") and "," in image_url:
            image_url = image_url.split(",", 1)[1]
        images.append(image_url)
    return images


def to_ollama_message(message: dict) -> dict:
    """ Convert one saved message to Ollama's format """
    converted = {"role": message.get("role")}
    # Ollama calls the model's thinking "thinking". Oceanus saves it as "reasoning_content".
    thinking = message.get("reasoning_content")
    if thinking is not None:
        converted["thinking"] = thinking
    content = message.get("content")
    converted["content"] = _content_text(content)
    converted["images"] = _content_images(content)

    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list):
        ollama_calls = []
        for call in tool_calls:
            if call.get("type", "function") != "function":
                continue
            function = call.get("function") or {}
            # Oceanus saves the arguments as JSON text. Ollama wants them as a JSON object.
            arguments = {}
            if "arguments" in function:
                arguments = json.loads(function["arguments"])
            ollama_calls.append({"function": {"name": function.get("name") or "", "arguments": arguments}})
        converted["tool_calls"] = ollama_calls

    if message.get("tool_call_id") is not None:
        converted["tool_call_id"] = message["tool_call_id"]
    return converted


def build_payload(
    model: str, messages: list[dict], *, tools: list[dict] | None, num_predict: int,
    num_ctx: int | None = None, think=None, keep_alive=None, sampling: dict | None = None,
    answer_schema: dict | None = None,
) -> dict:
    """ Build the request body for Ollama's chat address """
    options = dict(sampling or {})
    options["num_predict"] = num_predict
    if num_ctx is not None:
        options["num_ctx"] = num_ctx
    payload = {
        "model": model_name(model),
        "messages": [to_ollama_message(message) for message in messages],
        "options": options,
        "stream": False,
    }
    if tools:
        payload["tools"] = tools
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive
    if think is not None:
        payload["think"] = think
    if answer_schema is not None:
        # A JSON schema. Ollama makes the model's answer follow it.
        payload["format"] = answer_schema
    return payload


def post_chat(base_url: str, payload: dict, timeout_seconds: float) -> str:
    """ Send one chat request and return Ollama's answer as text """
    # This is the only function here that uses the network.
    # Tests and evaluation scripts replace it to fake answers or record requests.
    timeout = httpx.Timeout(timeout_seconds, connect=min(CONNECT_TIMEOUT_SECONDS, timeout_seconds))
    try:
        response = httpx.post(f"{base_url}/api/chat", json=payload, timeout=timeout)
    except httpx.TimeoutException as error:
        raise ModelTimeoutError(f"Ollama at {base_url} did not answer within {timeout_seconds:g} seconds") from error
    except httpx.HTTPError as error:
        raise ModelConnectionError(f"Could not reach Ollama at {base_url}: {error}") from error
    if response.status_code >= 400:
        raise ModelConnectionError(f"Ollama returned HTTP {response.status_code}: {error_detail(response)}")
    return response.text


def error_detail(response: httpx.Response) -> str:
    """ Return Ollama's explanation of a failed request """
    # Ollama usually explains the problem in an "error" field
    detail = response.text.strip()
    try:
        detail = response.json().get("error", detail)
    except (ValueError, AttributeError):
        pass
    return detail


def open_chat_stream(base_url: str, payload: dict, timeout_seconds: float, should_cancel=None):
    """ Send a streaming chat request and yield each line Ollama sends """
    # This is the only streaming function here that uses the network.
    # Tests replace it with a list of recorded lines.
    # Each line is one small JSON object, with a few words of thinking or text.
    # When should_cancel turns true, the connection is cut and InterruptedError is raised.
    # timeout_seconds limits the whole request, like it does for a non-streamed one.
    timeout = httpx.Timeout(timeout_seconds, connect=min(CONNECT_TIMEOUT_SECONDS, timeout_seconds))
    deadline = time.monotonic() + timeout_seconds
    client = CancellableClient(timeout=timeout)
    try:
        with client, cancel_when(should_cancel, client, deadline):
            with client.stream("POST", f"{base_url}/api/chat", json=payload) as response:
                if response.status_code >= 400:
                    response.read()
                    raise ModelConnectionError(
                        f"Ollama returned HTTP {response.status_code}: {error_detail(response)}"
                    )
                for line in response.iter_lines():
                    if client.cancelled:
                        break
                    if line.strip():
                        yield line
    except httpx.TimeoutException as error:
        if client.cancelled:
            raise stopped_error(client, base_url, timeout_seconds) from None
        raise ModelTimeoutError(f"Ollama at {base_url} did not answer within {timeout_seconds:g} seconds") from error
    except httpx.HTTPError as error:
        if client.cancelled:
            raise stopped_error(client, base_url, timeout_seconds) from None
        raise ModelConnectionError(f"Could not reach Ollama at {base_url}: {error}") from error
    if client.cancelled:
        raise stopped_error(client, base_url, timeout_seconds)


def stopped_error(client: CancellableClient, base_url: str, timeout_seconds: float) -> Exception:
    """ Return the error for a request that Esc or the time limit stopped """
    if client.timed_out:
        return ModelTimeoutError(f"Ollama at {base_url} did not finish within {timeout_seconds:g} seconds")
    return InterruptedError("The model request was cancelled")


def read_stream(lines, on_delta=None) -> dict:
    """ Join Ollama's streamed lines into the same answer a non-streamed request gets """
    # on_delta(kind, text) gets each new piece as it arrives. kind is "thinking" or "content".
    thinking_parts = []
    content_parts = []
    tool_calls = []
    last_line = {}
    for line in lines:
        try:
            chunk = json.loads(line)
        except json.JSONDecodeError as error:
            raise ModelConnectionError(f"Ollama sent a line that wasn't valid JSON: {error}") from None
        if not isinstance(chunk, dict):
            raise ModelConnectionError("Ollama sent a line that wasn't a JSON object")
        # Ollama can report a problem in the middle of a stream, after a successful start
        if "error" in chunk:
            raise ModelConnectionError(f"Ollama reported an error: {chunk['error']}")
        message = chunk.get("message") or {}
        thinking = message.get("thinking")
        if isinstance(thinking, str) and thinking:
            thinking_parts.append(thinking)
            if on_delta is not None:
                on_delta("thinking", thinking)
        content = message.get("content")
        if isinstance(content, str) and content:
            content_parts.append(content)
            if on_delta is not None:
                on_delta("content", content)
        # A tool call arrives whole, in one line
        calls = message.get("tool_calls")
        if isinstance(calls, list):
            tool_calls.extend(calls)
        # Only the last line has "done": true, the stop reason and the token counts
        if chunk.get("done") is True:
            last_line = chunk

    joined_message = {"role": "assistant", "content": "".join(content_parts)}
    if thinking_parts:
        joined_message["thinking"] = "".join(thinking_parts)
    if tool_calls:
        joined_message["tool_calls"] = tool_calls
    # A stream that stopped early has no "done" line. Its stop reason then stays empty,
    # and Oceanus refuses the reply the same way it refuses an unfinished non-streamed answer.
    answer = {}
    for key, value in last_line.items():
        if key != "message":
            answer[key] = value
    answer["message"] = joined_message
    return answer


def read_status(data: dict) -> OllamaStatus:
    """ Read how Ollama says the request ended """
    # A finished answer has "done": true. Anything else leaves the stop reason empty,
    # and Oceanus then refuses to use the reply.
    stop_reason = None
    if data.get("done") is True and data.get("done_reason") in ("stop", "length"):
        stop_reason = data["done_reason"]

    # Counts that are missing, negative or not whole numbers are left empty
    prompt_tokens = data.get("prompt_eval_count")
    if type(prompt_tokens) is not int or prompt_tokens < 0:
        prompt_tokens = None
    output_tokens = data.get("eval_count")
    if type(output_tokens) is not int or output_tokens < 0:
        output_tokens = None
    return OllamaStatus(stop_reason=stop_reason, prompt_tokens=prompt_tokens, output_tokens=output_tokens)


def parse_reply(raw_text: str, model: str) -> ChatResponse:
    """ Turn Ollama's answer text into a reply object """
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as error:
        # The error names only the position, so the answer's text doesn't end up in messages
        raise ModelConnectionError(f"Ollama's answer wasn't valid JSON: {error}") from None
    if not isinstance(data, dict):
        raise ModelConnectionError("Ollama's answer wasn't a JSON object")
    return parse_data(data, model)


def parse_data(data: dict, model: str) -> ChatResponse:
    """ Turn Ollama's answer into a reply object """
    # Streamed and non-streamed answers both end here, so they give the same reply
    message = data.get("message") or {}

    tool_calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        arguments = function.get("arguments", {})
        # Save the arguments as JSON text, written the same way LiteLLM wrote them
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments)
        call_id = call.get("id") or new_tool_call_id()
        tool_calls.append(ToolCall(id=call_id, function=ToolFunction(name=function.get("name") or "", arguments=arguments)))

    reply = ReplyMessage(
        content=message.get("content"),
        tool_calls=tool_calls or None,
        reasoning_content=message.get("thinking"),
    )
    # Ollama says "length" when the answer was cut off at the output limit
    if tool_calls:
        finish_reason = "tool_calls"
    elif data.get("done_reason") == "length":
        finish_reason = "length"
    else:
        finish_reason = "stop"

    status = read_status(data)
    # Usage needs numbers, so a missing or bad count is shown as 0
    prompt_tokens = status.prompt_tokens or 0
    output_tokens = status.output_tokens or 0
    usage = Usage(prompt_tokens=prompt_tokens, completion_tokens=output_tokens,
                  total_tokens=prompt_tokens + output_tokens)
    return ChatResponse(model="ollama_chat/" + model_name(model),
                        choices=[Choice(message=reply, finish_reason=finish_reason)], usage=usage,
                        ollama_status=status)


def complete(
    model: str, messages: list[dict], tools: list[dict] | None = None, *,
    max_completion_tokens: int, stream: bool = False, num_ctx: int | None = None,
    think=None, timeout: float | None = None, keep_alive=None, max_retries: int | None = None,
    answer_schema: dict | None = None, on_delta=None, should_cancel=None, **sampling,
) -> ChatResponse:
    """ Send one chat request to Ollama and return the reply """
    # max_retries is accepted so both clients take the same options.
    # It's ignored, because Oceanus never retries local requests.
    # With stream=True, on_delta(kind, text) sees the reply as it's written,
    # and should_cancel() can stop the request at any moment.
    unknown = sorted(set(sampling) - set(SAMPLING_OPTIONS))
    if unknown:
        raise TypeError(f"Unsupported Ollama options: {', '.join(unknown)}")

    payload = build_payload(
        model, messages, tools=tools, num_predict=max_completion_tokens, num_ctx=num_ctx,
        think=think, keep_alive=keep_alive, sampling=sampling, answer_schema=answer_schema,
    )
    timeout_seconds = timeout or DEFAULT_TIMEOUT_SECONDS
    if stream:
        payload["stream"] = True
        lines = open_chat_stream(ollama_base_url(), payload, timeout_seconds, should_cancel)
        try:
            answer = read_stream(lines, on_delta)
        finally:
            # Close the connection now, even when a broken line stopped the reading
            lines.close()
        return parse_data(answer, model)
    raw_text = post_chat(ollama_base_url(), payload, timeout_seconds)
    return parse_reply(raw_text, model)
