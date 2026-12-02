""" Reply objects that model clients return """

# The rest of Oceanus reads these replies the same way it read LiteLLM's.
# Because the shape stays the same, saved sessions keep working.
from dataclasses import dataclass, field
import time
import uuid


class ModelConnectionError(RuntimeError):
    """ The model server can't be reached or answered with an error """


class ModelTimeoutError(ModelConnectionError):
    """ The model server took too long to answer """


@dataclass
class ToolFunction:
    """ The name of a tool the model wants to call, and its arguments """
    name: str
    # The arguments are stored as JSON text, for example '{"path": "notes.txt"}'
    arguments: str


@dataclass
class ToolCall:
    """ One tool call in a model reply """
    id: str
    function: ToolFunction
    type: str = "function"


@dataclass
class ReplyMessage:
    """ The text, thinking and tool calls in one model reply """
    content: str | None
    tool_calls: list[ToolCall] | None = None
    reasoning_content: str | None = None
    role: str = "assistant"

    def model_dump(self, exclude_none: bool = False) -> dict:
        """ Return the reply as a dictionary for the saved conversation """
        # The keys are in the same order LiteLLM used, so old and new sessions look the same
        dumped = {"content": self.content, "role": self.role}
        if self.tool_calls is not None:
            calls = []
            for call in self.tool_calls:
                calls.append({
                    "function": {"arguments": call.function.arguments, "name": call.function.name},
                    "id": call.id,
                    "type": call.type,
                })
            dumped["tool_calls"] = calls
        else:
            dumped["tool_calls"] = None
        dumped["reasoning_content"] = self.reasoning_content
        if exclude_none:
            return {key: value for key, value in dumped.items() if value is not None}
        return dumped


@dataclass
class Choice:
    """ One answer from the model, and why it stopped """
    message: ReplyMessage
    finish_reason: str
    index: int = 0


@dataclass
class Usage:
    """ How many tokens a request used """
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass
class OllamaStatus:
    """ How Ollama says a request ended """
    # "stop" or "length". None means Ollama's answer didn't say, so the reply isn't trusted.
    stop_reason: str | None
    # Ollama's own token counts. None means the answer had no usable count.
    prompt_tokens: int | None
    output_tokens: int | None


@dataclass
class ChatResponse:
    """ The full response to one model request """
    model: str
    choices: list[Choice]
    usage: Usage | None = None
    # Only replies from Ollama have this. It isn't part of the HTTP API's answer.
    ollama_status: OllamaStatus | None = None
    id: str = field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex}")
    created: int = field(default_factory=lambda: int(time.time()))

    def model_dump(self, exclude_none: bool = False) -> dict:
        """ Return the response as a dictionary for the HTTP API """
        # The HTTP API answers in the same format as OpenAI's chat API
        choices = []
        for choice in self.choices:
            choices.append({
                "finish_reason": choice.finish_reason,
                "index": choice.index,
                "message": choice.message.model_dump(exclude_none=exclude_none),
            })
        dumped = {
            "id": self.id,
            "created": self.created,
            "model": self.model,
            "object": "chat.completion",
            "choices": choices,
        }
        if self.usage is not None:
            dumped["usage"] = {
                "completion_tokens": self.usage.completion_tokens,
                "prompt_tokens": self.usage.prompt_tokens,
                "total_tokens": self.usage.total_tokens,
            }
        elif not exclude_none:
            dumped["usage"] = None
        return dumped


def new_tool_call_id() -> str:
    """ Make an id for a tool call that arrived without one """
    return f"call_{uuid.uuid4().hex[:8]}"
