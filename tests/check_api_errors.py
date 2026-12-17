""" Checks that the HTTP API turns model errors into the right status codes """

import json
from unittest.mock import patch

from agent_core.chat_reply import ModelConnectionError, ModelTimeoutError
from agent_core.server.api import ChatRequest, chat_completions


request = ChatRequest(
    model="ollama_chat/qwen2.5:7b",
    messages=[{
        "role": "user",
        "content": "Hello"
    }]
)

# A timeout is also a connection error, so this also checks that it isn't reported as 502
cases = [
    (ModelTimeoutError, 504, "model_timeout"),
    (ModelConnectionError, 502, "model_connection_error")
]

for error_class, expected_status, expected_code in cases:
    error = error_class("Simulated failure")

    with patch("agent_core.server.api.call_completion", side_effect=error):
        response = chat_completions(request)

    body = json.loads(response.body)
    assert response.status_code == expected_status
    assert body["error"]["code"] == expected_code
    print(f"{error_class.__name__}: passed")
