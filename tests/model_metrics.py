def _read_token_count(usage: object, name: str) -> int | None:
    value = getattr(usage, name, None)

    # A missing or invalid count is unknown, not zero
    if type(value) is not int or value < 0:
        return None

    return value


def build_model_metrics(
    model: str,
    elapsed_seconds: float,
    response: object | None = None,
) -> dict:
    usage = getattr(response, "usage", None)
    response_model = getattr(response, "model", None)

    if not isinstance(response_model, str) or not response_model.strip():
        response_model = None

    input_tokens = _read_token_count(usage, "prompt_tokens")
    output_tokens = _read_token_count(usage, "completion_tokens")
    total_tokens = _read_token_count(usage, "total_tokens")

    return {
        "requested_model": model,
        "response_model": response_model,
        "request_seconds": elapsed_seconds,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }