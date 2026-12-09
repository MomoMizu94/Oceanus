""" Leave old thinking out of a request so it doesn't fill the context """

# Ollama puts a reply's saved thinking back into the prompt on every later request.
# Over a long task, that old thinking can take more room than the conversation itself.
# The edits and tool results that came out of that thinking stay in the request.
# Only the thinking text is left out. Saved sessions keep all of it.


def trim_old_thinking(messages: list[dict], recent_turns: int) -> list[dict]:
    """ Return a copy of the request with thinking kept only on the newest replies """
    # Thinking from before the latest user message belongs to an earlier task, so it's always left out.
    # In the current task, only the last recent_turns replies keep their thinking.
    latest_user_index = -1
    for index, message in enumerate(messages):
        if message.get("role") == "user":
            latest_user_index = index

    # Walk the current task backwards and note which replies keep their thinking
    kept_indexes = set()
    for index in range(len(messages) - 1, latest_user_index, -1):
        if len(kept_indexes) == recent_turns:
            break
        if messages[index].get("role") == "assistant":
            kept_indexes.add(index)

    request = []
    for index, message in enumerate(messages):
        drop_thinking = (
            message.get("role") == "assistant"
            and "reasoning_content" in message
            and index not in kept_indexes
        )
        if drop_thinking:
            # Copy the message, so the saved conversation keeps its thinking
            message = message.copy()
            del message["reasoning_content"]
        request.append(message)
    return request
