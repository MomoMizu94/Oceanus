""" Leave old thinking out of a request so it doesn't fill the context """

# Ollama puts a reply's saved thinking back into the prompt on every later request.
# Over a long task, that old thinking can take more room than the conversation itself.
# The edits and tool results that came out of that thinking stay in the request.
# Only the thinking text is left out. Saved sessions keep all of it.

# Leaving out an older reply's thinking changes the request in the middle, not at the end.
# Qwen's model can't restart reading from the middle of a prompt it has already read,
# so Ollama then reads the whole conversation again. In a long task, that took
# 15 to 25 seconds on almost every turn. So the thinking is left out in batches.
# The newest replies keep it until there are THINKING_TRIM_BATCH more of them than
# the profile asks for. Then the oldest ones lose it together.
THINKING_TRIM_BATCH = 5


def replies_keeping_thinking(reply_count: int, recent_turns: int) -> int:
    """ Return how many of the newest replies in this task keep their thinking """
    # With 0, even the newest reply loses its thinking. That only changes the end
    # of the request, so Ollama doesn't need to read it all again.
    if recent_turns == 0:
        return 0
    if reply_count <= recent_turns:
        return reply_count
    # Example with recent_turns 3: replies 4 to 7 all keep their thinking.
    # At reply 8, the oldest 5 lose it, and 3 keep it again.
    replies_past_recent = reply_count - recent_turns
    return recent_turns + replies_past_recent % THINKING_TRIM_BATCH


def trim_old_thinking(messages: list[dict], recent_turns: int) -> list[dict]:
    """ Return a copy of the request with thinking kept only on the newest replies """
    # Thinking from before the latest user message belongs to an earlier task, so it's always left out
    latest_user_index = -1
    for index, message in enumerate(messages):
        if message.get("role") == "user":
            latest_user_index = index

    task_reply_indexes = []
    for index in range(latest_user_index + 1, len(messages)):
        if messages[index].get("role") == "assistant":
            task_reply_indexes.append(index)

    keep_count = replies_keeping_thinking(len(task_reply_indexes), recent_turns)
    kept_indexes = set()
    if keep_count > 0:
        kept_indexes = set(task_reply_indexes[-keep_count:])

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
