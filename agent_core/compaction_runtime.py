from collections.abc import Callable


from agent_core import model_client
from agent_core.model_profiles import get_model_profile
from agent_core.compaction import (
    MAX_COMPACTION_SUMMARY_CHARS,
    RESERVE_TOKENS,
    build_compaction_request,
    build_compacted_context,
    clear_old_tool_results,
    estimate_request_tokens,
    select_compaction_messages,
    should_compact,
)
from agent_core.turn_budget import RUNTIME_NOTE_PREFIX


# Room for the model's thinking and a summary up to its character limit, about 2,300 tokens
COMPACTION_OUTPUT_TOKENS = 8192
COMPACTION_TIMEOUT_SECONDS = 180
# Clearing old results is enough when it brings the request down to this share of the input room.
# Otherwise the next few results would fill it again, and each clearing makes Ollama read
# the whole context again. Below this share, a good number of turns fit before the next one.
CLEARING_TARGET_SHARE = 0.7
# A task may summarize again once this many model turns have passed since its last summary.
# If the context fills sooner, the summary didn't free enough room, and summarizing
# again would only repeat it. So the task stops instead.
MIN_TURNS_BETWEEN_SUMMARIES = 5


def compact_before_request(
    active_messages: list[dict],
    tools: list[dict],
    *,
    model: str,
    reasoning: str | bool | None = None,
    summary_allowed: bool = True,
    should_cancel: Callable[[], bool] | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> str | None:
    """ Make room in the active context when the next request would nearly fill it """
    # Returns "cleared" when old tool results were replaced by short notes,
    # "summarized" when older exchanges were replaced by a summary, or None when nothing changed.
    # Clearing comes first, because it needs no model call and keeps the conversation as it was.
    # summary_allowed is False when this task summarized only a few turns ago.
    context_tokens = model_client.get_context_tokens(model)
    if context_tokens is None:
        return None

    image_reserve = None
    for message in active_messages:
        if message.get("attachments"):
            # How many tokens each image takes depends on the model's image reader.
            # Without a measured number in the profile, the context can't be counted safely.
            image_reserve = get_model_profile(model)["image_token_reserve"]
            if image_reserve is None:
                return None
            break

    def check_cancelled() -> None:
        if should_cancel is not None and should_cancel():
            raise InterruptedError("Compaction cancelled!")

    # A cleared copy that fits, kept in case summarizing fails
    cleared_fallback = None
    try:
        check_cancelled()
        output_tokens = model_client.get_max_completion_tokens(model)
        input_tokens = estimate_request_tokens(
            active_messages, tools, model=model, image_tokens_per_image=image_reserve,
        )
        needs_compaction = should_compact(input_tokens, context_tokens, output_tokens)
        try:
            model_client.check_request_budget(active_messages, tools)
        except model_client.RequestBudgetExceededError:
            needs_compaction = True
        if not needs_compaction:
            return None

        # First, replace old file and search results with short notes
        cleared_messages, cleared_count = clear_old_tool_results(active_messages)
        if cleared_count:
            cleared_tokens = estimate_request_tokens(
                cleared_messages, tools, model=model, image_tokens_per_image=image_reserve,
            )
            input_room = context_tokens - output_tokens - RESERVE_TOKENS
            cleared_fits = not should_compact(cleared_tokens, context_tokens, output_tokens)
            try:
                model_client.check_request_budget(cleared_messages, tools)
            except model_client.RequestBudgetExceededError:
                cleared_fits = False
            # Use the cleared context when it leaves plenty of room.
            # When a summary isn't allowed now, any room at all will do.
            plenty_of_room = cleared_tokens <= input_room * CLEARING_TARGET_SHARE
            if cleared_fits and (plenty_of_room or not summary_allowed):
                check_cancelled()
                active_messages[:] = cleared_messages
                if on_progress is not None:
                    on_progress(
                        f"Cleared {cleared_count} old file and search results to make room. "
                        "The full transcript is preserved."
                    )
                return "cleared"
            if cleared_fits:
                cleared_fallback = (cleared_messages, cleared_count)

        # Otherwise summarize. The summary reads the results before clearing,
        # so it can keep facts from them that the model never wrote down.
        if not summary_allowed:
            raise ValueError(
                f"The context filled again less than {MIN_TURNS_BETWEEN_SUMMARIES} turns "
                "after this task's last summary"
            )

        # A summary keeps the instructions of skills the model loaded.
        # When those loads are all that's old enough to summarize, they're summarized as before.
        keep_skill_loads = True
        selection = select_compaction_messages(active_messages)
        if not selection["to_summarize"] and selection["skill_loads"]:
            keep_skill_loads = False
            selection = select_compaction_messages(active_messages, keep_skill_loads=False)
        if not selection["to_summarize"]:
            raise ValueError("Only protected or recent messages remain; there is nothing to summarize")
        current_task = ""
        for message in reversed(active_messages):
            if message.get("role") != "user":
                continue
            content = message.get("content") or ""
            # Oceanus adds short reminders to a request as user messages.
            # The summary should follow what the user asked, not a reminder.
            if isinstance(content, str) and content.startswith(RUNTIME_NOTE_PREFIX):
                continue
            current_task = content
            break

        if on_progress is not None:
            on_progress("Compacting conversation: summarizing older exchanges...")
        summary = generate_compaction_summary(
            selection["to_summarize"], current_task=current_task, model=model,
            reasoning=reasoning, should_cancel=should_cancel,
        )
        check_cancelled()

        def build_candidate(keep_loads: bool) -> list[dict]:
            """ Build the smaller context and check that it fits """
            candidate = build_compacted_context(
                active_messages, summary, tools, model=model,
                context_tokens=context_tokens, output_tokens=output_tokens,
                image_tokens_per_image=image_reserve, keep_skill_loads=keep_loads,
            )
            model_client.check_request_budget(candidate, tools)
            return candidate

        try:
            candidate = build_candidate(keep_skill_loads)
        except (ValueError, model_client.RequestBudgetExceededError):
            if not keep_skill_loads:
                raise
            # The kept skill loads left too little room, so the context is built without them.
            # The summary was written without the loads, so their instructions are gone.
            # That is how every summary worked before loads were kept.
            candidate = build_candidate(False)
        check_cancelled()
    except InterruptedError:
        raise
    except Exception as error:
        # Provider, parsing, and budget failures must leave active history intact
        if should_cancel is not None and should_cancel():
            raise InterruptedError("Compaction cancelled!") from error
        detail = str(error).rstrip(". ")
        # The cleared copy fits, so the task can go on without the summary
        if cleared_fallback is not None:
            cleared_messages, cleared_count = cleared_fallback
            active_messages[:] = cleared_messages
            if on_progress is not None:
                on_progress(
                    f"Summarizing failed: {detail}. Cleared {cleared_count} old file and search "
                    "results instead. The full transcript is preserved."
                )
            return "cleared"
        raise model_client.ModelResponseError(
            f"Stopped: automatic compaction could not prepare the next request. {detail}. "
            "The existing history was preserved. Start a shorter conversation or adjust the limits."
        ) from error

    previous_count = len(active_messages)
    active_messages[:] = candidate
    if on_progress is not None:
        on_progress(
            f"Conversation compacted: {previous_count} active messages reduced to {len(candidate)}. "
            "The full transcript is preserved."
        )
    return "summarized"


def generate_compaction_summary(
        to_summarize: list[dict],
        *,
        current_task: str,
        model: str,
        reasoning: str | bool | None = None,
        should_cancel: Callable[[], bool] | None = None,
) -> str:
    """ Generate a checked summary without modifying the conversation """
    def check_cancelled():
        if should_cancel is not None and should_cancel():
            raise InterruptedError("Compaction cancelled!")

    check_cancelled()
    context_tokens = model_client.get_context_tokens(model)
    if context_tokens is None:
        raise model_client.ModelResponseError("Compaction requires a known model context allocation!")

    request = build_compaction_request(
        to_summarize,
        current_task=current_task,
        model=model,
        context_tokens=context_tokens,
        output_tokens=COMPACTION_OUTPUT_TOKENS,
    )
    check_cancelled()

    # Summary generation is not allowed to execute tools
    response = model_client.call_completion(
        request,
        model=model,
        use_tools=False,
        reasoning=reasoning,
        output_tokens=COMPACTION_OUTPUT_TOKENS,
        timeout_seconds=COMPACTION_TIMEOUT_SECONDS,
        allow_retries=False,
        should_cancel=should_cancel,
    )
    check_cancelled()

    choices = getattr(response, "choices", None)
    if not isinstance(choices, list) or len(choices) != 1:
        raise model_client.ModelResponseError("Extected one compaction summary!")

    choice = choices[0]
    if getattr(choice, "finish_reason", None) != "stop":
        raise model_client.ModelResponseError("The compaction summary was not completed!")

    message = getattr(choice, "message", None)
    if getattr(message, "role", None) != "assistant":
        raise model_client.ModelResponseError("Invalid compaction summary message!")
    if getattr(message, "tool_calls", None) or getattr(message, "function_call", None):
        raise model_client.ModelResponseError("Compaction returned an unexpected tool request!")
    if getattr(message, "refusal", None):
        raise model_client.ModelResponseError("The model refused to summarize the history!")

    content = getattr(message, "content", None)
    if not isinstance(content, str) or not content.strip():
        raise model_client.ModelResponseError("The compaction summary is empty!")

    # Reject oversized summaries
    if len(content) > MAX_COMPACTION_SUMMARY_CHARS:
        raise model_client.ModelResponseError("The compaction summary exceeded its character limit!")

    return content
