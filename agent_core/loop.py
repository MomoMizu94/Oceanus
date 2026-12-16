# Call the model, execute requested tools, append results, and repeat until done
import json
from collections import deque
from collections.abc import Callable
from pathlib import Path
from copy import deepcopy

from agent_core.model_client import (
    call_model, DEFAULT_MODEL, ModelResponseError, ModelOutputTruncatedError,
)
from agent_core.tools.registry import (
    check_tool_arguments, get_tool_function, get_tool_runtime, get_tool_schemas,
    has_structured_result, OPT_IN_TOOLS, TOOL_REGISTRY,
)
from agent_core.tools.context import ToolContext, build_tool_arguments
from agent_core.tools.explore import EXPLORE_MAX_TURNS, EXPLORE_TOOLS, load_explore_prompt
from agent_core.skills import SkillLoader, previously_loaded_skills
from agent_core.tools.reddit import RedditLookupScope
from agent_core.shell_sandbox import ShellSandboxError
from agent_core.compaction_runtime import MIN_TURNS_BETWEEN_SUMMARIES, compact_before_request
from agent_core.model_profiles import get_model_profile
from agent_core.thinking_budget import ThinkingBudget, ThinkingBudgetExceededError
from agent_core.thinking_history import trim_old_thinking
from agent_core.turn_budget import build_turn_budget_request, remove_runtime_notes
from agent_core.tool_progress import describe_tool_outcome
from agent_core.output_recovery import (
    MAX_OUTPUT_RECOVERY_ATTEMPTS, RECOVERY_FINAL_GUIDANCE, RECOVERY_STEP_GUIDANCE, REDUCED_REASONING,
    build_recovery_request, qwen_recovery_context,
)
from agent_core.memory.recovery import CheckpointError, save_recovery_checkpoint
from agent_core.permissions import PermissionMode, automatically_approve
from agent_core.local_image_runtime import ImageCleanupError

DEFAULT_MAX_TURNS = 30
PROGRESS_AFTER_TOOL_CALLS = 3

def run_agent(
        task: str,
        max_turns: int = DEFAULT_MAX_TURNS,
        system_prompt: str = "",
        model: str = DEFAULT_MODEL,
        conversation_history: list[dict] | None = None,
        on_progress: Callable[[str], None] | None = None,
        on_approval: Callable[[str, str], bool] | None = None,
        on_tool_result: Callable[[str, str], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
        on_file_approval: Callable[[str, str], bool] | None = None,
        allowed_tools: set[str] | None = None,
        on_tool_status: Callable[[str, str], None] | None = None,
        on_search_approval: Callable[[str, str, str], bool] | None = None,
        on_edit_approval: Callable[[str, str], bool] | None = None,
        on_sensitive_approval: Callable[[str, str, str], bool] | None = None,
        on_discovery_approval: Callable[[str, str], bool] | None = None,
        on_web_approval: Callable[[str], bool] | None = None,
        on_fetch_approval: Callable[[str], bool] | None = None,
        *,
        on_render_approval: Callable[[str], bool] | None = None,
        on_pdf_fetch_approval: Callable[[str], bool] | None = None,
        attachments: list[dict] | None = None,
        reasoning: str | bool | None = None,
        active_messages: list[dict] | None = None,
        checkpoint_path: str | None = None,
        on_checkpoint_failure: Callable[[], None] | None = None,
        permission_mode: PermissionMode | str = PermissionMode.ASK,
        followups_waiting: Callable[[], bool] | None = None,
        workspace: Path | None = None,
        skill_loader: SkillLoader | None = None,
        image_profile: str = "",
        on_model_stream: Callable[[str, str], None] | None = None,
        on_tool_start: Callable[[str, object], None] | None = None,
        on_user_question: Callable[[str, list[str]], str | None] | None = None,
        continues_unfinished_task: bool = False,
        ) -> str | None:
    """ Run one task and return the model's final answer """
    # It returns None instead when queued user messages should take over.
    # That only happens after every tool in the current batch has finished.
    # Tools work in the workspace folder, or in the current folder when workspace is None.
    # With a skill_loader, the model starts with the core tools and load_skill.
    # Without one, the model gets every allowed tool from the start.
    # on_model_stream(event, text) follows each reply as the model writes it.
    # The events are "start", then "thinking" and "content" pieces, then "end".
    # The text of "end" is "kept" for a whole reply, or "discarded" when it was cancelled, cut off or failed.
    # on_tool_start(tool_name, arguments) runs just before a tool runs, after its arguments were checked.
    # on_user_question(question, options) shows the model's question and returns the user's answer.
    # It returns None when the user skips. Without it, the ask_user tool refuses.
    # continues_unfinished_task is True when the user's message stopped an earlier task halfway.
    # The model is then told to answer briefly and keep working on that task.

    permission_mode = PermissionMode(permission_mode)

    def decide(
        action: str, callback: Callable[..., bool] | None, *arguments,
        path: str = "", command: str = "",
    ) -> bool:
        if cancel_requested():
            return False
        if action == "web":
            reddit_scope.check_web_request(arguments[0])
        auto_approved = automatically_approve(
            permission_mode, action, workspace_root, path=path, command=command,
        )
        if auto_approved:
            return not cancel_requested()
        if callback is None:
            return False
        decision = callback(*arguments)
        return decision is True and not cancel_requested()

    def request_shell_approval(command: str, working_directory: str) -> bool:
        return decide("shell", on_approval, command, working_directory, command=command)

    def report_progress(message: str) -> None:
        """ Helper function for callback """
        if on_progress is not None:
            on_progress(message)

    def cancel_requested() -> bool:
        """ Helper function for task cancellation """
        if should_cancel is None:
            return False

        return should_cancel()

    def request_reply(request_messages, request_tools):
        """ Ask the model for its next reply and report the reply's start and end """
        on_delta = on_model_stream
        stop_check = should_cancel
        budget = None
        if thinking_budget_tokens is not None:
            # The budget counts every streamed piece, then passes it on to the screen
            budget = ThinkingBudget(thinking_budget_tokens, forward=on_model_stream)
            on_delta = budget.on_delta

            def stop_check() -> bool:
                # Stopping for the budget cuts the stream the same way Esc does
                return cancel_requested() or budget.exceeded

        if on_model_stream is not None:
            on_model_stream("start", "")
        reply = None
        try:
            reply = call_model(
                request_messages, model=model, allowed_tools=request_tools,
                reasoning=request_reasoning, should_cancel=stop_check, on_delta=on_delta,
            )
        except InterruptedError:
            # A stream stopped for the budget reports it like a cut-off reply.
            # When Esc came at the same moment, the loop still checks Esc first.
            if budget is not None and budget.exceeded:
                raise budget.error() from None
            raise
        finally:
            # The pieces are already on screen, so the screen needs to know whether to keep them
            if on_model_stream is not None:
                if reply is None:
                    on_model_stream("end", "discarded")
                else:
                    on_model_stream("end", "kept")
        return reply

    def request_file_approval(operation: str, path: str) -> bool:
        return decide("file", on_file_approval, operation, path)

    def request_search_approval(path: str, query: str, pattern: str) -> bool:
        return decide("file", on_search_approval, path, query, pattern)

    def request_edit_approval(path: str, diff: str) -> bool:
        return decide("edit", on_edit_approval, path, diff, path=path)

    def request_sensitive_approval(operation: str, path: str, reason: str) -> bool:
        return decide("sensitive", on_sensitive_approval, operation, path, reason)

    def request_discovery_approval(path: str, pattern: str) -> bool:
        return decide("file", on_discovery_approval, path, pattern)

    def request_web_approval(query: str) -> bool:
        return decide("web", on_web_approval, query)

    def request_pdf_fetch_approval(url: str) -> bool:
        return decide("web", on_pdf_fetch_approval, url)

    def request_render_approval(url: str) -> bool:
        return decide("web", on_render_approval, url)

    def request_fetch_approval(url: str) -> bool:
        return decide("web", on_fetch_approval, url)

    def request_user_answer(question: str, options: list[str]) -> str | None:
        # A cancelled task doesn't open the question, and an answer given after Esc is dropped
        if cancel_requested():
            return None
        answer = on_user_question(question, options)
        if cancel_requested():
            return None
        return answer

    if max_turns < 1:
        raise ValueError ("max_turns must be at least 1")

    # Tool selection for a task
    registered_tools = set(TOOL_REGISTRY)
    # Fixed copy for a run. Opt-in tools are offered only when allowed_tools names them.
    if allowed_tools is None:
        permitted_tools = frozenset(registered_tools - OPT_IN_TOOLS)
    else:
        permitted_tools = frozenset(allowed_tools)

    unknown_tools = permitted_tools - registered_tools
    if unknown_tools:
        raise ValueError(f"Unknown allowed tools: {', '.join(sorted(unknown_tools))}")

    # Without a skill loader, skills aren't in use, so the model doesn't get load_skill
    if skill_loader is None:
        offered_tools = set()
        for name in permitted_tools:
            if "skill_loader" not in get_tool_runtime(name):
                offered_tools.add(name)
        permitted_tools = frozenset(offered_tools)

    def current_tools() -> frozenset[str]:
        """ Return the tools the model may use right now """
        if skill_loader is None:
            return permitted_tools
        # A skill can't add a tool that the allowed tool list leaves out
        return permitted_tools & frozenset(skill_loader.active_tools())
    
    user_message = {"role": "user", "content": task}

    if attachments is not None:
        if not isinstance(attachments, list):
            raise ValueError("Attachments must be a list!")

        if attachments:
            # Keep submitted attachments separate from the editable draft
            user_message["attachments"] = deepcopy(attachments)

    # Tools get the workspace folder passed to them, so they don't rely on the current folder
    if workspace is None:
        workspace_root = Path.cwd().resolve()
    else:
        workspace_root = Path(workspace).resolve()

    if conversation_history is None:
        conversation_history = []

    if active_messages is conversation_history:
        raise ValueError("Active context must be separate from the full transcript!")
    if active_messages is None:
        active_messages = deepcopy(conversation_history)
    if not isinstance(active_messages, list):
        raise ValueError("Active context must be a list!")
    if bool(active_messages) != bool(conversation_history):
        raise ValueError("Active context and full transcript must both be empty or nonempty!")

    checkpoint_error: str | None = None

    def write_checkpoint() -> None:
        nonlocal checkpoint_error
        if checkpoint_path is None or checkpoint_error is not None:
            return

        try:
            save_recovery_checkpoint(
                checkpoint_path,
                conversation_history,
                active_messages=active_messages,
                workspace=workspace_root,
            )
        except CheckpointError as error:
            # Stop this task after the first save failure
            if on_checkpoint_failure is not None:
                on_checkpoint_failure()
            checkpoint_error = (
                f"Stopped: {error}. No further tools will run in this task. "
                "Completed actions were not undone."
            )

    def append_message(message: dict) -> None:
        # Update both views before saving their recovery copies
        conversation_history.append(deepcopy(message))
        active_messages.append(deepcopy(message))
        write_checkpoint()

    # Use supplied instructions for fresh and resumed sessions
    if system_prompt:
        system_message = {
            "role": "system",
            "content": system_prompt
        }
        for history in (conversation_history, active_messages):
            if history and history[0].get("role") == "system":
                history[0] = deepcopy(system_message)
            else:
                history.insert(0, deepcopy(system_message))

    append_message(user_message)
    # Stops model contact if submitted prompt wasn't able to be saved
    if checkpoint_error is not None:
        return checkpoint_error

    # Queued user messages can name several boards for the same task
    current_prompts = []
    for message in reversed(conversation_history):
        if message.get("role") != "user":
            break
        current_prompts.append(message["content"])
    reddit_scope = RedditLookupScope(current_prompts)

    def run_explorer(question: str) -> str:
        """ Answer a question with a separate task that can only read """
        # The helper starts with an empty history, so its reads never fill this task's context.
        # It uses this task's model, permission mode and approvals, and Esc stops it too.
        explorer_history: list[dict] = []

        def report_explorer_progress(message: str) -> None:
            report_progress(f"Explorer: {message}")

        report = run_agent(
            question,
            max_turns=EXPLORE_MAX_TURNS,
            system_prompt=load_explore_prompt(),
            model=model,
            conversation_history=explorer_history,
            on_progress=report_explorer_progress,
            should_cancel=should_cancel,
            on_file_approval=on_file_approval,
            allowed_tools=set(EXPLORE_TOOLS),
            on_search_approval=on_search_approval,
            on_sensitive_approval=on_sensitive_approval,
            on_discovery_approval=on_discovery_approval,
            reasoning=reasoning,
            permission_mode=permission_mode,
            workspace=workspace_root,
        )
        # A finished helper ends with its own reply. Anything else means it stopped early,
        # for example at its turn limit, and the text is the reason rather than a report.
        last_message = explorer_history[-1]
        finished = last_message.get("role") == "assistant" and not last_message.get("tool_calls")
        if not finished:
            raise ValueError(f"The explorer stopped before its report. {report}")
        return report

    # Each tool gets only the values from this list that it asks for in the tool list (registry.py)
    tool_context = ToolContext(
        workspace_root=workspace_root,
        active_model=model,
        full_access=permission_mode == PermissionMode.FULL,
        require_write_approval=permission_mode == PermissionMode.READ_ONLY,
        should_cancel=cancel_requested,
        report_progress=report_progress,
        shell_approval=request_shell_approval,
        file_approval=request_file_approval,
        sensitive_approval=request_sensitive_approval,
        edit_approval=request_edit_approval,
        search_approval=request_search_approval,
        discovery_approval=request_discovery_approval,
        web_approval=request_web_approval,
        fetch_approval=request_fetch_approval,
        render_approval=request_render_approval,
        pdf_fetch_approval=request_pdf_fetch_approval,
        reddit_scope=reddit_scope,
        skill_loader=skill_loader,
        image_profile=image_profile,
        run_explorer=run_explorer,
        answer_question=request_user_answer if on_user_question is not None else None,
        # current_prompts is newest first, so reverse it to keep the order the user wrote in
        user_request="\n\n".join(reversed(current_prompts)),
    )

    if skill_loader is not None:
        # A skill loaded earlier in this conversation stays loaded in later tasks
        for skill_name in previously_loaded_skills(active_messages):
            if skill_name in skill_loader.skills:
                skill_loader.activate(skill_name)

    # The most thinking tokens one reply may use before it's stopped, or None for no limit
    thinking_budget_tokens = get_model_profile(model)["thinking_budget_tokens"]
    # How many of the newest replies keep their thinking in each request, or None to send all of it
    recent_thinking_turns = get_model_profile(model)["recent_thinking_turns"]

    # The turn of this task's latest summary, or None before the first one.
    # Clearing old tool results doesn't count as a summary.
    last_summary_turn = None
    recovery_attempts = 0
    recovery_pending = False
    # True while the careful retry is on: thinking off, earlier thinking left out, extra guidance
    careful_recovery = False
    # True when the careful retry stays on until the task ends, after a second cut-off
    careful_until_task_ends = False
    request_reasoning = reasoning
    # The thinking level for the turns after a successful retry
    reasoning_after_retry = reasoning
    recent_outcomes: deque[str] = deque(maxlen=PROGRESS_AFTER_TOOL_CALLS)
    first_edit_turn = None
    # The note about the unfinished task stays until the model's first reply
    followup_unanswered = continues_unfinished_task

    for turn in range(1, max_turns + 1):
        report_progress(f"This is model turn: {turn}/{max_turns}")

        # Check for cancellation request
        if cancel_requested():
            return "Task cancelled."

        if followups_waiting is not None and followups_waiting():
            return None

        try:
            progress_due = len(recent_outcomes) == PROGRESS_AFTER_TOOL_CALLS
            context = active_messages
            if recent_thinking_turns is not None:
                context = trim_old_thinking(context, recent_thinking_turns)
            if careful_recovery:
                context = qwen_recovery_context(context)
            request_messages = build_turn_budget_request(
                context, turn, max_turns, progress_due=progress_due,
                first_edit_done=first_edit_turn == turn - 1,
                answer_then_continue=followup_unanswered,
            )
            # If the model loaded a skill in its last turn, the skill's tools appear from now on
            request_tools = current_tools()
            request_schemas = get_tool_schemas(request_tools)
            final_recovery_turn = careful_recovery and turn == max_turns
            if final_recovery_turn:
                request_tools = set()
                request_schemas = []
                # Count the notice without replacing the user task protected by compaction
                request_messages.append({"role": "system", "content": RECOVERY_FINAL_GUIDANCE})
            elif recovery_pending:
                request_messages = build_recovery_request(request_messages)
            elif careful_recovery:
                request_messages = build_recovery_request(request_messages, guidance=RECOVERY_STEP_GUIDANCE)
            # Every previous tool batch is complete before reaching this boundary
            # It returns "cleared", "summarized" or None when nothing changed
            summary_allowed = True
            if last_summary_turn is not None:
                summary_allowed = turn - last_summary_turn >= MIN_TURNS_BETWEEN_SUMMARIES
            room_made = compact_before_request(
                request_messages, request_schemas, model=model, reasoning=request_reasoning,
                summary_allowed=summary_allowed,
                should_cancel=cancel_requested, on_progress=report_progress,
            )
            if room_made == "summarized":
                last_summary_turn = turn
            compacted = room_made is not None
            if compacted and request_messages is not active_messages:
                # Save the smaller context without temporary recovery or turn-budget instructions
                retained_messages = deepcopy(request_messages)
                if active_messages and active_messages[0].get("role") == "system":
                    retained_messages[0] = deepcopy(active_messages[0])
                elif retained_messages[0].get("role") == "system":
                    retained_messages.pop(0)
                if final_recovery_turn:
                    retained_messages.pop()
                # Temporary reminders are near the end of the request, so remove them before saving
                remove_runtime_notes(retained_messages)
                active_messages[:] = retained_messages
            # Compaction's own checkpoint
            if compacted:
                write_checkpoint()
                if checkpoint_error is not None:
                    return checkpoint_error
            if cancel_requested():
                return "Task cancelled."
            if followups_waiting is not None and followups_waiting():
                return None
            if final_recovery_turn:
                # Qwen treats a trailing user-role message as a request to answer the tool results
                request_messages[-1] = {"role": "user", "content": RECOVERY_FINAL_GUIDANCE}
            reply = request_reply(request_messages, request_tools)
        except InterruptedError:
            return "Task cancelled."
        except ModelOutputTruncatedError as error:
            if cancel_requested():
                return "Task cancelled."
            if recovery_attempts >= MAX_OUTPUT_RECOVERY_ATTEMPTS:
                return (
                    str(error) + " Automatic output recovery was already used for this task; "
                    "no further retry was sent."
                )
            if turn >= max_turns:
                return (
                    str(error) + " No recovery request was sent because "
                    "the task's turn limit was reached."
                )

            recovery_attempts += 1
            recovery_pending = True
            retry_notice = "The retry uses the next model turn."
            # Some models, such as Qwen, need a stricter retry to fit within the output limit
            careful_recovery = get_model_profile(model)["careful_output_recovery"]
            # The first cut-off turns thinking off for the retry only. Thinking helps Qwen a lot,
            # so later turns get it back at a lighter level. A second cut-off keeps it off until the task ends.
            careful_until_task_ends = careful_recovery and recovery_attempts >= MAX_OUTPUT_RECOVERY_ATTEMPTS
            if careful_recovery and reasoning is None:
                request_reasoning = False
                # Only a level such as "medium" can step down. A default of true or false stays as it is.
                default_level = get_model_profile(model)["default_reasoning"]
                if careful_until_task_ends:
                    retry_notice += " Turning off model thinking for the rest of this task."
                elif isinstance(default_level, str):
                    reasoning_after_retry = REDUCED_REASONING
                    retry_notice += (
                        f" Thinking is off for this retry, then set to {REDUCED_REASONING} for the rest of this task."
                    )
                else:
                    retry_notice += " Thinking is off for this retry only."
            reason = "Output limit reached."
            if isinstance(error, ThinkingBudgetExceededError):
                reason = f"Thinking passed its budget of {thinking_budget_tokens:,} tokens, so the reply was stopped."
            report_progress(
                reason + " Retrying with guidance for a smaller, complete response. " + retry_notice
            )
            continue
        # For token limits and failed compaction
        except ModelResponseError as error:
            if cancel_requested():
                return "Task cancelled."
            return str(error)

        # Check for cancellation request
        if cancel_requested():
            return "Task cancelled."

        # Don't save tool requests that will not be executed
        if reply.tool_calls and turn == max_turns:
            break

        if recovery_pending:
            report_progress("Output-limit recovery returned a complete response.")
            recovery_pending = False
            if not careful_until_task_ends:
                # The retry worked, so the next turn thinks again and sees the full context
                careful_recovery = False
                request_reasoning = reasoning_after_retry

        # Preserve agent's tool requests before adding to result
        append_message(reply.model_dump(exclude_none=True))
        followup_unanswered = False

        # If no tool requests -> task finished (+ save failure)
        if not reply.tool_calls:
            if checkpoint_error is not None:
                return checkpoint_error
            return reply.content or ""

        # Show explanations regarding the requested tools
        if reply.content and reply.content.strip():
            report_progress(f"Agent: {reply.content}")
            recent_outcomes.clear()

        image_cleanup_error = None
        for tool_call in reply.tool_calls:
            # Translate requests into function calls
            tool_name = tool_call.function.name
            display_name = tool_name if tool_name in registered_tools else "unknown tool"
            if len(recent_outcomes) == PROGRESS_AFTER_TOOL_CALLS:
                summary = ", ".join(recent_outcomes)
                report_progress(f"Progress: {summary}. Next request: {display_name}.")
                recent_outcomes.clear()
            arguments = None
            # Files and web pages can contain words like "error".
            # A separate status field shows whether the tool itself worked.
            uses_structured_result = has_structured_result(tool_name)
            file_result = None

            if checkpoint_error is not None or image_cleanup_error is not None or cancel_requested():
                if checkpoint_error is not None:
                    result = "Tool skipped: recovery checkpoint failed before execution."
                elif image_cleanup_error is not None:
                    result = "Tool skipped: local image cleanup needs attention."
                else:
                    result = "Tool skipped: task cancelled before execution."

                if uses_structured_result:
                    file_result = {
                        "status": "skipped",
                        "message": result,
                    }
            else:
                try:
                    if tool_name not in permitted_tools:
                        raise PermissionError(f"Tool is not allowed for this run: {tool_name}")
                    if tool_name not in current_tools():
                        # The tool exists but isn't loaded yet. Tell the model which skill turns it on.
                        skill_name = skill_loader.skill_for_tool(tool_name)
                        if skill_name is None:
                            raise PermissionError(f"Tool {tool_name} isn't available in this conversation")
                        raise PermissionError(
                            f"Tool {tool_name} isn't loaded. Call load_skill with name {skill_name!r} first."
                        )

                    report_progress(f"Running tool: {tool_name}")
                    arguments = json.loads(tool_call.function.arguments)
                    tool_function = get_tool_function(tool_name)
                    # Stop arguments that don't match the tool's description
                    checked_arguments = check_tool_arguments(tool_name, arguments)
                    if on_tool_start is not None:
                        on_tool_start(tool_name, arguments)
                    # Add the workspace, approval functions and other values this tool needs
                    call_arguments = build_tool_arguments(checked_arguments, get_tool_runtime(tool_name), tool_context)
                    result = tool_function(**call_arguments)

                except (ValueError, KeyError, TypeError, OSError, ShellSandboxError) as error:
                    if isinstance(error, ImageCleanupError):
                        image_cleanup_error = str(error)
                    # Report failed tool execution so model can respond
                    result = f"Tool error: {type(error).__name__}: {error}"
                    if uses_structured_result:
                        file_result = {
                            "status": "error",
                            "error_type": type(error).__name__,
                            "message": str(error)
                        }

                else:
                    # File operation marked as successful
                    if uses_structured_result:
                        file_result = {
                            "status": "success",
                            "content": result
                        }

            model_content = result
            if file_result is not None:
                model_content = json.dumps(
                    {"tool": tool_name, **file_result},
                    ensure_ascii=False
                )

            if (first_edit_turn is None and tool_name in ("edit_file", "write_file")
                    and file_result is not None and file_result["status"] == "success"):
                first_edit_turn = turn

            # Record results
            append_message(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": model_content
                }
            )

            if on_tool_status is not None and file_result is not None:
                on_tool_status(tool_name, file_result["status"])
            if on_progress is not None:
                recent_outcomes.append(describe_tool_outcome(display_name, arguments, file_result))
            
            if on_tool_result is not None:
                on_tool_result(tool_name, result)

        if image_cleanup_error is not None:
            return "Stopped: " + image_cleanup_error

        if checkpoint_error is not None:
            return checkpoint_error

        if cancel_requested():
            return "Task cancelled."
        # A pending correction can take over before another model turn or compaction
        if followups_waiting is not None and followups_waiting():
            return None

    return (
          f"Stopped after {max_turns} model turns: the model still requested tools. "
          "Tool requests from the final response were not executed. Earlier completed work "
          "is preserved; continue with the remaining deliverable rather than restarting the analysis."
      )
