""" The ask_user tool, which lets the model ask the user a question and wait for the answer """
from collections.abc import Callable


def ask_user(
        question: str, options: list[str] = [], *,
        answer_question: Callable[[str, list[str]], str | None] | None = None,
) -> str:
    """ Ask the user one question and return their answer """
    # answer_question shows the question, waits, and returns the answer.
    # It returns None when the user skips the question.
    # Without it, nobody can answer, for example in a run started without a terminal.
    if answer_question is None:
        raise ValueError(
            "Nobody can answer questions in this run. Go on with your best assumption, "
            "and name it in your final answer."
        )
    # The default list is never changed, because a copy is passed on
    suggested = list(options)
    answer = answer_question(question, suggested)
    if answer is None or not answer.strip():
        return (
            "The user skipped the question. Go on with your best assumption, "
            "and name it in your final answer."
        )
    return f"The user answered: {answer.strip()}"
