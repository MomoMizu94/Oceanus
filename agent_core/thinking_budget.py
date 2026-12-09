""" Stop a reply whose thinking runs past a set number of tokens """

# A thinking model can sometimes think in circles until it reaches the output limit.
# That can take minutes, and the whole reply is thrown away at the end.
# With a budget, Oceanus stops the reply as soon as its thinking passes the budget.
# The loop then retries the turn the same way as after a cut-off reply.
from agent_core.model_client import ModelOutputTruncatedError


class ThinkingBudgetExceededError(ModelOutputTruncatedError):
    """ A reply's thinking passed its budget, so Oceanus stopped the reply """


class ThinkingBudget:
    """ Count a reply's thinking as it arrives and say when it passes the budget """

    # Ollama sends one token in each streamed piece, so counting pieces counts tokens.
    # The thinking block on screen counts the same way.

    def __init__(self, limit: int, forward=None) -> None:
        self.limit = limit
        # forward(kind, text) gets every piece too, such as the screen that shows the reply
        self.forward = forward
        self.thinking_tokens = 0
        self.exceeded = False

    def on_delta(self, kind: str, text: str) -> None:
        """ Count one streamed piece and pass it on """
        if kind == "thinking":
            self.thinking_tokens += 1
            if self.thinking_tokens > self.limit:
                self.exceeded = True
        if self.forward is not None:
            self.forward(kind, text)

    def error(self) -> ThinkingBudgetExceededError:
        """ Return the error that reports the stopped reply """
        return ThinkingBudgetExceededError(
            f"Stopped: the model thought for more than {self.limit:,} tokens without answering. "
            "The unfinished reply was discarded; no tools from it were executed. "
            "Earlier tool actions, if any, were not undone. "
            "The budget is thinking_budget_tokens in the model's profile."
        )
