""" Show the model's reply while it's being written """

# The model's thinking goes in a folded block with a live token count.
# The answer text shows below it as it arrives.
# When the reply ends, the text preview is removed. The usual message
# for the reply is then written in its place, so finished replies look the same as before.
import asyncio
from threading import Lock

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Collapsible, Markdown, Static
from textual.widgets.markdown import MarkdownStream

from agent_core.conversation_links import conversation_markdown_parser


class PieceBuffer:
    """ Pieces of a reply that the task's thread hands over to the screen """

    # The task runs in its own thread, and only the screen's thread may change widgets.
    # The task drops each piece here, and a timer on the screen collects them about ten times a second.
    def __init__(self) -> None:
        self._lock = Lock()
        self._pieces: list[tuple[str, str]] = []

    def add(self, kind: str, text: str) -> None:
        """ Keep one piece until the screen collects it """
        with self._lock:
            self._pieces.append((kind, text))

    def take(self) -> list[tuple[str, str]]:
        """ Return every waiting piece and empty the buffer """
        with self._lock:
            pieces = self._pieces
            self._pieces = []
        return pieces


def tokens_label(count: int) -> str:
    """ Return "1 token" or "N tokens" """
    if count == 1:
        return "1 token"
    return f"{count:,} tokens"


class ThinkingBlock(Collapsible):
    """ The model's thinking, folded under a short title """

    DEFAULT_CSS = """
    ThinkingBlock {
        background: transparent;
        border: none;
        padding: 0;
    }
    ThinkingBlock > Contents { padding: 0 0 0 2; }
    ThinkingBlock CollapsibleTitle { color: $text-muted; }
    ThinkingBlock CollapsibleTitle:focus { color: $text-accent; }
    ThinkingBlock .thinking-text { color: $foreground-muted; }
    """

    def __init__(self, text: str = "", *, expanded: bool = False, live: bool = True) -> None:
        self.text = text
        # Ollama sends about one token per piece, so counting pieces gives the token count
        self.tokens = 0
        self.live = live
        self.body = Static("", classes="thinking-text", markup=False)
        super().__init__(self.body, title=self.current_title(), collapsed=not expanded)
        if expanded:
            self.body.update(self.text)

    def current_title(self) -> str:
        """ Return the title for the block's current state """
        if self.live:
            return f"Thinking… {tokens_label(self.tokens)}"
        if self.tokens == 0:
            # A thinking block restored from a saved conversation has no count
            return "Thought"
        return f"Thought · {tokens_label(self.tokens)}"

    def add(self, text: str) -> None:
        """ Add one piece of thinking and count it """
        self.text += text
        self.tokens += 1
        self.title = self.current_title()
        # Long thinking is only drawn while the block is open, which keeps the screen quick
        if not self.collapsed:
            self.body.update(self.text)

    def finish(self, completed: bool) -> None:
        """ Show that the model stopped thinking """
        # Thinking ends when the answer starts, so a later cancel doesn't change this title
        if not self.live:
            return
        self.live = False
        if completed:
            self.title = self.current_title()
        else:
            self.title = f"Thinking stopped · {tokens_label(self.tokens)}"

    def watch_collapsed(self, collapsed: bool) -> None:
        # Opening the block draws the thinking written so far
        if not collapsed:
            self.body.update(self.text)


class StreamedReply(Vertical):
    """ One model reply on screen: the thinking block and a live preview of the answer """

    DEFAULT_CSS = """
    StreamedReply {
        height: auto;
        margin: 1 0 0 0;
        padding: 0 1;
    }
    StreamedReply Markdown.answer-preview { padding: 0 0 0 2; }
    /* Bold text looks the same as in a finished message */
    StreamedReply Markdown MarkdownBlock > .strong {
        color: $text-accent;
        text-style: bold;
    }
    """

    def __init__(self, *, expand_thinking: bool = False, saved_thinking: str = "") -> None:
        super().__init__()
        self.expand_thinking = expand_thinking
        self.thinking: ThinkingBlock | None = None
        self.answer: Markdown | None = None
        # Adds text to the preview in order, joining pieces when the screen is busy
        self.answer_stream: MarkdownStream | None = None
        # Adding pieces and finishing take turns, so neither starts while the other is halfway done
        self.update_lock = asyncio.Lock()
        # A restored conversation shows its saved thinking as a finished block
        if saved_thinking:
            self.thinking = ThinkingBlock(saved_thinking, expanded=expand_thinking, live=False)

    def compose(self) -> ComposeResult:
        if self.thinking is not None:
            yield self.thinking

    async def add_pieces(self, pieces: list[tuple[str, str]]) -> None:
        """ Show the pieces collected since the last update """
        async with self.update_lock:
            new_text = ""
            for kind, text in pieces:
                if kind == "thinking":
                    await self.add_thinking(text)
                elif kind == "content":
                    new_text += text
            if not new_text:
                return
            # The answer has started, so the thinking is complete
            if self.thinking is not None:
                self.thinking.finish(True)
            if self.answer is None:
                self.answer = Markdown("", classes="answer-preview",
                                       parser_factory=conversation_markdown_parser, open_links=False)
                # Wait until the preview is on screen.
                # Text added before that would be wiped when the widget finishes mounting.
                await self.mount(self.answer)
                self.answer_stream = Markdown.get_stream(self.answer)
            await self.answer_stream.write(new_text)

    async def add_thinking(self, text: str) -> None:
        """ Add a piece of thinking, making the block when the first piece arrives """
        if self.thinking is None:
            self.thinking = ThinkingBlock(expanded=self.expand_thinking)
            # Thinking stays above the answer, even if the answer started first
            if self.answer is None:
                await self.mount(self.thinking)
            else:
                await self.mount(self.thinking, before=self.answer)
        self.thinking.add(text)

    async def finish(self, kept: bool) -> None:
        """ Remove the answer preview and keep only the thinking block """
        # A kept answer is written again as a normal message right after this.
        # A discarded answer was cancelled, cut off or failed, and an error message explains why.
        async with self.update_lock:
            if self.answer_stream is not None:
                await self.answer_stream.stop()
                self.answer_stream = None
            if self.answer is not None:
                await self.answer.remove()
                self.answer = None
            if self.thinking is None:
                await self.remove()
                return
            # This only changes the title when the reply ended while the model was still thinking
            self.thinking.finish(kept)
