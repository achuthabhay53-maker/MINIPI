"""Terminal UI pieces: line editor (history, completion, multi-line, status bar)
and a streaming view (spinner while waiting, live Markdown while tokens arrive)."""
import sys
from pathlib import Path
from typing import Callable

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown

HISTORY_FILE = Path.home() / ".minipi" / "history"


class StreamView:
    """Owns the one Rich 'live' region at a time: a spinner OR streaming Markdown.

    Rich allows a single live display, so every method stops the other first.
    """

    def __init__(self, out: Console):
        self.out = out
        self._status = None
        self._live: Live | None = None
        self._buf = ""
        self.streamed = False  # text of the current message was already shown live

    def thinking(self):
        """Show a spinner while waiting on the model."""
        if self._status is None and self._live is None:
            self._status = self.out.status("[dim]thinking...[/]", spinner="dots")
            self._status.start()

    def _stop_status(self):
        if self._status is not None:
            self._status.stop()
            self._status = None

    def token(self, text: str):
        """Append streamed text; the whole message is re-rendered as Markdown."""
        self._stop_status()
        if self._live is None:
            self._buf = ""
            self._live = Live(Markdown(""), console=self.out, refresh_per_second=8,
                              vertical_overflow="visible")
            self._live.start()
        self._buf += text
        self._live.update(Markdown(self._buf))
        self.streamed = True

    def end_message(self):
        """Finish the live Markdown block (its final render stays on screen)."""
        if self._live is not None:
            self._live.stop()
            self._live = None
            self._buf = ""

    def print(self, *args, **kwargs):
        self._stop_status()
        self.end_message()
        self.out.print(*args, **kwargs)

    def close(self):
        self._stop_status()
        self.end_message()


class SlashCompleter:
    """Tab/auto-complete for /commands, with the help text shown beside each."""

    def __init__(self, get_commands: Callable[[], dict[str, str]]):
        self.get_commands = get_commands

    def get_completions(self, document, complete_event):
        from prompt_toolkit.completion import Completion
        text = document.text_before_cursor
        if not text.startswith("/") or " " in text:
            return
        for name, help_ in sorted(self.get_commands().items()):
            if f"/{name}".startswith(text):
                yield Completion(f"/{name}", start_position=-len(text), display_meta=help_)

    async def get_completions_async(self, document, complete_event):
        for c in self.get_completions(document, complete_event):
            yield c


def make_reader(get_commands: Callable[[], dict[str, str]],
                toolbar: Callable[[], str], plain: bool = False) -> Callable[[], str]:
    """Return read_line(). Uses prompt_toolkit in a real terminal, plain input() otherwise.

    Enter sends. Alt+Enter, Esc then Enter, or Ctrl+J inserts a newline.
    Up/Down browse history (persisted across runs); Tab completes /commands.
    """
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return lambda: input("minipi> " if plain else "> ")

    from prompt_toolkit import PromptSession
    from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
    from prompt_toolkit.completion import Completer
    from prompt_toolkit.history import FileHistory
    from prompt_toolkit.key_binding import KeyBindings

    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    kb = KeyBindings()

    @kb.add("enter")
    def _submit(event):
        event.current_buffer.validate_and_handle()

    @kb.add("escape", "enter")
    @kb.add("c-j")
    def _newline(event):
        event.current_buffer.insert_text("\n")

    class _Completer(SlashCompleter, Completer):
        pass

    if plain:
        # Like a normal shell prompt: up-arrow history and Tab completion only.
        # No colors, no pop-up while typing, no suggestions, no status bar.
        plain_session = PromptSession(
            history=FileHistory(str(HISTORY_FILE)),
            completer=_Completer(get_commands),
            complete_while_typing=False,
        )
        return lambda: plain_session.prompt("minipi> ")

    session = PromptSession(
        history=FileHistory(str(HISTORY_FILE)),
        auto_suggest=AutoSuggestFromHistory(),
        completer=_Completer(get_commands),
        complete_while_typing=True,
        multiline=True,
        key_bindings=kb,
        bottom_toolbar=toolbar,
        prompt_continuation=lambda width, line_number, wrap_count: ". ".rjust(width),
    )

    def read_line() -> str:
        return session.prompt([("bold fg:ansimagenta", "> ")])

    return read_line
