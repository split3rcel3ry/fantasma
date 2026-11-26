"""Render model replies while leaving transcript contents as Markdown text."""
import re
import sys


class MarkdownMessage(str):
    """A reply whose terminal representation should render Markdown."""


class TerminalBanner(str):
    """Compact startup card, plain text outside a terminal."""


class Notice(str):
    """A session notice with a semantic level: info, success, warning or error.

    Plain-text consumers see an ordinary string; the full-screen console uses
    the level to pick a terminal-palette color.
    """
    level = 'info'

    def __new__(cls, text, level='info'):
        value = super().__new__(cls, text)
        value.level = level
        return value


class ThoughtMessage(str):
    """Model reasoning for one step; the console shows a one-line summary unless details are on."""
    seconds = 0.0

    def __new__(cls, text, seconds=0.0):
        value = super().__new__(cls, text)
        value.seconds = seconds
        return value


class StepText(MarkdownMessage):
    """What the model said between tool calls (not its final answer)."""


def warning(text):
    return Notice(text, 'warning')


def error(text):
    return Notice(text, 'error')


def success(text):
    return Notice(text, 'success')


def terminal_write(text):
    # Strip terminal control sequences from content before rendering it.
    clean = re.sub(r'\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))', '', str(text))
    clean = ''.join(c for c in clean if c.isprintable() or c in '\n\t')
    if isinstance(text, TerminalBanner) and sys.stdout.isatty():
        from rich.console import Console
        from rich.panel import Panel
        from rich.text import Text
        Console(file=sys.stdout).print(Panel(Text(clean), title="👻 Fantasma",
            subtitle="Security research workspace", border_style="cyan", padding=(1, 2)))
    elif isinstance(text, MarkdownMessage) and sys.stdout.isatty():
        from rich.console import Console
        from rich.markdown import Markdown
        Console(file=sys.stdout).print(Markdown(clean))
    elif isinstance(text, Notice) and text.level != 'info' and sys.stdout.isatty():
        from rich.console import Console
        from rich.text import Text
        Console(file=sys.stdout).print(Text(clean, style=NOTICE_STYLES[text.level]))
    else:
        print(clean)


# Named ANSI colors only, so the user's terminal theme decides the actual shade.
NOTICE_STYLES = {'info': '', 'muted': 'dim', 'success': 'green', 'warning': 'yellow', 'error': 'bold red'}
