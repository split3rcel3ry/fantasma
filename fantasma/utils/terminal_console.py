"""Full-screen interactive workspace. All actions go through session.handle.

The transcript narrates each run: the model's reasoning ("Thought for 8s"), what
it says between tool calls, and one block per tool call with a result summary.
Ctrl+O expands every block in place; Ctrl+G opens a tabbed inspector for the
assembled model context, prompt, memory and the full call log.
"""
from __future__ import annotations

import asyncio
import io
import logging
import re
import sys

from prompt_toolkit import Application
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import ANSI, to_formatted_text
from prompt_toolkit.formatted_text.utils import split_lines
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import ConditionalContainer, Float, FloatContainer, HSplit, Layout, VSplit, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.menus import CompletionsMenu
from prompt_toolkit.lexers import Lexer
from prompt_toolkit.styles import Style
from prompt_toolkit.widgets import Frame, TextArea
from rich.console import Console
from rich.markdown import Markdown
from rich.text import Text

from fantasma.utils.terminal_activity import duration
from fantasma.utils.terminal_markdown import (MarkdownMessage, NOTICE_STYLES, Notice, StepText, TerminalBanner,
                                              ThoughtMessage)

# Transcript styles use named ANSI colors only, so the terminal theme picks the shade.
KIND_STYLES = {'user': 'bold cyan', 'tool': 'dim', 'tool_ok': 'dim', 'tool_fail': 'red', **NOTICE_STYLES}
CALL_STYLES = {'running': 'cyan', 'done': 'green', 'failed': 'red', 'interrupted': 'yellow'}
# Entries that belong to one agent step render without blank lines between them.
STEP_KINDS = ('step', 'call', 'tool', 'tool_ok', 'tool_fail')
TABS = (('overview', 'Overview'), ('calls', 'Calls'), ('messages', 'Messages'), ('reasoning', 'Reasoning'),
        ('prompt', 'Prompt'), ('tools', 'Tool schemas'), ('memory', 'Memory'), ('plan', 'Plan'), ('goal', 'Goal'))
TAB_NAMES = tuple(name for name, _ in TABS)


class RenderedLexer(Lexer):
    def __init__(self):
        self.lines = []

    def lex_document(self, document):
        lines = self.lines
        return lambda number: lines[number] if number < len(lines) else []


class CommandCompleter(Completer):
    """Slash commands with descriptions, then their subcommands or views."""

    def __init__(self):
        from fantasma.agents.interactive import COMMANDS, CONTEXT_VIEWS
        self.commands = COMMANDS
        self.arguments = {'/context': CONTEXT_VIEWS, '/peek': ('on', 'off')}

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        if not text.startswith('/') or '\n' in text:
            return
        if ' ' not in text:
            seen = set()
            for name, args, about in self.commands:
                head = name.split()[0]
                if head.startswith(text) and head not in seen:
                    seen.add(head)
                    sub = [c for c in self.commands if c[0].startswith(head + ' ')]
                    takes = bool(args and not args.startswith('[')) or bool(sub)
                    meta = about if not sub else about + ' · ' + '|'.join(c[0].split()[1] for c in sub)
                    yield Completion(head + (' ' if takes else ''), start_position=-len(text),
                                     display=head + (' ' + args if args else ''), display_meta=meta)
            return
        head, _, partial = text.partition(' ')
        if ' ' in partial:
            return
        for name, args, about in self.commands:
            word = name.split(' ', 1)[1] if name.startswith(head + ' ') else None
            if word and word.startswith(partial):
                yield Completion(word + (' ' if args else ''), start_position=-len(partial),
                                 display=word + (' ' + args if args else ''), display_meta=about)
        for word in self.arguments.get(head, ()):
            if word.startswith(partial):
                yield Completion(word, start_position=-len(partial))


class TerminalConsole:
    def __init__(self, session, *, input=None, output=None):
        self.session = session
        self.is_macos = sys.platform == "darwin"
        self.queue = asyncio.Queue()
        self.entries = []          # (payload, kind); a call's payload is its live activity dict
        self.revision = 0
        self.rendered_key = None
        self.follow = True
        self.show_details = False
        self.last_tab = 'overview'
        self.lexer = RenderedLexer()
        self.transcript = TextArea(read_only=True, scrollbar=True, wrap_lines=True,
                                   height=self.transcript_height, lexer=self.lexer, focusable=False)
        self.details = TextArea(read_only=True, scrollbar=True, wrap_lines=True, focusable=True)
        self.composer = TextArea(height=self.composer_height, multiline=True, wrap_lines=True,
            prompt=[('class:prompt', 'you › ')], completer=CommandCompleter(),
            complete_while_typing=Condition(lambda: self.composer.text.startswith('/')))
        self.detail_key = None
        session.activity.on_event = self.on_activity
        session.transcript_items = self.export_items
        keys = KeyBindings()
        composing = Condition(lambda: self.app.layout.has_focus(self.composer))
        inspecting = Condition(lambda: self.app.layout.has_focus(self.details))

        @keys.add('enter', filter=composing)
        def send(event):
            buffer = event.current_buffer
            state = buffer.complete_state
            if state and state.current_completion:
                # Accept the highlighted command; send it unless it still needs arguments.
                buffer.apply_completion(state.current_completion)
                if buffer.text.endswith(' '):
                    return
            elif state:
                buffer.complete_state = None
            self.submit()

        @keys.add('up', filter=composing)
        def history_back(event):
            # Recall sent messages from the first line; otherwise move within the draft.
            event.current_buffer.auto_up()

        @keys.add('down', filter=composing)
        def history_forward(event):
            event.current_buffer.auto_down()

        @keys.add('escape', 'enter', filter=composing)
        @keys.add('c-j', filter=composing)
        def newline(event):
            event.current_buffer.insert_text('\n')

        @keys.add('c-x', filter=composing)
        def replace(event):
            self.submit(interrupt=True)

        @keys.add('c-c')
        def stop(event):
            self.enqueue('/stop')

        @keys.add('c-d', filter=composing)
        def quit_session(event):
            # A nonempty draft is never silently discarded by Ctrl+D.
            if not self.composer.text:
                self.enqueue('/quit')

        @keys.add('tab', filter=composing)
        def complete(event):
            if self.composer.text.startswith('/'):
                event.current_buffer.start_completion(select_first=False)

        @keys.add('f2')
        @keys.add('c-o')
        def toggle_details(event):
            self.show_details = not self.show_details
            self.revision += 1

        @keys.add('f3')
        @keys.add('c-g')
        def toggle_inspector(event):
            if session.activity.expanded:
                self.close_inspector()
            else:
                self.open_inspector()

        @keys.add('escape', filter=inspecting)
        def close(event):
            self.close_inspector()

        @keys.add('escape', filter=composing)
        def dismiss(event):
            if event.current_buffer.complete_state:
                event.current_buffer.cancel_completion()
            elif session.activity.expanded:
                self.close_inspector()

        @keys.add('left', filter=inspecting)
        @keys.add('s-tab', filter=inspecting)
        @keys.add('f5')
        def previous_tab(event):
            self.select_tab(-1)

        @keys.add('right', filter=inspecting)
        @keys.add('tab', filter=inspecting)
        @keys.add('f6')
        def next_tab(event):
            self.select_tab(1)

        @keys.add(Keys.Any, filter=inspecting)
        def back_to_chat(event):
            # Typing in the inspector goes to the message box instead of being lost.
            if event.data and event.data.isprintable():
                self.app.layout.focus(self.composer)
                self.composer.buffer.insert_text(event.data)

        @keys.add('pageup')
        @keys.add('pagedown')
        @keys.add('s-up')
        @keys.add('s-down')
        @keys.add('c-u', filter=inspecting)
        @keys.add('c-d', filter=inspecting)
        def scroll(event):
            key = event.key_sequence[0].key
            rows = max(1, self.app.output.get_size().rows - 12)
            step = {'pageup': -rows, 'c-u': -rows, 'pagedown': rows, 'c-d': rows,
                    's-up': -3, 's-down': 3}.get(key, 0)
            if event.app.layout.has_focus(self.details):
                buffer = self.details.buffer
                buffer.cursor_up(count=-step) if step < 0 else buffer.cursor_down(count=step)
            else:
                self.scroll_transcript(step)

        @keys.add('c-l')
        @keys.add('c-end')
        def latest(event):
            self.follow = True
            event.app.layout.focus(self.composer)

        def line(text, style):
            return Window(FormattedTextControl(text), height=1, style=style)

        # History and the live input share a column. Spare height belongs BELOW
        # the input, never between the latest reply and the user's draft.
        conversation = Frame(HSplit([
            self.transcript,
            self.composer,
            line(self.composer_title, 'class:hint'),
            Window(height=Dimension(min=0, preferred=0, weight=1)),
        ]), title='Conversation')
        inspector = ConditionalContainer(
            Frame(HSplit([line(self.tab_bar, ''), self.details]), title=self.detail_title),
            filter=Condition(lambda: session.activity.expanded))
        body = VSplit([HSplit([conversation], width=Dimension(weight=1)),
                       ConditionalContainer(HSplit([inspector], width=Dimension(weight=1)),
                                            filter=Condition(lambda: session.activity.expanded))], padding=1)
        stacked = HSplit([conversation, inspector])
        wide = Condition(lambda: self.app.output.get_size().columns >= 100)
        root = HSplit([
            line(self.header, 'class:header'),
            ConditionalContainer(body, wide), ConditionalContainer(stacked, ~wide),
            line(self.status, 'class:status'),
            line(self.shortcuts, 'class:hint'),
        ])
        root = FloatContainer(root, floats=[Float(xcursor=True, ycursor=True,
                                                  content=CompletionsMenu(max_height=10, scroll_offset=1))])
        self.app = Application(layout=Layout(root, focused_element=self.composer),
            # Leave mouse selection to the terminal so Cmd+C/native copy works.
            key_bindings=keys, full_screen=True, mouse_support=False,
            refresh_interval=.15, before_render=self.refresh,
            input=input, output=output,
            style=Style.from_dict({
                '': 'fg:default bg:default',
                'header': 'reverse bold',
                'header.warn': 'reverse bold ansiyellow',
                'status': 'bold', 'status.busy': 'bold ansicyan', 'status.warn': 'bold ansiyellow',
                'prompt': 'bold ansicyan',
                'hint': '', 'key': 'bold', 'frame.border': '',
                'frame.label': 'bold', 'text-area': '',
                'tab': '', 'tab.active': 'reverse bold',
                'selected-text': 'reverse',
                'completion-menu': 'fg:default bg:default',
                'completion-menu.completion': 'fg:default bg:default',
                'completion-menu.completion.current': 'reverse bold',
                'completion-menu.meta.completion': 'fg:default bg:default',
                'completion-menu.meta.completion.current': 'reverse',
            }))
        self.app.timeoutlen = .3
        self.app.ttimeoutlen = .05
        session.activity.live_inspector = True

    # ------------------------------------------------------------------
    # Layout sizing
    # ------------------------------------------------------------------

    def transcript_height(self):
        from prompt_toolkit.utils import get_cwidth
        width = self.conversation_width()
        rows = sum(max(1, (get_cwidth(line) + width - 1) // width) for line in self.transcript.text.split('\n')) if hasattr(self, 'transcript') else 1
        return Dimension(min=1, preferred=rows, max=rows)

    def composer_height(self):
        # Include soft wraps and let long drafts scroll within a six-line input.
        from prompt_toolkit.utils import get_cwidth
        width = max(10, self.conversation_width() - 6)
        rows = sum(max(1, (get_cwidth(line) // width) + 1) for line in self.composer.text.split('\n')) if hasattr(self, 'composer') else 1
        rows = min(6, rows)
        return Dimension(min=1, preferred=rows, max=rows)

    def conversation_width(self):
        if not hasattr(self, 'app'):
            return 80
        size = self.app.output.get_size()
        return max(10, (size.columns // 2 if self.session.activity.expanded and size.columns >= 100 else size.columns) - 5)

    # ------------------------------------------------------------------
    # Header, status and hints
    # ------------------------------------------------------------------

    @staticmethod
    def hints(*pairs):
        """Render 'key action' pairs with the key in bold, separated by dots."""
        parts = []
        for index, (key, action) in enumerate(pairs):
            if index:
                parts.append(('class:hint', ' · '))
            parts.append(('class:key', key))
            parts.append(('class:hint', ' ' + action))
        return parts

    def shortcuts(self):
        wide = self.app.output.get_size().columns >= 100
        scroll = '⇧↑/⇧↓' if self.is_macos else 'PgUp/PgDn'
        details = ('Ctrl+O', 'hide details' if self.show_details else 'details')
        if self.app.layout.has_focus(self.details):
            return self.hints(('←/→', 'tabs'), ('↑/↓', 'scroll'), ('Esc', 'close'), ('type', 'to return to chat'))
        if self.session.busy:
            pairs = [('Enter', 'steer'), ('Ctrl+X', 'replace task'), ('Ctrl+C', 'stop'), details, ('Ctrl+G', 'inspect')]
            return self.hints(*(pairs if wide else pairs[:3]))
        pairs = [('/', 'commands'), ('↑', 'history'), details, ('Ctrl+G', 'inspect'), (scroll, 'scroll'), ('/help', 'all keys')]
        if not self.follow:
            pairs.insert(0, ('Ctrl+L', 'latest'))
        return self.hints(*(pairs if wide else pairs[:4]))

    def header(self):
        s = self.session
        provider, model = s.model_label()
        cost = 'local' if provider == 'ollama' else f'${s.cost.get_total():.3f}/${s.budget:.2f}'
        findings = s.memory.findings_count
        parts = [' 👻 FANTASMA', s.profile.name, model, cost]
        if findings:
            parts.append(f'{findings} finding{"s" * (findings != 1)}')
        text = '  ·  '.join(parts) + '  ·  '
        if s.scope:
            return [('class:header', text + 'scope: ' + ', '.join(s.scope))]
        return [('class:header', text), ('class:header.warn', '⚠ no scope — /scope HOST')]

    def status(self):
        s = self.session
        pending = s.scope_request
        if pending is not None:
            return [('class:status.warn', ' ⚠ Waiting for you: scope request for '
                     + ', '.join(pending['hosts']) + ' — /scope approve or /scope deny')]
        line = s.activity.status_line()
        goal = s.goal_status() if hasattr(s, 'goal_status') else None
        if goal:
            line = ' ' + goal + '  ·' + line
        if not self.follow:
            line += '  ·  ↑ scrolled back — Ctrl+L for latest'
        return [('class:status.busy' if s.activity.started is not None else 'class:status', line)]

    def composer_title(self):
        if self.session.busy:
            return 'Enter sends guidance to the running agent · Ctrl+X replaces its task · Ctrl+C stops it'
        newline = 'Ctrl+J' if self.is_macos else 'Alt+Enter'
        return f'Enter send · {newline} newline'

    # ------------------------------------------------------------------
    # Inspector
    # ------------------------------------------------------------------

    def current_tab(self):
        a = self.session.activity
        if a.inspector_kind != 'context':
            return 'calls'
        view = a.context_view
        return 'messages' if view.isdigit() else view if view in TAB_NAMES else 'overview'

    def tab_bar(self):
        current = self.current_tab()
        size = self.app.output.get_size()
        width = (size.columns // 2 if size.columns >= 100 else size.columns) - 4
        labels = [(name, f' {label} ') for name, label in TABS]
        if sum(len(label) + 1 for _, label in labels) > width:
            # Too narrow for every tab: show the neighbours of the current one.
            index = TAB_NAMES.index(current)
            labels = [labels[(index + offset) % len(labels)] for offset in (-1, 0, 1)]
            labels[0] = (labels[0][0], ' ‹' + labels[0][1].strip() + ' ')
            labels[-1] = (labels[-1][0], ' ' + labels[-1][1].strip() + '› ')
        parts = []
        for name, label in labels:
            parts.append(('class:tab.active' if name == current else 'class:tab', label))
            parts.append(('', ' '))
        return parts

    def detail_title(self):
        a = self.session.activity
        tab = self.current_tab()
        if tab == 'calls' and a.inspected_id is not None:
            return f'Inspector · call #{a.inspected_id}'
        if a.context_view.isdigit() and a.inspector_kind == 'context':
            return f'Inspector · message {a.context_view}'
        return 'Inspector · ' + dict(TABS)[tab]

    def open_inspector(self, tab=None):
        a = self.session.activity
        a.expanded = True
        a.inspector_kind = 'context'
        a.context_view = tab or self.last_tab
        self.detail_key = None
        self.app.layout.focus(self.details)

    def close_inspector(self):
        self.session.activity.expanded = False
        self.app.layout.focus(self.composer)

    def select_tab(self, direction):
        a = self.session.activity
        index = TAB_NAMES.index(self.current_tab())
        a.expanded = True
        a.inspector_kind = 'context'
        a.inspected_id = None
        a.context_view = self.last_tab = TAB_NAMES[(index + direction) % len(TAB_NAMES)]
        self.detail_key = None
        self.app.invalidate()

    def select_call(self, direction):
        """Step through retained calls in the Calls tab (None = all calls)."""
        a = self.session.activity
        a.expanded = True
        a.inspector_kind = 'context'
        a.context_view = 'calls'
        ids = [c['id'] for c in a.calls] + [None]
        index = ids.index(a.inspected_id) if a.inspected_id in ids else len(ids) - 1
        a.inspected_id = ids[(index + direction) % len(ids)]
        self.detail_key = None
        self.app.invalidate()

    # ------------------------------------------------------------------
    # Transcript
    # ------------------------------------------------------------------

    @staticmethod
    def kind(value, text):
        if isinstance(value, dict):
            return 'call'
        if isinstance(value, ThoughtMessage):
            return 'thought'
        if isinstance(value, StepText):
            return 'step'
        if isinstance(value, MarkdownMessage):
            return 'markdown'
        if isinstance(value, TerminalBanner):
            return 'banner'
        if isinstance(value, Notice):
            return value.level
        if text.startswith('you › '):
            return 'user'
        if text.startswith('  ✓ '):
            return 'tool_ok'
        if text.startswith('  ✗ '):
            return 'tool_fail'
        if text.startswith('  ↳ '):
            return 'tool'
        return 'info'

    @staticmethod
    def sanitize(value):
        text = re.sub(r'\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))', '', str(value))
        return ''.join(c for c in text if c.isprintable() or c in '\n\t')

    def write(self, value):
        kind = self.kind(value, '' if isinstance(value, dict) else str(value))
        if kind == 'call':
            payload = value
        else:
            text = self.sanitize(value)
            # Keep the subclass (and its attributes) so rendering knows what it is.
            payload = (ThoughtMessage(text, value.seconds) if kind == 'thought'
                       else StepText(text) if kind == 'step' else text)
        self.entries.append((payload, kind))
        del self.entries[:-500]
        self.revision += 1
        self.app.invalidate()

    def on_activity(self, event, call):
        if event == 'call_started':
            self.write(call)
        else:
            self.revision += 1
            self.app.invalidate()

    def enqueue(self, text):
        self.queue.put_nowait(text)
        self.app.invalidate()

    def submit(self, interrupt=False):
        text = self.composer.text.strip()
        if not text:
            return
        command = '/interrupt ' + text if interrupt else text
        self.session.write('you › ' + command)
        # reset() also reloads history so Up recalls this message immediately.
        self.composer.buffer.reset(append_to_history=True)
        self.composer.buffer.load_history_if_not_yet_loaded()
        self.follow = True
        self.enqueue(command)

    def scroll_transcript(self, delta):
        """Scroll the conversation while the message box keeps focus."""
        info = self.transcript.window.render_info
        buffer = self.transcript.buffer
        document = buffer.document
        if info is None or not delta:
            return
        if delta < 0:
            target = max(0, info.first_visible_line() + delta)
        else:
            target = info.last_visible_line() + delta
        if delta > 0 and target >= document.line_count - 1:
            self.follow = True
            buffer.cursor_position = len(buffer.text)
        else:
            self.follow = False
            buffer.cursor_position = document.translate_row_col_to_index(target, 0)
        self.app.invalidate()

    @staticmethod
    def indent(text, prefix):
        return '\n'.join(prefix + row for row in str(text).splitlines() or [''])

    @staticmethod
    def hang(console, prefix, body, prefix_style=''):
        """Print prefix + body with wrapped lines aligned under the body, not column 0."""
        from rich.cells import cell_len
        from rich.table import Table
        grid = Table.grid(padding=0)
        grid.add_column(width=cell_len(prefix), no_wrap=True)
        grid.add_column()
        grid.add_row(Text(prefix, style=prefix_style), body)
        console.print(grid)

    def render_call(self, console, call, details):
        status = call['status']
        header = Text()
        header.append(call['name'], style='bold')
        if call.get('hint'):
            header.append(' ' + call['hint'])
        header.append(f'  #{call["id"]}', style='dim')
        self.hang(console, '● ', header, CALL_STYLES.get(status, ''))
        if status == 'running':
            self.hang(console, '  ⎿ ', Text('running…', style='dim'), 'dim')
        elif status == 'interrupted':
            self.hang(console, '  ⎿ ', Text('interrupted', style='yellow'), 'yellow')
        else:
            took = f' · {call["duration"]:.1f}s' if call.get('duration') is not None else ''
            if call.get('failed'):
                self.hang(console, '  ⎿ ', Text(f'✗ {call.get("summary") or "failed"}{took}', style='red'), 'red')
            else:
                self.hang(console, '  ⎿ ', Text(f'{call.get("summary") or "done"}{took}', style='dim'), 'dim')
        if details:
            self.hang(console, '    input  ', Text(str(call['input']), style='dim'), 'dim')
            if status != 'running':
                style = 'red' if call.get('failed') else 'dim'
                self.hang(console, '    result ', Text(str(call['output']), style=style), style)

    def render_thought(self, console, thought, details):
        took = f'Thought for {duration(thought.seconds)}' if thought.seconds >= 1 else 'Thought'
        if details:
            console.print(Text('∴ ' + took, style='dim italic'))
            self.hang(console, '  ', Text(str(thought), style='dim'))
            return
        gist = re.sub(r'\s+', ' ', str(thought)).strip()
        body = Text(took, style='dim italic')
        if gist:
            body.append(' · ' + (gist if len(gist) <= 110 else gist[:109] + '…'), style='dim')
        self.hang(console, '∴ ', body, 'dim italic')

    def refresh(self, app):
        width = self.conversation_width()
        running = sum(1 for c in self.session.activity.calls if c['status'] == 'running')
        key = (self.revision, width, self.show_details, running)
        if key != self.rendered_key:
            stream = io.StringIO()
            # Markdown stays colorless (code themes would hard-code shades); everything
            # else may use the terminal's own named colors.
            plain_console = Console(file=stream, width=width, force_terminal=True, no_color=True, color_system='standard')
            console = Console(file=stream, width=width, force_terminal=True, color_system='standard')
            previous = None
            for payload, kind in self.entries:
                same_step = kind in STEP_KINDS and previous in STEP_KINDS + ('thought',)
                if previous is not None and not same_step:
                    console.print()
                if kind == 'call':
                    self.render_call(console, payload, self.show_details)
                elif kind == 'thought':
                    self.render_thought(console, payload, self.show_details)
                elif kind in ('markdown', 'step'):
                    plain_console.print(Markdown(payload))
                elif kind == 'banner':
                    # Plain lines: boxed panels misalign where emoji widths differ by terminal.
                    console.print(Text('Fantasma · security research workspace', style='bold'))
                    for row in payload.split('\n'):
                        style = ('yellow' if 'not set' in row else 'dim' if row.startswith('Type ')
                                 else '')
                        console.print(Text(row, style=style))
                else:
                    console.print(Text(payload, style=KIND_STYLES.get(kind, '')))
                previous = kind
            fragments = to_formatted_text(ANSI(stream.getvalue()))
            # Rich pads styled blocks. Strip that padding from both the text and
            # lexer so it cannot create invisible soft-wrapped rows.
            self.lexer.lines = []
            for parts in split_lines(fragments):
                parts = list(parts)
                while parts:
                    trimmed = parts[-1][1].rstrip(' ')
                    if trimmed:
                        parts[-1] = (parts[-1][0], trimmed)
                        break
                    parts.pop()
                self.lexer.lines.append(parts)
            while len(self.lexer.lines) > 1 and not self.lexer.lines[-1]:
                self.lexer.lines.pop()
            plain = '\n'.join(''.join(part[1] for part in parts) for parts in self.lexer.lines)
            position = len(plain) if self.follow else min(self.transcript.buffer.cursor_position, len(plain))
            self.transcript.buffer.set_document(Document(plain, position), bypass_readonly=True)
            self.rendered_key = key
        if self.follow:
            # Recompute the tail against the current viewport after resize/reflow.
            self.transcript.buffer.cursor_position = len(self.transcript.text)
            self.transcript.window.vertical_scroll = 0
        a = self.session.activity
        if a.expanded:
            if a.inspector_kind == 'tools':
                # /peek ID opens the Calls tab on one call.
                a.inspector_kind, a.context_view = 'context', 'calls'
            tab = self.current_tab()
            text = a.peek_all(a.inspected_id) if tab == 'calls' else a.context_reader(a.context_view)
            selection = (a.context_view, a.inspected_id)
            if text != self.details.text or selection != self.detail_key:
                position = len(text) if tab == 'calls' and a.inspected_id is None else 0
                if selection == self.detail_key and app.layout.has_focus(self.details):
                    position = min(self.details.buffer.cursor_position, len(text))
                self.details.buffer.set_document(Document(text, position), bypass_readonly=True)
                self.detail_key = selection
        if not a.expanded and app.layout.has_focus(self.details):
            app.layout.focus(self.composer)

    def export_items(self):
        """Transcript entries as plain text, with every detail expanded."""
        items = []
        for payload, kind in self.entries:
            if kind == 'call':
                took = f' · {payload["duration"]:.1f}s' if payload.get('duration') is not None else ''
                summary = payload.get('summary') or payload['status']
                items.append((kind, f'**● {payload["name"]}** {payload.get("hint", "")} (#{payload["id"]}) — '
                                    f'{"✗ " if payload.get("failed") else ""}{summary}{took}\n\n'
                                    f'```\ninput: {payload["input"]}\nresult: {payload["output"]}\n```'))
            elif kind == 'thought':
                items.append((kind, f'> ∴ Thought for {duration(payload.seconds)}\n>\n'
                                    + self.indent(payload, '> ')))
            elif kind == 'user':
                items.append((kind, f'**{payload}**'))
            else:
                items.append((kind, str(payload)))
        return items

    async def lines(self):
        while True:
            text = await self.queue.get()
            if text is None:
                return
            yield text

    async def run(self):
        # Keep opt-in diagnostics inside the workspace, not over its screen.
        owner = self
        class DiagnosticStream:
            def write(self, text):
                if text.strip():
                    owner.write(text.rstrip())
            def flush(self):
                pass
        streams = [(h, h.stream) for h in logging.getLogger().handlers
                   if h.name == 'fantasma.console' and hasattr(h, 'stream')]
        for handler, _ in streams:
            handler.setStream(DiagnosticStream())
        worker = asyncio.create_task(self.session.run(self.lines()))
        def finished(task):
            if self.app.is_running:
                self.app.exit()
        worker.add_done_callback(finished)
        try:
            await self.app.run_async()
        finally:
            for handler, stream in streams:
                handler.setStream(stream)
            self.queue.put_nowait(None)
            if not worker.done():
                worker.cancel()
            try:
                await worker
            except asyncio.CancelledError:
                pass
