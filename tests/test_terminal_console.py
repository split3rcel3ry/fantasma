import asyncio
import unittest
from types import SimpleNamespace
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.data_structures import Size
from fantasma.agents.interactive import InteractiveSession
from fantasma.agents.tool_agent import ToolCall
from fantasma.profiles.loader import load_profile
from fantasma.utils.terminal_console import TerminalConsole
from fantasma.utils.terminal_markdown import MarkdownMessage, StepText, ThoughtMessage


class ScreenOutput(DummyOutput):
    def get_size(self):
        return Size(rows=30, columns=120)


class ConsoleCase(unittest.IsolatedAsyncioTestCase):
    def console(self, keyboard):
        profile = load_profile('interactive')
        session = InteractiveSession(profile, profile.llm, SimpleNamespace(budget=2), [], lambda text: None)
        console = TerminalConsole(session, input=keyboard, output=ScreenOutput())
        session.write = console.write
        return console

    async def until(self, predicate):
        for _ in range(100):
            if predicate():
                return
            await asyncio.sleep(.01)
        self.fail('Console did not respond to input')

    def rows(self, console, width=120, height=30):
        screen = console.app.renderer.last_rendered_screen
        return [''.join(screen.data_buffer[y][x].char for x in range(width)) for y in range(height)]


class ConsoleTests(ConsoleCase):
    async def test_details_toggle_inspector_multiline_steer_and_stop_keep_draft(self):
        with create_pipe_input() as keyboard:
            console = self.console(keyboard)
            app = asyncio.create_task(console.app.run_async())
            try:
                await self.until(lambda: console.app.is_running)
                keyboard.send_text('draft\x0f')                     # Ctrl+O: details, focus stays put
                await self.until(lambda: console.show_details)
                self.assertTrue(console.app.layout.has_focus(console.composer))
                keyboard.send_text('\x07')                          # Ctrl+G: inspector
                await self.until(lambda: console.session.activity.expanded)
                self.assertTrue(console.app.layout.has_focus(console.details))
                self.assertEqual(console.composer.text, 'draft')
                keyboard.send_text('\x1b')                          # Esc closes it
                await self.until(lambda: not console.session.activity.expanded)
                keyboard.send_text('\x1b\rsecond line\r')
                text = await asyncio.wait_for(console.queue.get(), 2)
                self.assertEqual(text, 'draft\nsecond line')
                keyboard.send_text('replacement\x18')
                self.assertEqual(await asyncio.wait_for(console.queue.get(), 2), '/interrupt replacement')
                keyboard.send_text('keep me\x03')
                self.assertEqual(await asyncio.wait_for(console.queue.get(), 2), '/stop')
                self.assertEqual(console.composer.text, 'keep me')
            finally:
                console.app.exit()
                await app

    async def test_console_session_quits_cleanly_without_model(self):
        with create_pipe_input() as keyboard:
            console = self.console(keyboard)
            run = asyncio.create_task(console.run())
            await self.until(lambda: console.app.is_running)
            keyboard.send_text('/status\r/quit\r')
            await asyncio.wait_for(run, 3)
            self.assertIsNone(console.session.agent)
            self.assertTrue(any('Session closed' in text for text, kind in console.entries if kind != 'call'))

    async def test_render_markdown_resize_and_call_navigation(self):
        with create_pipe_input() as keyboard:
            console = self.console(keyboard)
            console.write(MarkdownMessage('**Result**\n\n- First item\n- Second item'))
            console.write('unsafe\x1b[2Jcontrol')
            console.refresh(console.app)
            self.assertIn('Result', console.transcript.text)
            self.assertNotIn('**Result**', console.transcript.text)
            self.assertNotIn('\x1b', console.transcript.text)
            console.session.activity.tool_started('p', 'fixture', {'x': 1})
            console.select_call(-1)
            self.assertEqual(console.session.activity.inspected_id, 1)
            console.refresh(console.app)
            self.assertIn('fixture', console.details.text)
            console.session.activity.open_context('reasoning')
            console.refresh(console.app)
            self.assertIn('No provider reasoning', console.details.text)
            console.app.output.get_size = lambda: Size(rows=15, columns=60)
            console.refresh(console.app)
            self.assertIn('Result', console.transcript.text)

    async def test_narrow_screen_renders_composer_and_inspector(self):
        with create_pipe_input() as keyboard:
            console = self.console(keyboard)
            console.app.output.get_size = lambda: Size(rows=24, columns=70)
            console.session.activity.open_context('overview')
            run = asyncio.create_task(console.app.run_async())
            try:
                await self.until(lambda: console.app.renderer.last_rendered_screen is not None)
                rendered = '\n'.join(self.rows(console, 70, 24))
                self.assertIn('Conversation', rendered)
                self.assertIn('Inspector · Overview', rendered)
                self.assertIn('‹Goal', rendered)
                self.assertIn('Enter send', rendered)
                self.assertNotIn('Window too small', rendered)
            finally:
                console.app.exit()
                await run

    async def test_inspector_tabs_switch_with_arrows_and_typing_returns_to_chat(self):
        with create_pipe_input() as keyboard:
            console = self.console(keyboard)
            console.is_macos = True
            console.session.activity.tool_started('p', 'first', {})
            app = asyncio.create_task(console.app.run_async())
            try:
                await self.until(lambda: console.app.is_running)
                keyboard.send_text('draft\x07')
                await self.until(lambda: console.app.layout.has_focus(console.details))
                self.assertEqual(console.current_tab(), 'overview')
                keyboard.send_text('\x1b[C')                        # → Calls
                await self.until(lambda: console.current_tab() == 'calls')
                await asyncio.sleep(.2)
                self.assertTrue(any('Inspector · Calls' in row for row in self.rows(console)))
                self.assertIn('first', console.details.text)
                keyboard.send_text('\x1b[D\x1b[D')                  # ← ← wraps to Goal
                await self.until(lambda: console.current_tab() == 'goal')
                self.assertIn('Esc', ''.join(t for _, t in console.shortcuts()))
                keyboard.send_text('x')                             # typing goes back to the chat
                await self.until(lambda: console.app.layout.has_focus(console.composer))
                self.assertEqual(console.composer.text, 'draftx')
                self.assertTrue(console.session.activity.expanded)
                keyboard.send_text('\x07')                          # Ctrl+G closes, reopens on last tab
                await self.until(lambda: not console.session.activity.expanded)
                keyboard.send_text('\x07')
                await self.until(lambda: console.session.activity.expanded)
                self.assertEqual(console.current_tab(), 'goal')
                self.assertTrue(console.queue.empty())
                self.assertIn('Ctrl+J', console.composer_title())
            finally:
                console.app.exit()
                await app

    async def test_input_follows_conversation_instead_of_fixed_bottom(self):
        with create_pipe_input() as keyboard:
            console = self.console(keyboard)
            console.write('Latest reply')
            console.session.activity.open_context('overview')
            app = asyncio.create_task(console.app.run_async())
            try:
                await self.until(lambda: console.app.renderer.last_rendered_screen is not None)
                keyboard.send_text('My next question')
                await self.until(lambda: console.composer.text == 'My next question')
                await asyncio.sleep(.2)
                before = self.rows(console)
                reply_row = next(i for i, row in enumerate(before) if 'Latest reply' in row)
                draft_row = next(i for i, row in enumerate(before) if 'you › My next question' in row)
                self.assertLessEqual(draft_row - reply_row, 2)
                self.assertLess(draft_row, 10)
                keyboard.send_text('\r')
                self.assertEqual(await asyncio.wait_for(console.queue.get(), 2), 'My next question')
                await asyncio.sleep(.2)
                after = self.rows(console)
                sent_row = next(i for i, row in enumerate(after) if 'you › My next question' in row)
                self.assertLessEqual(abs(sent_row - draft_row), 1)
                self.assertTrue(any('Inspector · Overview' in row for row in after))
                console.write('\n'.join(f'History line {i}' for i in range(80)) + '\nLATEST RESULT')
                await asyncio.sleep(.2)
                long = self.rows(console)
                latest_row = next(i for i, row in enumerate(long) if 'LATEST RESULT' in row)
                input_row = next(i for i, row in enumerate(long) if 'you ›' in row)
                self.assertLessEqual(input_row - latest_row, 2)
                self.assertGreater(input_row, latest_row)
            finally:
                console.app.exit()
                await app

    async def test_scrolling_back_keeps_focus_in_message_box(self):
        with create_pipe_input() as keyboard:
            console = self.console(keyboard)
            console.write('\n'.join(f'History line {i}' for i in range(120)) + '\nLATEST RESULT')
            app = asyncio.create_task(console.app.run_async())
            try:
                await self.until(lambda: console.app.renderer.last_rendered_screen is not None)
                await asyncio.sleep(.2)
                keyboard.send_text('typing')
                keyboard.send_text('\x1b[5~')                       # PgUp
                await self.until(lambda: not console.follow)
                await asyncio.sleep(.2)
                self.assertFalse(any('LATEST RESULT' in row for row in self.rows(console)))
                self.assertTrue(console.app.layout.has_focus(console.composer))
                self.assertIn('scrolled back', ''.join(t for _, t in console.status()))
                self.assertIn('Ctrl+L', ''.join(t for _, t in console.shortcuts()))
                keyboard.send_text('\x0c')                          # Ctrl+L jumps to latest
                await self.until(lambda: console.follow)
                await asyncio.sleep(.2)
                self.assertTrue(any('LATEST RESULT' in row for row in self.rows(console)))
                self.assertEqual(console.composer.text, 'typing')
            finally:
                console.app.exit()
                await app

    async def test_native_copy_selection_is_not_captured_by_app(self):
        with create_pipe_input() as keyboard:
            console = self.console(keyboard)
            self.assertFalse(console.app.mouse_support())

    async def test_terminal_palette_is_inherited_for_text_and_markdown(self):
        with create_pipe_input() as keyboard:
            console = self.console(keyboard)
            for name in ('text-area', 'hint', 'status', 'frame.border'):
                attrs = console.app.style.get_attrs_for_style_str('class:' + name)
                self.assertIn(attrs.color, ('', 'default'))
                self.assertIn(attrs.bgcolor, ('', 'default'))
            self.assertTrue(console.app.style.get_attrs_for_style_str('class:header').reverse)
            console.write(MarkdownMessage('**Readable** text and `inline code`\n\n```python\nprint("hello")\n```'))
            console.refresh(console.app)
            self.assertIn('Readable', console.transcript.text)
            for line in console.lexer.lines:
                for style, _ in line:
                    self.assertNotIn('fg:', style)
                    self.assertNotIn('bg:', style)


class NarrationTests(ConsoleCase):
    def finish(self, activity, name, params, output=None, error=None, ms=400):
        activity.tool_finished(ToolCall(name, params, output=output, error=error, duration_ms=ms))

    async def test_tool_calls_render_as_blocks_that_update_in_place(self):
        with create_pipe_input() as keyboard:
            console = self.console(keyboard)
            activity = console.session.activity
            login = {'url': 'https://shop.example.test/login?token=secret', 'method': 'get'}
            activity.tool_started('p', 'http_request', login)
            console.refresh(console.app)
            self.assertIn('● http_request GET shop.example.test/login  #1', console.transcript.text)
            self.assertIn('⎿ running…', console.transcript.text)
            self.assertNotIn('secret', console.transcript.text)
            self.finish(activity, 'http_request', login, output={'status_code': 200, 'body': 'x' * 2048})
            activity.tool_started('p', 'http_request', {'url': 'https://shop.example.test/api'})
            self.finish(activity, 'http_request', {'url': 'https://shop.example.test/api'},
                        error='ConnectError: connection refused (api_key=abc123)', ms=200)
            console.refresh(console.app)
            text = console.transcript.text
            self.assertEqual(sum(1 for payload, kind in console.entries if kind == 'call'), 2)
            self.assertIn('⎿ 200 · 2.0 KB · 0.4s', text)
            self.assertIn('⎿ ✗ ConnectError: connection refused (api_key=[redacted]) · 0.2s', text)
            self.assertNotIn('abc123', text)
            self.assertNotIn('running…', text)
            # Consecutive calls of one step are not separated by blank lines.
            self.assertIn('0.4s\n● http_request', text)

    async def test_thoughts_and_step_text_and_details_toggle(self):
        with create_pipe_input() as keyboard:
            console = self.console(keyboard)
            console.write(ThoughtMessage('The login form posts to /api/login.\nCheck whether it rate limits.', 8.2))
            console.write(StepText("I'll fetch the login page first."))
            console.session.activity.tool_started('p', 'web_search', {'query': 'jwt none'})
            self.finish(console.session.activity, 'web_search', {'query': 'jwt none'},
                        output={'status': 'ok', 'provider': 'searxng', 'results': [{'title': 't'}]})
            console.refresh(console.app)
            text = console.transcript.text
            self.assertIn('∴ Thought for 8s · The login form posts to /api/login. Check whether it rate limits.', text)
            self.assertIn("I'll fetch the login page first.\n● web_search “jwt none”", text)
            self.assertIn('⎿ ok · 1 result via searxng', text)
            self.assertNotIn('input ', text)
            console.show_details = True
            console.revision += 1
            console.refresh(console.app)
            text = console.transcript.text
            self.assertIn('∴ Thought for 8s\n  The login form posts to /api/login.\n  Check whether it rate limits.', text)
            self.assertIn('    input  {', text)
            self.assertIn('    result {', text)
            self.assertIn('hide details', ''.join(t for _, t in console.shortcuts()))

    async def test_interrupted_call_rerenders_without_new_event(self):
        with create_pipe_input() as keyboard:
            console = self.console(keyboard)
            console.session.activity.begin()
            console.session.activity.tool_started('p', 'slow', {})
            console.refresh(console.app)
            console.session.activity.finish()
            console.refresh(console.app)
            self.assertIn('⎿ interrupted', console.transcript.text)

    async def test_model_exchange_narrates_steps_but_not_the_final_answer(self):
        with create_pipe_input() as keyboard:
            console = self.console(keyboard)
            session = console.session
            session.live_terminal = True
            session.model_exchange('p', 'qwen', [{}, {}], {
                'thinking': 'Plan: <tool_call>{"name":"x"}</tool_call>look at robots.txt',
                'content': [{'type': 'text', 'text': 'Checking robots.txt.'},
                            {'type': 'tool_use', 'name': 'http_request', 'input': {}}]}, 3000)
            session.model_exchange('p', 'qwen', [{}], {
                'thinking': 'Done.', 'content': [{'type': 'text', 'text': 'Final answer'}]}, 1000)
            kinds = [kind for _, kind in console.entries]
            self.assertEqual(kinds, ['thought', 'step', 'thought'])
            self.assertEqual(str(console.entries[0][0]), 'Plan: look at robots.txt')
            self.assertEqual(console.entries[0][0].seconds, 3.0)
            self.assertEqual([r['tool_calls'] for r in session.trace], [['http_request'], []])

    async def test_export_writes_transcript_and_trace(self):
        import json
        import tempfile
        from pathlib import Path
        with create_pipe_input() as keyboard, tempfile.TemporaryDirectory() as directory:
            console = self.console(keyboard)
            session = console.session
            session.store = SimpleNamespace(directory=Path(directory))
            session.session_id = 'abc'
            console.write('you › hello')
            console.write(ThoughtMessage('thinking hard', 2))
            session.activity.tool_started('p', 'http_request', {'url': 'https://e.test/'})
            self.finish(session.activity, 'http_request', {'url': 'https://e.test/'}, output={'status_code': 404})
            session.trace.append({'type': 'model', 'step': 1, 'thinking': 'thinking hard'})
            transcript, trace = session.export()
            body = transcript.read_text()
            self.assertIn('**you › hello**', body)
            self.assertIn('> thinking hard', body)
            self.assertIn('**● http_request** e.test/ (#1) — 404', body)
            records = [json.loads(line) for line in trace.read_text().splitlines()]
            self.assertEqual([r['type'] for r in records], ['model', 'tool'])
            self.assertEqual(trace.parent.name, 'exports')
            self.assertFalse(list(Path(directory).glob('*.json')))   # never mistaken for a session file


class ConsoleUxTests(ConsoleCase):
    async def test_command_completion_offers_descriptions_and_subcommands(self):
        from prompt_toolkit.completion import CompleteEvent
        from prompt_toolkit.document import Document
        from fantasma.utils.terminal_console import CommandCompleter
        completer = CommandCompleter()
        def complete(text):
            return list(completer.get_completions(Document(text), CompleteEvent()))
        heads = {c.text: c for c in complete('/sc')}
        self.assertIn('/scope ', heads)
        self.assertIn('approve', heads['/scope '].display_meta_text)
        self.assertEqual([c.text for c in complete('/scope a')], ['approve'])
        self.assertIn('reasoning', [c.text for c in complete('/context r')])
        self.assertIn('calls', [c.text for c in complete('/context c')])
        self.assertEqual(complete('hello'), [])
        self.assertEqual([c.text for c in complete('/st')], ['/status', '/steer ', '/stop'])
        self.assertIn('/export', [c.text for c in complete('/ex')])

    async def test_up_arrow_recalls_sent_messages(self):
        with create_pipe_input() as keyboard:
            console = self.console(keyboard)
            app = asyncio.create_task(console.app.run_async())
            try:
                await self.until(lambda: console.app.is_running)
                keyboard.send_text('first question\r')
                self.assertEqual(await asyncio.wait_for(console.queue.get(), 2), 'first question')
                keyboard.send_text('\x1b[A')
                await self.until(lambda: console.composer.text == 'first question')
            finally:
                console.app.exit()
                await app

    async def test_header_and_status_flag_missing_scope_and_pending_request(self):
        with create_pipe_input() as keyboard:
            console = self.console(keyboard)
            header = ''.join(text for _, text in console.header())
            self.assertIn('no scope', header)
            console.session.scope = ['example.test']
            self.assertIn('scope: example.test', ''.join(text for _, text in console.header()))
            console.session.scope_request = {'hosts': ['api.example.test']}
            style, text = console.status()[0]
            self.assertEqual(style, 'class:status.warn')
            self.assertIn('/scope approve', text)

    async def test_busy_hints_explain_steering(self):
        with create_pipe_input() as keyboard:
            console = self.console(keyboard)
            console.session.task = SimpleNamespace(done=lambda: False)
            self.assertIn('guidance', console.composer_title())
            hints = ''.join(t for _, t in console.shortcuts())
            self.assertIn('Ctrl+C stop', hints)
            self.assertIn('Enter steer', hints)

    async def test_transcript_colors_use_terminal_palette_names(self):
        from fantasma.utils.terminal_markdown import error, warning
        with create_pipe_input() as keyboard:
            console = self.console(keyboard)
            console.write('you › hello')
            console.write('  ↳ #1 http_fetch · example.test')
            console.write('  ✗ #1 http_fetch · failed · 0.1s')
            console.write(warning('careful'))
            console.write(error('broken'))
            console.refresh(console.app)
            styles = {''.join(t for _, t in line).strip(): next((st for st, t in line if t), '')
                      for line in console.lexer.lines}
            self.assertIn('ansicyan', styles['you › hello'])
            self.assertIn('ansired', styles['✗ #1 http_fetch · failed · 0.1s'])
            self.assertIn('ansiyellow', styles['careful'])
            # Consecutive tool lines are not separated by blank lines.
            plain = console.transcript.text
            self.assertIn('example.test\n  ✗ #1', plain)
            for line in console.lexer.lines:
                for style, _ in line:
                    self.assertNotIn('#', style)
