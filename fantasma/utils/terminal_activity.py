"""Compact activity status; tool details come only from execution callbacks."""
from collections import Counter
import time
import json
import re
import hashlib
from urllib.parse import urlsplit

FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def duration(seconds):
    """Compact human duration: 7s, 1m05s, 1h02m."""
    seconds = int(max(0, seconds))
    if seconds < 60:
        return f'{seconds}s'
    if seconds < 3600:
        return f'{seconds // 60}m{seconds % 60:02d}s'
    return f'{seconds // 3600}h{seconds % 3600 // 60:02d}m'


def clean_label(value):
    return ''.join(c for c in str(value) if c.isprintable())[:100]


def tool_label(name, params):
    label = clean_label(name)
    # Show only a URL's host, never credentials, query strings or request bodies.
    url = params.get('url') if isinstance(params, dict) else None
    if isinstance(url, str):
        try:
            host = urlsplit(url).hostname
            if host:
                label += ' · ' + clean_label(host)
        except ValueError:
            pass
    return label


def _redact_text(text):
    text = re.sub(r'(?i)(bearer\s+)[^\s"\\]+', r'\1[redacted]', str(text))
    text = re.sub(r'(https?://)[^/\s@]+@', r'\1[redacted]@', text)
    text = re.sub(r'(?i)([?&](?:token|api_key|key|secret|password)=)[^&\s"\\]+', r'\1[redacted]', text)
    text = re.sub(r'(?i)((?:token|api[_-]?key|secret|password|authorization)["\']?\s*[:=]\s*["\']?)[^\s"\',&)\]}]+',
                  r'\1[redacted]', text)
    return ''.join(c for c in text if c.isprintable())


def _short(text, limit):
    text = re.sub(r'\s+', ' ', str(text)).strip()
    return text if len(text) <= limit else text[:limit - 1] + '…'


def call_hint(name, params):
    """What a call targets, without credentials, query strings or bodies."""
    if not isinstance(params, dict):
        return ''
    url = params.get('url') or params.get('target')
    if isinstance(url, str) and '://' in url:
        try:
            parts = urlsplit(url)
            method = params.get('method')
            hint = (f'{str(method).upper()} ' if isinstance(method, str) else '') + (parts.hostname or '') + (parts.path or '')
            return _short(clean_label(hint), 70)
        except ValueError:
            pass
    for key in ('query', 'cve_id', 'package', 'keyword', 'domain', 'host', 'target', 'selector', 'text'):
        value = params.get(key)
        if isinstance(value, str) and value.strip():
            return _short(_redact_text(value), 60) if key != 'query' else '“' + _short(_redact_text(value), 58) + '”'
    for key in ('command', 'cmd'):
        value = params.get(key)
        if value:
            image = params.get('image')
            text = ' '.join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)
            return _short(((f'{image}: ' if image else '') + _redact_text(text)), 70)
    if params.get('image'):
        args = params.get('args') or []
        return _short(_redact_text(f"{params['image']} {' '.join(map(str, args)) if isinstance(args, list) else args}"), 70)
    if isinstance(params.get('code'), str):
        lines = params['code'].count('\n') + 1
        return f"{params.get('language', 'code')} · {lines} line{'s' * (lines != 1)}"
    return ''


def _size(n):
    return f'{n} B' if n < 1024 else f'{n / 1024:.1f} KB' if n < 1024 * 1024 else f'{n / 1048576:.1f} MB'


def summarize_result(output, error):
    """One line describing what a tool returned; errors keep their (redacted) reason."""
    if error:
        return True, _short(_redact_text(str(error).strip().splitlines()[0] if str(error).strip() else 'error'), 120)
    if isinstance(output, dict):
        if output.get('error'):
            message = str(output['error']).strip().splitlines()
            return True, _short(_redact_text(message[0] if message else 'error'), 120)
        parts = []
        code = output.get('status_code', output.get('status'))
        if isinstance(code, int):
            parts.append(str(code))
        elif isinstance(code, str) and code and len(code) < 30:
            parts.append(code)
        if isinstance(output.get('results'), list):
            count = len(output['results'])
            parts.append(f'{count} result{"s" * (count != 1)}' + (f" via {output['provider']}" if output.get('provider') else ''))
        if 'exit_code' in output:
            parts.append(f"exit {output['exit_code']}")
        for key in ('body', 'text', 'content', 'stdout', 'html', 'output'):
            if isinstance(output.get(key), str):
                parts.append(_size(len(output[key].encode('utf-8', 'replace'))))
                break
        if not parts:
            keys = [str(k) for k in output][:4]
            parts.append('{' + ', '.join(keys) + ('…' if len(output) > 4 else '') + '}' if keys else 'empty result')
        return False, ' · '.join(parts)
    if isinstance(output, (list, tuple)):
        return False, f'{len(output)} item{"s" * (len(output) != 1)}'
    text = str(output if output is not None else '').strip()
    if not text:
        return False, 'no output'
    first = text.splitlines()[0]
    more = text.count('\n')
    return False, _short(_redact_text(first), 90) + (f' (+{more} lines)' if more else '')


class TerminalActivity:
    def __init__(self, write):
        self.write = write
        self.started = None
        self.tools = Counter()
        self.calls = []
        self.next_id = 1
        self.expanded = False
        self.live_inspector = False
        self.inspector_kind = "tools"
        self.context_view = "overview"
        self.context_reader = None
        self.inspected_id = None
        self.inspect_offset = 0
        self.follow_tail = True
        self.inspect_max_offset = 0
        self.phase = "Idle"
        # Structured listener for the full-screen console: (event, call_dict).
        self.on_event = None
        self.phase_started = None
        self.model = None
        self.model_calls = 0
        self.run_tools = 0
        self.run_failures = 0
        self.last_summary = None

    def set_phase(self, phase):
        self.phase = phase
        self.phase_started = time.monotonic()

    def begin(self):
        self.started = time.monotonic()
        self.tools.clear()
        self.model_calls = self.run_tools = self.run_failures = 0
        self.set_phase("Preparing agent")

    def finish(self):
        if self.started is not None:
            self.last_summary = self.summary()
        self.started = None
        self.tools.clear()
        self.phase = "Idle"
        self.phase_started = None
        for call in self.calls:
            if call["status"] == "running":
                call["status"] = "interrupted"
                call["duration"] = time.monotonic() - call["started"]

    def summary(self):
        """One line describing the run that just ended."""
        if self.started is None:
            return None
        parts = [duration(time.monotonic() - self.started)]
        if self.model_calls:
            parts.append(f'{self.model_calls} model call{"s" * (self.model_calls != 1)}')
        if self.run_tools:
            tools = f'{self.run_tools} tool{"s" * (self.run_tools != 1)}'
            if self.run_failures:
                tools += f' ({self.run_failures} failed)'
            parts.append(tools)
        return ' · '.join(parts)

    def status_line(self):
        if self.started is None:
            return ' 👻 Ready'
        now = time.monotonic()
        elapsed = max(0, now - self.started)
        frame = FRAMES[int(elapsed * 10) % len(FRAMES)]
        in_phase = now - (self.phase_started or self.started)
        if self.tools:
            names = ', '.join(f'{name} ×{count}' if count > 1 else name for name, count in self.tools.items())
            action = f'Running {names} · {duration(in_phase)}'
        elif self.phase.startswith('Waiting for model'):
            action = f'Thinking ({self.model})' if self.model else 'Thinking'
            action += f' · {duration(in_phase)}'
        else:
            action = self.phase + '…'
        step = f' · step {self.model_calls}' if self.model_calls else ''
        tools = f' · {self.run_tools} tool{"s" * (self.run_tools != 1)}' if self.run_tools else ''
        return f' {frame} {action}{step}{tools} · total {duration(elapsed)} · Ctrl+C stop'

    def toolbar(self):
        status = self.status_line()
        if not (self.expanded and self.live_inspector):
            return status
        import shutil
        import textwrap
        size = shutil.get_terminal_size((80, 24))
        height = max(1, min(12, size.lines - 5))
        content = self.context_reader(self.context_view) if self.inspector_kind == "context" and self.context_reader else self.peek(self.inspected_id)
        lines = [wrapped for line in content.splitlines()
                 for wrapped in (textwrap.wrap(line, width=max(1, size.columns - 1),
                                 replace_whitespace=False, drop_whitespace=False) or [''])]
        self.inspect_max_offset = max(0, len(lines) - height)
        if self.follow_tail:
            self.inspect_offset = self.inspect_max_offset
        else:
            self.inspect_offset = min(self.inspect_offset, self.inspect_max_offset)
        visible = lines[self.inspect_offset:self.inspect_offset + height]
        panel = [line[:max(1, size.columns - 1)] for line in visible]
        position = 'following tail' if self.follow_tail else 'scrolled; End to follow'
        if self.inspector_kind == 'context':
            position = f'lines {self.inspect_offset + 1}–{min(len(lines), self.inspect_offset + height)}/{len(lines)}'
        return status + f'\n {self.inspector_kind.upper()}  ─  Esc close · PgUp/PgDn scroll · {position}\n' + '\n'.join(panel)

    def set_inspection(self, enabled, identifier=None):
        self.expanded = enabled
        self.inspector_kind = "tools"
        self.inspected_id = identifier
        self.inspect_offset = 0
        self.follow_tail = True
        if not self.live_inspector:
            self.write(self.peek(identifier) if enabled else 'Inspector closed. Compact tool output restored.')

    def scroll_inspection(self, lines):
        # Refresh the bounds before moving from the currently displayed tail.
        self.toolbar()
        self.inspect_offset = max(0, min(self.inspect_max_offset, self.inspect_offset + lines))
        self.follow_tail = lines > 0 and self.inspect_offset == self.inspect_max_offset

    def tool_started(self, agent, name, params):
        name = clean_label(name)
        self.tools[name] += 1
        self.run_tools += 1
        if self.phase != "Executing tools":
            self.set_phase("Executing tools")
        call = {"id": self.next_id, "name": name, "status": "running",
                "signature": self.signature(name, params),
                "hint": call_hint(name, params), "summary": "", "failed": False,
                "input": self.preview(params), "output": "(pending)",
                "started": time.monotonic(), "duration": None}
        self.calls.append(call)
        self.next_id += 1
        # Keep running calls, plus the most recent completed calls.
        completed = [c for c in self.calls if c["status"] != "running"][-100:]
        self.calls = sorted(completed + [c for c in self.calls if c["status"] == "running"], key=lambda c: c["id"])
        if self.on_event is not None:
            self.on_event('call_started', call)
            return
        if self.expanded and not self.live_inspector:
            self.write(self.format_call(call))
        self.write(f'  ↳ #{call["id"]} {tool_label(name, params)}')

    def tool_finished(self, call):
        name = clean_label(call.tool_name)
        failed = bool(call.error) or (isinstance(call.output, dict) and bool(call.output.get('error')))
        icon, result = ('✗', 'failed') if failed else ('✓', 'done')
        self.run_failures += failed
        signature = self.signature(name, call.input)
        entry = next((c for c in self.calls if c["status"] == "running" and c["signature"] == signature), None)
        if entry is None:
            self.tool_started("", name, call.input)
            entry = self.calls[-1]
        _, summary = summarize_result(call.output, call.error)
        entry.update(status=result, duration=call.duration_ms / 1000, failed=failed, summary=summary,
                     output=self.preview(call.error if call.error else call.output))
        self.tools = Counter(c["name"] for c in self.calls if c["status"] == "running")
        if self.on_event is not None:
            self.on_event('call_finished', entry)
        else:
            self.write(f'  {icon} #{entry["id"]} {name}{" · failed" if failed else ""} · {call.duration_ms / 1000:.1f}s')
            if self.expanded and not self.live_inspector:
                self.write(self.format_call(entry))
        if not self.tools:
            self.set_phase("Processing tool results")
        completed = [c for c in self.calls if c["status"] != "running"][-100:]
        self.calls = sorted(completed + [c for c in self.calls if c["status"] == "running"], key=lambda c: c["id"])


    @staticmethod
    def signature(name, params):
        return hashlib.sha256((name + json.dumps(params, sort_keys=True, default=str)).encode()).hexdigest()

    @staticmethod
    def preview(value):
        def redact(item):
            if isinstance(item, dict):
                return {str(k): "[redacted]" if any(word in str(k).lower() for word in
                        ("password", "secret", "token", "authorization", "cookie", "api_key", "apikey"))
                        else redact(v) for k, v in item.items()}
            if isinstance(item, list):
                return [redact(v) for v in item]
            return item
        text = json.dumps(redact(value), ensure_ascii=False, indent=2, default=str)
        text = re.sub(r'(?i)(bearer\s+)[^\s"\\]+', r'\1[redacted]', text)
        text = re.sub(r'(https?://)[^/\s@]+@', r'\1[redacted]@', text)
        text = re.sub(r'(?i)([?&](?:token|api_key|key|secret|password)=)[^&\s"\\]+', r'\1[redacted]', text)
        if isinstance(value, str):
            # JSON escaping is useful for redaction but not for a terminal log view.
            text = json.loads(text)
        text = ''.join(c for c in text if c.isprintable() or c == '\n')
        if len(text) > 4000:
            return text[:1000] + '\n… [middle omitted; showing tail] …\n' + text[-2950:]
        return text

    def format_call(self, call):
        elapsed = call["duration"] if call["duration"] is not None else time.monotonic() - call["started"]
        hint = f' {call["hint"]}' if call.get("hint") else ''
        summary = f' · {call["summary"]}' if call.get("summary") else ''
        def block(label, text):
            rows = str(text).splitlines() or ['']
            return '\n'.join((f'  {label:<8}' if i == 0 else ' ' * 10) + row for i, row in enumerate(rows))
        return (f'#{call["id"]} {call["name"]}{hint} · {call["status"]}{summary} · {elapsed:.1f}s\n'
                + block('Input:', call['input']) + '\n' + block('Result:', call['output']))

    def peek_all(self, identifier=None):
        """Every retained call in full, newest last (or one call by id)."""
        if identifier is not None:
            return self.peek(identifier)
        if not self.calls:
            return 'No tool calls yet. Calls appear here, and inline in the transcript, as the agent works.'
        return '\n\n'.join(self.format_call(c) for c in self.calls)

    def peek(self, identifier=None):
        if identifier is not None:
            calls = [c for c in self.calls if c["id"] == identifier]
            if not calls:
                return f'No retained tool call #{identifier}.'
        else:
            calls = sorted([c for c in self.calls if c["status"] != "running"][-5:] +
                           [c for c in self.calls if c["status"] == "running"], key=lambda c: c["id"])
        heading = f'Activity: {self.phase}. Expanded tool output: {"on" if self.expanded else "off"}.'
        return heading + '\n' + ('\n\n'.join(self.format_call(c) for c in calls) if calls else 'No tool calls yet.')

    def toggle(self):
        self.set_inspection(not (self.expanded and self.inspector_kind == 'tools'))

    def open_context(self, view='overview', toggle=False):
        if toggle and self.expanded and self.inspector_kind == 'context':
            self.set_inspection(False)
            return
        self.inspector_kind = 'context'
        self.context_view = view
        self.expanded = True
        self.inspect_offset = 0
        self.follow_tail = False
        if not self.live_inspector and self.context_reader:
            self.write(self.context_reader(view))

    def formatted_toolbar(self):
        lines = self.toolbar().splitlines()
        parts = []
        for index, line in enumerate(lines):
            style = 'class:activity' if index == 0 else 'class:panel-title' if index == 1 else 'class:panel-body'
            if index:
                parts.append(('', '\n'))
            parts.append((style, line))
        return parts

    def llm_started(self, agent, model, messages, tools):
        self.model = clean_label(model)
        self.model_calls += 1
        self.set_phase(f'Waiting for model {self.model} ({messages} messages, {tools} tools available)')

    def llm_finished(self, *args):
        self.set_phase("Processing model response")
