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
        self.calls.append({"id": self.next_id, "name": name, "status": "running",
                           "signature": self.signature(name, params),
                           "input": self.preview(params), "output": "(pending)",
                           "started": time.monotonic(), "duration": None})
        self.next_id += 1
        # Keep running calls, plus the most recent completed calls.
        completed = [c for c in self.calls if c["status"] != "running"][-100:]
        self.calls = sorted(completed + [c for c in self.calls if c["status"] == "running"], key=lambda c: c["id"])
        if self.expanded and not self.live_inspector:
            self.write(self.format_call(self.calls[-1]))
        self.write(f'  ↳ #{self.calls[-1]["id"]} {tool_label(name, params)}')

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
        entry.update(status=result, duration=call.duration_ms / 1000,
                     output=self.preview(call.error if call.error else call.output))
        self.tools = Counter(c["name"] for c in self.calls if c["status"] == "running")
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
        return (f'#{call["id"]} {call["name"]} · {call["status"]} · {elapsed:.1f}s\n'
                f'  Input: {call["input"]}\n  Result: {call["output"]}')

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
