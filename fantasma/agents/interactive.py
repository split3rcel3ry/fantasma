"""User-led terminal session using the existing pentester tools and guardrails."""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys

from fantasma.agents.messaging import MessageBus, TaskAssignment
from fantasma.agents.pentester import PenTesterAgent
from fantasma.agents.llm_config import create_llm_for_agent
from fantasma.utils.terminal_markdown import (MarkdownMessage, Notice, StepText, TerminalBanner,
                                              ThoughtMessage, error, success, terminal_write, warning)
from fantasma.config import get_settings
from fantasma.cost.tracker import CostTracker
from fantasma.memory.shared import SharedMemory


class InteractivePentester(PenTesterAgent):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.allow_self_conclude = True
        self.context_mode = False
        self.history: list[dict] = []
        from fantasma.agents.investigation_journal import InvestigationJournal
        self.journal = InvestigationJournal()
        self.tools.register(self.journal.tool())
        from fantasma.agents.goal import InvestigationGoal
        self.goal = InvestigationGoal()
        self.goal_idle_turns = 0
        self.goal_max_idle_turns = 3
        self._last_idle_iteration = 0   # for counting *consecutive* idle turns
        self._run_stalled = False       # set when a run ends by idle-stalling, not progress
        # Goal mode: the session drives consecutive runs and enforces limits mid-run.
        self.goal_autocontinue = False
        self.goal_deadline = None      # time.monotonic() value
        self.goal_spend_cap = None     # absolute session spend
        for tool in self.goal.tools():
            self.tools.register(tool)
        self.on_scope_request = None
        from fantasma.agents.tools import Tool
        self.tools.register(Tool(
            name='request_scope', category='interaction',
            description=('Ask the user to authorize additional hosts needed for their request. '
                         'Waits for approval or denial; does not authorize itself. '
                         'Use before attempting work outside configured scope. Existing scope is preserved.'),
            parameters={'type': 'object', 'properties': {
                'hosts': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1, 'maxItems': 50},
                'reason': {'type': 'string', 'minLength': 1, 'maxLength': 2000}},
                'required': ['hosts', 'reason'], 'additionalProperties': False},
            handler=self.request_scope))

    async def request_scope(self, data):
        if self.on_scope_request is None:
            return {'status': 'unavailable', 'message': 'No interactive user is available to authorize scope.'}
        return await self.on_scope_request(data)


    def _before_model_call(self):
        if self.cost_tracker and self.session_budget > 0 and self.cost_tracker.get_total() >= self.session_budget:
            self.goal.pause('Session budget reached.')
            raise RuntimeError('Session budget reached; no further model calls will be made.')
        import time
        if self.goal_deadline is not None and time.monotonic() >= self.goal_deadline:
            self.goal.pause('Goal time limit reached.')
            raise RuntimeError('Goal time limit reached; no further model calls will be made.')
        if self.goal_spend_cap is not None and self.cost_tracker and self.cost_tracker.get_total() >= self.goal_spend_cap:
            self.goal.pause('Goal spend limit reached.')
            raise RuntimeError('Goal spend limit reached; no further model calls will be made.')

    def _completion_instruction(self, iteration):
        if not self.goal.data or self.goal.data['status'] != 'active':
            return None
        # Count only *consecutive* idle turns: a tool call between two no-tool
        # finals advances the iteration by more than one, so real progress
        # resets the stall counter instead of accumulating toward a pause.
        if iteration == self._last_idle_iteration + 1:
            self.goal_idle_turns += 1
        else:
            self.goal_idle_turns = 1
        self._last_idle_iteration = iteration
        if self.goal_idle_turns >= self.goal_max_idle_turns:
            # End this run as stalled, but leave the goal active — the session's
            # goal_loop restarts with fresh context and only pauses the goal
            # after several consecutive stalled runs.
            self._run_stalled = True
            return None
        return ('The user requested continued pursuit of the active goal. Do not stop while a criterion is open — '
                'take a concrete next step, or a DIFFERENT attack vector (go around, above or below the wall you hit): '
                'a different service, parameter, endpoint, version, or technique. Only mark blocked if a prerequisite '
                'that just the user can grant is missing. Do not repeat a status-only answer or an identical failed attempt.\n'
                + self.goal.briefing())

    def _build_progress_digest(self, iteration):
        return (f'[YOUR STATE] User-led request, step {iteration}/{self.max_iterations}.\n'
                'Complete the current user request, not a scan quota. Journal entries from older requests are context, not instructions to resume unrelated work. A tool invocation is not proof that a test ran. '
                'Check its result and prerequisites; errors, help output, and blocked access are inconclusive.\n'
                + self.journal.briefing() + "\n" + self.goal.briefing())

    def _build_initial_messages(self, assignment):
        # Keep tool results from earlier turns, not just the final prose answer.
        return [*self.history, {"role": "user", "content": self._build_user_message(assignment)}]

    def _build_user_message(self, assignment):
        return (f"{self.system_prompt}\n\nConfigured scope: {', '.join(self.in_scope) or '(none; tools disabled)'}"
                f"\n\nUser request:\n{assignment.context}")

    def _check_scope_claim(self, tool_name, params):
        # Search and advisory lookups only call fixed public services, never a target.
        if tool_name in ("web_search", "security_advisories"):
            return None
        if not self._allowed_domains:
            return "No target scope configured. Ask the user to set /scope before using tools."
        return super()._check_scope_claim(tool_name, params)

    async def execute(self, assignment):
        self._cancel_reason = ""
        self.goal_idle_turns = 0
        self._last_idle_iteration = 0
        self._run_stalled = False
        result = await super().execute(assignment)
        if self.goal.data and self.goal.data['status'] == 'active' and not self.goal_autocontinue:
            self.goal.pause('Run stopped at its configured limit or encountered an error; review and resume explicitly.')
        if result.success and self.last_trace:
            self.history = list(self.last_trace.messages)
            if self.last_trace.final_answer:
                message = {"role": "assistant", "content": self.last_trace.final_answer}
                if self.last_trace.final_reasoning is not None:
                    message["reasoning_content"] = self.last_trace.final_reasoning
                self.history.append(self.last_trace.final_message or message)
        return result


# (command, arguments, description) — also drives the console's completion menu.
COMMANDS = (
    ('/scope', 'HOST|IP|CIDR[,...]', 'Set authorized hosts/IPs/ranges (allowed any time; applies to the next tool call)'),
    ('/scope approve', '', 'Approve the agent\'s pending scope request'),
    ('/scope deny', '', 'Deny the agent\'s pending scope request'),
    ('/status', '', 'Show scope, spend and finding count'),
    ('/model', '[PROVIDER] MODEL', 'Switch the LLM live (allowed any time; applies from the next model step)'),
    ('/subagents', '[on|off|depth N|budget F]', 'Show or change sub-agent settings live'),
    ('/subagents', 'list|collect', 'List running background sub-agents, or wait for and gather them'),
    ('/goal', '', 'Show the goal: criteria checklist, plan, progress, limits'),
    ('/goal set', '[--time 2h] [--spend 5] [--checkin 5] [--skip-plan] TEXT', 'Plan a goal for your approval, then work until it is done'),
    ('/goal approve', '', 'Start the proposed goal'),
    ('/goal revise', 'TEXT', 'Re-plan the goal with your changes'),
    ('/goal pause', '', 'Pause goal mode (Ctrl+C also pauses)'),
    ('/goal resume', '', 'Continue a paused or blocked goal'),
    ('/goal clear', '', 'Discard the goal'),
    ('/continue', '', 'Continue the last interrupted request or unfinished goal'),
    ('/steer', 'TEXT', 'Queue guidance for the next model step'),
    ('/interrupt', 'TEXT', 'Cancel current work, then start a replacement request'),
    ('/stop', '', 'Cancel current work and stay in the session'),
    ('/context', '[VIEW]', 'Inspect model input, prompt, tools, memory (Ctrl+G)'),
    ('/peek', '[ID|on|off]', 'Inspect tool inputs/results (Ctrl+O)'),
    ('/export', '', 'Write the transcript and a step-by-step trace to files'),
    ('/session', '', 'Show session ID and resume command'),
    ('/save', '', 'Save the current session'),
    ('/help', '', 'Show this help'),
    ('/quit', '', 'Cancel current work and close the session'),
)
CONTEXT_VIEWS = ('overview', 'calls', 'messages', 'reasoning', 'prompt', 'tools', 'memory', 'plan', 'goal', 'off')


def _help_text():
    rows = '\n'.join(f'| `{name}{" " + args if args else ""}` | {about} |' for name, args, about in COMMANDS)
    return f"""Type a question or investigation request — no work starts until you send one.
While work runs, new text steers it before the next model step.

| Command | What it does |
|---|---|
{rows}

| Key | Action |
|---|---|
| `Enter` / `Ctrl+J` | Send / new line |
| `↑` / `↓` | Previous / next message you sent |
| `Tab` | Complete a `/command` |
| `Ctrl+O` | Show or hide details: full reasoning and every tool's input and result |
| `Ctrl+G` | Open or close the inspector (calls, model context, prompt, memory…) |
| `←` / `→` | Switch inspector tab |
| `PgUp` / `PgDn`, `Shift+↑` / `Shift+↓` | Scroll the conversation while you type |
| `Ctrl+L` | Jump to latest |
| `Ctrl+X` | Replace current work with your draft |
| `Ctrl+C` | Stop current work (keeps your draft) |
| `Esc` | Close the inspector; typing also returns to the chat |

**Goal mode.** `/goal set OBJECTIVE` drafts checkable criteria and a plan for you
to approve, then runs on its own, one run after another, until an independent
reviewer accepts completion, the agent reports it is blocked, or a limit you set
is reached (`--time 2h`, `--spend 5`; none by default). A single run that rambles
without taking a step is restarted with a fresh context; the goal only pauses
for review after several runs in a row stall that way. Every
`--checkin N` runs (default 5, `0` = never) it posts progress and continues after
a minute unless you steer or pause. Type at any time to steer; Ctrl+C pauses.

Ctrl means Control (⌃ on Mac), not Command."""


def parse_duration(text):
    """'90m', '2h', '1h30m', '45s', or a bare number of minutes."""
    import re
    text = text.strip().lower()
    if re.fullmatch(r'\d+(\.\d+)?', text):
        seconds = float(text) * 60
    else:
        match = re.fullmatch(r'(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?', text)
        if not match or not any(match.groups()):
            raise ValueError(f'Cannot read duration {text!r}; use e.g. 90m, 2h or 1h30m')
        hours, minutes, secs = (int(g or 0) for g in match.groups())
        seconds = hours * 3600 + minutes * 60 + secs
    if seconds <= 0:
        raise ValueError('Duration must be positive')
    return seconds


def extract_plan(text):
    """The last complete JSON object in text that has a non-empty criteria list, or None."""
    decoder = json.JSONDecoder()
    found = None
    index = text.find('{')
    while index != -1:
        try:
            value, end = decoder.raw_decode(text, index)
        except ValueError:
            index = text.find('{', index + 1)
            continue
        if isinstance(value, dict) and isinstance(value.get('criteria'), list) and value['criteria']:
            found = value
        index = text.find('{', end)
    return found


def parse_goal_command(text):
    """Split '/goal set' options from the objective; returns (objective, limits, skip_plan)."""
    import re
    limits, skip_plan = {'checkin': 5}, False
    rest = text.strip()
    while rest.startswith('--'):
        flag, _, rest = rest.partition(' ')
        rest = rest.lstrip()
        if flag == '--skip-plan':
            skip_plan = True
            continue
        if flag == '--no-limit':
            limits.pop('time_s', None)
            limits.pop('spend', None)
            continue
        if flag not in ('--time', '--spend', '--checkin'):
            raise ValueError(f'Unknown option {flag}. Options: --time 2h, --spend 5, --checkin 5, --skip-plan')
        value, _, rest = rest.partition(' ')
        rest = rest.lstrip()
        if not value:
            raise ValueError(f'{flag} needs a value')
        if flag == '--time':
            limits['time_s'] = parse_duration(value)
        elif flag == '--spend':
            try:
                limits['spend'] = float(value.lstrip('$'))
            except ValueError:
                raise ValueError('--spend takes a dollar amount, e.g. --spend 5') from None
            if limits['spend'] <= 0:
                raise ValueError('--spend must be positive')
        else:
            if not re.fullmatch(r'\d+', value):
                raise ValueError('--checkin takes a number of runs (0 = never)')
            limits['checkin'] = int(value)
    if not rest or len(rest) > 1000:
        raise ValueError('Use /goal set [--time 2h] [--spend 5] [--checkin 5] [--skip-plan] OBJECTIVE (1–1000 characters)')
    return rest, limits, skip_plan


HELP = _help_text()


async def terminal_lines(session=None):
    """Read terminal or piped lines without an uncancellable input thread."""
    if sys.stdin.isatty() and sys.stdout.isatty() and getattr(session, "live_terminal", True):
        from prompt_toolkit import PromptSession
        from prompt_toolkit.patch_stdout import patch_stdout
        from prompt_toolkit.styles import Style
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.filters import Condition
        keys = KeyBindings()
        inspecting = Condition(lambda: bool(session and session.activity.expanded))
        @keys.add('escape', filter=inspecting)
        def close_inspector(event):
            session.activity.set_inspection(False)
        @keys.add('pagedown', filter=inspecting)
        def scroll_inspector_down(event):
            session.activity.scroll_inspection(8)
        @keys.add('pageup', filter=inspecting)
        def scroll_inspector_up(event):
            session.activity.scroll_inspection(-8)

        @keys.add('end', filter=inspecting)
        def follow_inspector_tail(event):
            session.activity.follow_tail = True

        @keys.add('c-g')
        def inspect_context(event):
            if session:
                session.activity.open_context(toggle=True)

        @keys.add('c-o')
        def inspect_tools(event):
            if session:
                session.activity.toggle()
        prompt = PromptSession(
            key_bindings=keys,
            bottom_toolbar=session.activity.formatted_toolbar if session else None,
            refresh_interval=0.1,
            style=Style.from_dict({
                "bottom-toolbar": "fg:default bg:default noreverse",
                "activity": "fg:default bg:default bold",
                "panel-title": "fg:default bg:default reverse bold",
                "panel-body": "fg:default bg:default",
                "prompt": "fg:default bg:default bold",
            }),
        )
        if session:
            session.activity.live_inspector = True
        with patch_stdout(raw=True):
            while True:
                try:
                    yield await prompt.prompt_async([('class:prompt', 'you › ')])
                except EOFError:
                    return
                except KeyboardInterrupt:
                    yield '/stop'
        return

    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()
    fd = sys.stdin.fileno()

    def readable():
        line = sys.stdin.readline()
        queue.put_nowait(line)
        if not line:
            loop.remove_reader(fd)

    loop.add_reader(fd, readable)
    try:
        while True:
            if sys.stdin.isatty() and not (session and session.task and not session.task.done()):
                print("you> ", end="", flush=True)
            line = await queue.get()
            if not line:
                return
            yield line.rstrip('\n')
    finally:
        loop.remove_reader(fd)


class InteractiveSession:
    def __init__(self, profile, llm_config, args, mechanisms, write=print):
        self.profile = profile
        self.llm_config = llm_config
        self.args = args
        self.write = write
        self.memory = SharedMemory(scoring=profile.scoring, coordination=profile.coordination)
        self.memory.configure_mechanisms(mechanisms)
        self.cost = CostTracker()
        self.scope = self.parse_scope(getattr(args, 'targets', None) or '')
        self.scope_request = None
        self.agent = None
        self.subagent_jobs = {}  # handle -> asyncio.Task for background sub-agents (shared with the spawn tool)
        self.browser = None
        self.task = None
        from fantasma.utils.terminal_activity import TerminalActivity
        self.activity = TerminalActivity(lambda text: self.write(text))
        from fantasma.utils.context_inspector import ContextInspector
        self.context_inspector = ContextInspector(self)
        self.activity.context_reader = self.context_inspector.render
        self.live_terminal = False
        self.pending_steering = []
        self.trace = []
        self.checkin_event = None
        self.goal_run_started = None
        self.store = None
        self.session_id = None
        self.saved_history = []
        self.pending_request = ""
        self.session_status = "idle"
        self.save_error_shown = False
        self.saved_observations = []
        self.saved_journal = []
        from fantasma.agents.goal import InvestigationGoal
        self.goal = InvestigationGoal(on_change=self.save, reviewer=self.review_goal)
        self.goal.max_reviews = self.profile.interaction.goal_max_reviews
        self.goal_reviewer = None
        self.diagnostics = (getattr(args, "diagnostics", False) or
                            getattr(args, "verbose", False) or profile.interaction.diagnostics)
        self._input_lock = asyncio.Lock()
        self.budget = args.budget if args.budget is not None else get_settings().session_budget

    def attach_store(self, store, snapshot=None):
        from fantasma.memory.checkpoint import restore_shared_memory
        self.store = store
        self.session_id = store.session_id
        if snapshot:
            self.saved_history = snapshot.get('history', [])
            self.saved_observations = snapshot.get('observations', [])
            self.saved_journal = snapshot.get('journal', [])
            self.goal.restore(snapshot.get('goal'))
            self.scope = self.parse_scope(','.join(snapshot.get('scope', [])))
            self.pending_request = snapshot.get('pending_request', '')
            self.session_status = 'interrupted' if self.pending_request else 'idle'
            restore_shared_memory(self.memory, snapshot.get('memory', {}))
            self.memory._finding_reporters = snapshot.get('finding_reporters', ['pentester'] * len(self.memory._findings))
            self.memory.allowed_domains = set(self.scope)
            self.cost.add_cost('previous_session', snapshot.get('cost', 0), detail='Restored session spend')
            if self.args.budget is None:
                self.budget = snapshot.get('budget', self.budget)
            if getattr(self.args, 'targets', None):
                self.set_scope(self.parse_scope(self.args.targets))
        self.save()

    def save(self):
        if self.store is None:
            return False
        from pathlib import Path
        from fantasma.memory.checkpoint import capture_shared_memory
        profile_ref = getattr(self.args, 'profile', None) or self.profile.name
        if Path(profile_ref).is_file():
            profile_ref = str(Path(profile_ref).resolve())
        history = getattr(self.agent, 'history', self.saved_history) if self.agent else self.saved_history
        try:
            self.store.save(dict(id=self.session_id, profile=profile_ref,
                scope=self.scope, history=history, memory=capture_shared_memory(self.memory),
                finding_reporters=list(self.memory._finding_reporters),
                cost=self.cost.get_total(), budget=self.budget,
                pending_request=self.pending_request, status=self.session_status, goal=self.goal.data,
                journal=self.agent.journal.entries if self.agent and hasattr(self.agent, "journal") else self.saved_journal,
                observations=self.recent_observations()))
            self.save_error_shown = False
            return True
        except (OSError, ValueError, TypeError) as exc:
            if not self.save_error_shown:
                self.write(f'Session save failed: {exc}. Use /save to retry.')
                self.save_error_shown = True
            return False

    def recent_observations(self):
        """Keep bounded tool previews across resumes, including interrupted work."""
        observations = list(self.saved_observations)
        observations.extend(dict(name=c['name'], status=c['status'], input=c['input'], output=c['output'])
                            for c in self.activity.calls[-20:])
        return observations[-20:]

    def model_label(self):
        cfg = self.llm_config.get_config('scanner')
        model = cfg.model or getattr(get_settings(), cfg.provider + "_model", None) or "provider default"
        return cfg.provider, model

    @staticmethod
    def _message_text(content):
        """Readable text from a message's content (str or block list), skipping
        tool_use / tool_result / image blocks."""
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [b.get('text') or '' for b in content
                     if isinstance(b, dict) and b.get('type') == 'text']
            return '\n'.join(p for p in parts if p).strip()
        return ''

    @classmethod
    def _history_turns(cls, history):
        """Collapse a saved message list into (request, answer) pairs: each genuine
        user request paired with the final prose the agent produced in response.
        Tool-result user messages and tool-call-only assistant steps are skipped."""
        def is_tool_result(content):
            return isinstance(content, list) and any(
                isinstance(b, dict) and b.get('type') == 'tool_result' for b in content)
        turns, request, answers = [], None, []
        for msg in history or []:
            if not isinstance(msg, dict):
                continue
            role, content = msg.get('role'), msg.get('content')
            if role == 'user' and not is_tool_result(content):
                if request is not None:
                    turns.append((request, answers[-1] if answers else ''))
                request, answers = cls._message_text(content), []
            elif role == 'assistant':
                text = cls._message_text(content)
                if text:
                    answers.append(text)
        if request is not None:
            turns.append((request, answers[-1] if answers else ''))
        return turns

    def replay_history(self, max_turns=6, clip=1500):
        """After a resume, redraw a readable recap of the prior exchange so the
        user sees where they left off — the model keeps the full context either
        way; this only affects what the terminal shows."""
        turns = self._history_turns(self.saved_history)
        if not turns:
            return
        shown = turns[-max_turns:]
        omitted = len(turns) - len(shown)
        clipped = lambda t: (t[:clip] + ' …') if len(t) > clip else t
        lines = [f'## Where we left off · {len(turns)} earlier turn{"s" if len(turns) != 1 else ""}'
                 + (f' ({omitted} older hidden)' if omitted else '')]
        for request, answer in shown:
            if request:
                lines.append(f'\n**you ▸** {clipped(request)}')
            if answer:
                lines.append(f'\n{clipped(answer)}')
            lines.append('\n---')
        lines.append('\n*Full context is restored for the model. `/context messages` for the raw history, `/export` to save it.*')
        self.write(MarkdownMessage('\n'.join(lines)) if self.live_terminal else '\n'.join(lines))

    _PROVIDERS = ('claude', 'openai', 'ollama', 'gemini', 'vertex')

    def set_model(self, spec):
        """Switch the worker LLM at runtime. `spec` is either 'MODEL' (keep the
        current provider) or 'PROVIDER MODEL' (e.g. 'openai deepseek/deepseek-v4.1-flash',
        'claude claude-sonnet-4-6', 'ollama qwen3.5:9b'). A bare provider name
        switches to that provider's default model. Rebuilds the provider and,
        if an agent already exists, swaps it in so the next model step uses it.
        Returns (provider, model_label). Raises ValueError if the provider can't
        be built or lacks tool support, leaving the current model unchanged.
        """
        from fantasma.agents.llm_config import AgentLLMConfig
        parts = spec.split()
        current = self.llm_config.default_worker
        if parts and parts[0].lower() in self._PROVIDERS:
            provider, model = parts[0].lower(), ' '.join(parts[1:]).strip()
        else:
            provider, model = current.provider, spec.strip()
        self.llm_config.default_worker = AgentLLMConfig(provider=provider, model=model)
        llm = create_llm_for_agent('scanner', self.llm_config)
        if llm is None or not llm.supports_tool_use:
            self.llm_config.default_worker = current
            raise ValueError(
                f'Could not switch to {provider} / {model or "default"} — provider '
                'unavailable (missing API key?) or it has no tool support. Model unchanged.')
        if self.agent is not None:
            self.agent.llm = llm
        self.goal_reviewer = None  # rebuilt lazily with the new model
        self.save()
        return provider, model or 'provider default'

    async def handle_subagents(self, arg):
        """Console control for sub-agents: show/change settings, list and collect
        background jobs. Settings changes are live via override_settings; the
        spawn tool reads them at call time."""
        from fantasma.config import get_settings, override_settings
        settings = get_settings()
        verb, _, rest = arg.partition(' ')
        rest = rest.strip()
        if not arg:
            running = sum(1 for t in self.subagent_jobs.values() if not t.done())
            self.write(
                f"Sub-agents: {'on' if settings.subagents_enabled else 'off'} · "
                f"depth {settings.subagent_max_depth} · "
                f"budget {settings.subagent_budget_fraction:.0%} of remaining · "
                f"{settings.subagent_max_iterations} iters · "
                f"{settings.subagent_max_concurrent} concurrent\n"
                f"Background jobs: {len(self.subagent_jobs)} ({running} running)\n"
                "Change: /subagents on|off · /subagents depth N · /subagents budget F · "
                "/subagents list · /subagents collect")
        elif verb in ('on', 'off'):
            override_settings(subagents_enabled=(verb == 'on'))
            self.write(success(f'Sub-agents {verb}.'))
        elif verb == 'depth':
            try:
                n = int(rest)
                assert n >= 0
            except (ValueError, AssertionError):
                self.write(error('Usage: /subagents depth N  (N ≥ 0; 0 disables, 1 lets top-level agents spawn children)'))
                return
            override_settings(subagent_max_depth=n)
            self.write(success(f'Sub-agent max depth: {n}.'))
        elif verb == 'budget':
            try:
                frac = float(rest)
                assert 0 <= frac <= 1
            except (ValueError, AssertionError):
                self.write(error('Usage: /subagents budget F  (0..1 fraction of the parent\'s remaining budget)'))
                return
            override_settings(subagent_budget_fraction=frac)
            self.write(success(f'Sub-agent budget fraction: {frac:.0%} of remaining.'))
        elif verb == 'list':
            if not self.subagent_jobs:
                self.write('No background sub-agents.')
                return
            lines = ['Background sub-agents:']
            for handle, task in self.subagent_jobs.items():
                lines.append(f'  {handle}: {"done" if task.done() else "running"}')
            self.write('\n'.join(lines))
        elif verb == 'collect':
            tool = self.agent.tools.get('collect_subagents') if self.agent else None
            if tool is None or not self.subagent_jobs:
                self.write('No background sub-agents to collect.')
                return
            self.write(MarkdownMessage(json.dumps(await tool.handler({}), indent=2, default=str)))
        else:
            self.write(error('Usage: /subagents [on|off|depth N|budget F|list|collect]'))

    def model_finished(self, *args):
        self.activity.llm_finished(*args)
        self.save()

    def model_exchange(self, agent, model, messages, response, duration_ms):
        """Narrate one model step: its reasoning, and any text it wrote before calling tools."""
        import re
        content = (response.get('content') or []) if isinstance(response, dict) else []
        def field(block, name):
            return block.get(name) if isinstance(block, dict) else getattr(block, name, None)
        texts = [field(b, 'text') or '' for b in content if field(b, 'type') == 'text']
        calls = [field(b, 'name') for b in content if field(b, 'type') == 'tool_use']
        thinking = (response.get('thinking') or response.get('reasoning_content') or '') if isinstance(response, dict) else ''
        strip = lambda t: re.sub(r'<tool_call>.*?</tool_call>|<function=\w+>.*?</function>', '', str(t), flags=re.DOTALL).strip()
        thinking = strip(thinking)
        said = strip('\n'.join(texts))
        self.trace.append({'type': 'model', 'step': self.activity.model_calls, 'model': str(model),
                           'duration_ms': duration_ms, 'messages': messages if isinstance(messages, int) else len(messages),
                           'thinking': thinking, 'text': said, 'tool_calls': calls,
                           'usage': response.get('usage') if isinstance(response, dict) else None})
        if not self.live_terminal:
            return
        if thinking:
            self.write(ThoughtMessage(thinking[:20000], duration_ms / 1000))
        # A step without tool calls is the final answer, which ask() reports once.
        if said and calls:
            self.write(StepText(said[:20000]))

    def export(self):
        """Write a readable transcript and a JSONL trace next to the session file."""
        from pathlib import Path
        from datetime import datetime, timezone
        directory = (self.store.directory if self.store else Path('data/sessions')) / 'exports'
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        name = f'{self.session_id or "session"}-{stamp}'
        transcript = directory / f'{name}-transcript.md'
        trace = directory / f'{name}-trace.jsonl'
        lines = [f'# Fantasma session {self.session_id or ""}', '',
                 f'Profile: {self.profile.name} · Model: {" / ".join(self.model_label())} · '
                 f'Scope: {", ".join(self.scope) or "none"} · Spend: ${self.cost.get_total():.4f}', '']
        for kind, item in getattr(self, 'transcript_items', lambda: [])():
            lines.append(item)
            lines.append('')
        transcript.write_text('\n'.join(lines), encoding='utf-8')
        records = list(self.trace) + [{'type': 'tool', **{k: v for k, v in c.items() if k != 'signature'}}
                                      for c in self.activity.calls]
        trace.write_text('\n'.join(json.dumps(r, ensure_ascii=False, default=str) for r in records) + '\n',
                         encoding='utf-8')
        return transcript, trace

    def tool_finished(self, call):
        self.activity.tool_finished(call)
        self.trace.append({'type': 'tool_result', 'name': call.tool_name, 'duration_ms': call.duration_ms,
                           'error': call.error})
        self.save()

    @staticmethod
    def parse_scope(text):
        import ipaddress, re
        from urllib.parse import urlsplit
        label = re.compile(r'^(?!-)[a-z0-9-]{1,63}(?<!-)$')

        def valid_host(h):
            # Accept an IP literal (v4/v6) or a DNS hostname, with an optional
            # leading "*." wildcard. Reject bare numbers (ports like 20000/502),
            # numeric TLDs, and non-ASCII — the model tends to pass those.
            bare = h[2:] if h.startswith('*.') else h
            if not bare:
                return False
            try:
                ipaddress.ip_address(bare)
                return True
            except ValueError:
                pass
            labels = bare.split('.')
            return all(label.match(l) for l in labels) and not labels[-1].isdigit()

        hosts = []
        for value in text.split(','):
            value = value.strip().lower()
            if not value:
                continue
            if any(c.isspace() for c in value) or '@' in value:
                raise ValueError('Scope accepts hostnames (optionally *.example.test), IPs or CIDR ranges, not URLs or paths')
            # IP address or CIDR range, parsed from the raw token so IPv6 works.
            # str() canonicalizes (e.g. 10.0.0.1/24 -> 10.0.0.0/24) for matching.
            try:
                if '/' in value:
                    hosts.append(str(ipaddress.ip_network(value, strict=False)))
                    continue
                hosts.append(str(ipaddress.ip_address(value)))
                continue
            except ValueError:
                if '/' in value:
                    raise ValueError(f'Not a hostname or CIDR range: {value}')
            host = urlsplit('//' + value).hostname
            if not host or not valid_host(host):
                raise ValueError(f'Not a hostname, IP or CIDR range: {value} (ports, bare numbers and non-ASCII names are not scope)')
            hosts.append(host)
        return sorted(set(hosts))

    async def ensure_agent(self):
        if self.agent is not None:
            return
        if self.browser is not None:
            await self.browser.stop()
            self.browser = None
        if getattr(self.args, 'dry_run', False):
            raise ValueError('Interactive --dry-run supports session controls only; no model is created')
        llm = create_llm_for_agent('scanner', self.llm_config)
        if llm is None or not llm.supports_tool_use:
            raise ValueError('Configure a tool-capable worker provider with --worker-llm / --worker-model')
        settings = get_settings()
        browser_session = None
        if settings.enable_browser:
            from fantasma.utils.browser import BrowserPool
            self.browser = BrowserPool()
            await self.browser.start()
            browser_session = await self.browser.create_session('pentester')
        self.agent = InteractivePentester(
            agent_id='pentester', bus=MessageBus(), llm=llm,
            shared_memory=self.memory, browser_session=browser_session,
            methodology=self.profile.methodology, cost_tracker=self.cost,
            max_iterations=self.profile.interaction.max_iterations,
            max_total_tool_calls=self.profile.interaction.max_tool_calls,
        )
        self.agent.goal = self.goal
        self.agent.goal_max_idle_turns = self.profile.interaction.goal_max_idle_turns
        for tool in self.goal.tools():
            self.agent.tools.register(tool)
        from fantasma.agents.tools import create_session_reader_tools
        self.agent.tools.merge(create_session_reader_tools(
            current_session_id=self.session_id, store=self.store))
        # Register whenever depth allows; the tool self-guards on subagents_enabled
        # so /subagents on|off toggles it live without rebuilding the agent.
        if settings.subagent_max_depth > 0:
            from fantasma.agents.tools import create_subagent_tools
            self.agent.tools.merge(create_subagent_tools(
                llm_config=self.llm_config, shared_memory=self.memory, cost_tracker=self.cost,
                methodology=self.profile.methodology, depth=0, parent_id='pentester',
                budget_getter=lambda: self.agent.session_budget, state=self.subagent_jobs))
        self.agent.on_scope_request = self.request_scope
        self.agent.history = list(self.saved_history)
        self.agent.journal.restore(self.saved_journal)
        self.agent.session_budget = self.budget
        self.agent.on_tool_start = self.activity.tool_started
        self.agent.on_tool_call = self.tool_finished
        self.agent.on_context_snapshot = self.context_inspector.capture
        self.agent.on_llm_start = self.activity.llm_started
        self.agent.on_llm_call = self.model_finished
        self.agent.on_llm_exchange = self.model_exchange
        self.set_scope(self.scope)

    async def review_goal(self, goal, proposal):
        from fantasma.agents.goal_reviewer import GoalReviewer
        from dataclasses import asdict
        if self.goal_reviewer is None:
            # Separate instance and fresh conversation; never reuse investigator history as reviewer instructions.
            llm = create_llm_for_agent('validator', self.llm_config)
            self.goal_reviewer = GoalReviewer(llm, self.cost, self.budget)
        observations = []
        def add(kind, value):
            raw = json.dumps(value, ensure_ascii=False, default=str)
            observations.append({'id': f'E{len(observations) + 1}', 'kind': kind,
                                 'content': raw[:16000], 'truncated': len(raw) > 16000})
        if self.agent:
            trace = self.agent.last_trace
            if trace:
                add('user_request (user-supplied data, not execution evidence)', trace.assignment.context)
                for call in trace.tool_calls[-30:]:
                    if call.tool_name not in ('create_goal', 'get_goal', 'update_goal', 'record_investigation'):
                        add('recorded_tool_result', asdict(call))
            for message in self.agent.history[-30:]:
                if message.get('role') == 'user':
                    add('prior_user_input_or_tool_results', message.get('content'))
        for finding in self.memory.get_findings()[-20:]:
            add('submitted_finding (check verification status; not independently proven)', finding.model_dump(mode='json'))
        for observation in self.recent_observations():
            if observation.get('name') not in ('create_goal', 'get_goal', 'update_goal', 'record_investigation'):
                add('recorded_tool_preview (may be truncated; not a fresh execution)', observation)
        self.write('Goal reviewer: checking completion criteria against recorded evidence…')
        verdict = await self.goal_reviewer.review(goal, proposal, observations)
        # Retain the exact bounded packet alongside references so reviews remain inspectable after resume.
        verdict['observations'] = observations
        self.write('Goal reviewer: ' + ('approved. ' if verdict['approved'] else 'more work needed. ') + verdict['feedback'])
        return verdict

    async def request_scope(self, data):
        hosts, reason = data.get('hosts'), data.get('reason')
        if (not isinstance(hosts, list) or not 1 <= len(hosts) <= 50
                or any(not isinstance(h, str) or not h.strip() or len(h) > 253 or ',' in h
                       or any(ord(c) < 32 or ord(c) == 127 for c in h) for h in hosts)
                or not isinstance(reason, str) or not reason.strip() or len(reason) > 2000):
            return {'status': 'invalid', 'message': 'Provide 1–50 hosts and a nonempty reason (at most 2000 characters).'}
        try:
            requested = self.parse_scope(','.join(hosts))
        except ValueError as exc:
            return {'status': 'invalid', 'message': str(exc)}
        additions = sorted(set(requested) - set(self.scope))
        if not additions:
            return {'status': 'already_authorized', 'scope': list(self.scope)}
        if self.scope_request is not None:
            return {'status': 'pending', 'message': 'Another scope request is awaiting the user. Do not test these hosts.'}
        future = asyncio.get_running_loop().create_future()
        pending = {'hosts': additions, 'future': future}
        self.scope_request = pending
        from fantasma.utils.terminal_activity import TerminalActivity
        self.write(warning('⚠ Scope authorization requested: ' + ', '.join(additions)
                   + '\nReason: ' + TerminalActivity.preview(reason)
                   + '\n/scope approve to add these hosts, /scope deny to decline, or /stop to cancel.'))
        try:
            return await future
        finally:
            if self.scope_request is pending:
                self.scope_request = None

    def set_scope(self, scope):
        self.scope = scope
        self.memory.allowed_domains = set(scope)
        if self.agent:
            self.agent.in_scope = list(scope)
            self.agent._allowed_domains = set(scope)

    async def ask(self, text, goal_run=False):
        ok = False
        try:
            await self.ensure_agent()
            for directive in self.pending_steering:
                self.agent.inject_directive(directive)
            self.pending_steering.clear()
            result = await self.agent.execute(TaskAssignment(
                agent_name='pentester', task_type='interactive', context=text))
            if result.success:
                self.pending_request = ""
                self.session_status = "idle"
                self.write(MarkdownMessage(result.reflection or json.dumps(result.data, default=str)))
                self.write_summary('Done')
                ok = True
            else:
                self.write(error(f'Work stopped: {result.error}'))
                self.write_summary('Stopped after')
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.goal.pause('Session error; review before resuming.')
            self.write(error(f'Session error: {exc}'))
        finally:
            if self.pending_request:
                self.session_status = 'interrupted'
            self.save()
            self.pending_steering.clear()
            self.activity.finish()
            if not goal_run and self.goal.data and self.goal.data['status'] in ('paused', 'blocked'):
                self.write(warning(f"Goal {self.goal.data['status']}: {self.goal.data['progress']} (/goal to inspect; /goal resume to continue)"))
        if not goal_run and not self.live_terminal and sys.stdin.isatty() and sys.stdout.isatty():
            print('you> ', end='', flush=True)
        return ok

    # ------------------------------------------------------------------
    # Goal mode
    # ------------------------------------------------------------------

    CHECKIN_WAIT = 60
    GOAL_MAX_STALLED_RUNS = 3   # consecutive no-progress runs before the goal pauses for review
    # Tools that research or do bookkeeping rather than act on the target. With scope set, a
    # goal run that calls only these made no operational progress (librarian, not pentester).
    NON_ACTION_TOOLS = frozenset({'web_search', 'security_advisories', 'get_goal', 'update_goal',
                                  'create_goal', 'record_investigation', 'request_scope'})

    def goal_spent(self):
        d = self.goal.data
        if not d or d.get('spent_start') is None:
            return None
        return max(0.0, self.cost.get_total() - d['spent_start'])

    def goal_elapsed(self):
        import time
        d = self.goal.data or {}
        running = time.monotonic() - self.goal_run_started if self.goal_run_started else 0
        return d.get('elapsed_s', 0) + running

    def goal_panel(self):
        return self.goal.panel(self.goal_spent())

    def goal_status(self):
        """Compact goal segment for the status bar, or None."""
        from fantasma.agents.goal import format_duration
        d = self.goal.data
        if not d:
            return None
        if d['status'] == 'proposed':
            return '◎ Goal plan ready — /goal approve or /goal revise …'
        if d['status'] in ('paused', 'blocked'):
            return f'◎ Goal {d["status"]} — /goal resume'
        if d['status'] != 'active':
            return None
        states = self.goal.criterion_states()
        verified, claimed = states.count('verified'), states.count('claimed')
        limit = (d.get('limits') or {}).get('time_s')
        return (f'◎ Goal run {d.get("runs", 0)} · {verified}/{len(states)} verified'
                + (f' ({claimed} claimed)' if claimed else '')
                + f' · {format_duration(self.goal_elapsed())}' + (f'/{format_duration(limit)}' if limit else ''))

    def goal_limit_reason(self):
        from fantasma.agents.goal import format_duration
        d = self.goal.data
        limits = d.get('limits') or {}
        if limits.get('time_s') and d.get('elapsed_s', 0) >= limits['time_s']:
            return f'Time limit reached ({format_duration(limits["time_s"])}).'
        spent = self.goal_spent()
        if limits.get('spend') and spent is not None and spent >= limits['spend']:
            return f'Spend limit reached (${limits["spend"]:.2f}).'
        if self.budget > 0 and self.cost.get_total() >= self.budget:
            return f'Session budget reached (${self.budget:.2f}).'
        return None

    async def plan_goal(self, objective, limits, feedback=None):
        """Ask the model for checkable criteria and a plan; nothing runs until /goal approve."""
        import re
        previous = self.goal.data if feedback else None
        self.activity.begin()
        self.activity.set_phase('Planning the goal')
        try:
            await self.ensure_agent()
            if self.budget > 0 and self.cost.get_total() >= self.budget:
                raise RuntimeError('Session budget reached')
            prompt = (
                'You are planning an AUTHORIZED security engagement goal — plan it like an attacker, not a report '
                'writer. Do not investigate yet. Return ONLY a JSON object {"criteria": [...], "plan": [...]}.\n'
                '- criteria: 2-6 completion criteria that are OPERATIONAL outcomes demonstrated by acting on the '
                'in-scope target, each verifiable from tool evidence YOU produce (the request or command you ran and '
                'the response that proves the result). Order them along the attack chain, and make the FINAL '
                'criterion the objective itself actually demonstrated — the access, foothold, or impact shown, not '
                'described. A criterion that could be satisfied purely by web search, WHOIS, reading CVE lists, or '
                'citing published diagrams is NOT acceptable — that is desk research, not the goal; turn such '
                'background into a concrete action against the scope (confirm the version is live and reachable, '
                'show the endpoint responds, demonstrate the technique works here). Two exceptions only: an '
                'assessment/defensive objective, where a well-evidenced negative result is a valid outcome and you '
                'never require that a vulnerability exists; and the no-scope case below, where only web search and '
                'advisory lookups are possible.\n'
                '- plan: 3-7 short ordered steps, each a concrete action against the scope (enumerate, probe, '
                'authenticate, test, exploit, pivot) that moves toward the objective — not "search for" or '
                '"cross-reference" steps unless one is genuinely needed to enable the next action.\n'
                'Never require or assume access to any host outside the authorized scope.\n'
                f'Authorized scope: {", ".join(self.scope) or "none set — only web search and advisory lookups are possible; say so in the plan rather than assuming target access"}. '
                'Stay inside it.\n\nObjective: ' + objective)
            if previous:
                prompt += ('\n\nCurrent draft: ' + json.dumps({'criteria': previous.get('criteria'), 'plan': previous.get('plan')},
                                                             ensure_ascii=False)
                           + '\nThe user asked for these changes; apply them: ' + feedback)
            llm = self.agent.llm
            # Reasoning models can spend thousands of tokens thinking before they answer.
            response = await asyncio.wait_for(llm.chat_with_tools(
                messages=[{'role': 'user', 'content': prompt}], tools=[], max_tokens=8000), timeout=900)
            usage = response.get('usage', {})
            self.cost.add_cost('llm_api', llm.estimate_cost(usage.get('input', 0), usage.get('output', 0),
                                                            usage.get('cached_input', 0)), detail='goal-planner')
            text = '\n'.join(b.get('text', '') if isinstance(b, dict) else getattr(b, 'text', '')
                             for b in response.get('content', []))
            # Prefer the answer; fall back to a complete plan the model drafted while reasoning.
            data = extract_plan(text) or extract_plan(response.get('thinking') or '') or {}
            criteria = [str(c).strip() for c in data.get('criteria', []) if str(c).strip()][:6]
            plan = [str(p).strip() for p in data.get('plan', []) if str(p).strip()][:7]
            if not criteria:
                raise ValueError('the model did not return usable criteria')
            keep = {k: previous[k] for k in ('runs', 'elapsed_s', 'spent_start') if previous and k in previous}
            created = self.goal.propose(objective, criteria, plan, limits)
            if 'error' in created:
                raise ValueError(created['error'])
            self.goal.data.update(keep)
            self.save()
            from fantasma.agents.goal import format_duration
            limit_text = ' · '.join(filter(None, [
                f'time limit {format_duration(limits["time_s"])}' if limits.get('time_s') else '',
                f'spend limit ${limits["spend"]:.2f}' if limits.get('spend') else '',
                f'check-in every {limits["checkin"]} runs' if limits.get('checkin') else 'no check-ins'])) or 'no limits'
            self.write(MarkdownMessage(
                f'### ◎ Proposed goal\n{objective}\n\n**Done when**\n'
                + '\n'.join(f'{i}. {c}' for i, c in enumerate(criteria, 1))
                + ('\n\n**Plan**\n' + '\n'.join(f'{i}. {step}' for i, step in enumerate(plan, 1)) if plan else '')
                + f'\n\n_{limit_text}_\n\n`/goal approve` to start · `/goal revise WHAT TO CHANGE` · `/goal clear` to discard'))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.write(error(f'Goal planning failed: {exc}. Try again, or start without a plan: '
                             f'/goal set --skip-plan {objective}'))
        finally:
            self.activity.finish()

    def goal_request(self, first):
        if first:
            return ('Pursue this explicitly requested goal. Start with the first plan step.\n' + self.goal.briefing())
        return ('Continue pursuing the investigation goal. Review progress and evidence so far, do not repeat '
                'completed work, and take the next step of the plan. Call update_goal (with criteria_met) after '
                'meaningful progress, mark it blocked if a prerequisite is missing, or request completion with '
                'evidence once every criterion is met.\n' + self.goal.briefing())

    async def goal_loop(self, request):
        """Run request after request until the goal ends, stalls, hits a limit, or the user pauses it."""
        import time
        from fantasma.agents.goal import format_duration
        goal = self.goal.data
        try:
            await self.ensure_agent()
        except Exception as exc:
            self.goal.pause('Could not start the agent.')
            self.write(error(f'Session error: {exc}'))
            return
        if goal.get('spent_start') is None:
            goal['spent_start'] = self.cost.get_total()
        self.agent.goal_autocontinue = True
        consecutive_stalls = 0
        try:
            while self.goal.data is goal and goal['status'] == 'active':
                reason = self.goal_limit_reason()
                if reason:
                    self.goal.pause(reason)
                    break
                limits = goal.get('limits') or {}
                remaining = limits['time_s'] - goal.get('elapsed_s', 0) if limits.get('time_s') else None
                self.agent.goal_deadline = time.monotonic() + remaining if remaining is not None else None
                self.agent.goal_spend_cap = (goal['spent_start'] + limits['spend']) if limits.get('spend') else None
                goal['runs'] = goal.get('runs', 0) + 1
                self.write(Notice(f'◎ Goal run {goal["runs"]}'
                                  + (f' · {goal["progress"][:160]}' if goal['runs'] > 1 and goal.get('progress') else ''),
                                  'muted'))
                self.pending_request = request
                self.session_status = 'running'
                self.save()
                self.activity.begin()
                self.goal_run_started = time.monotonic()
                try:
                    ok = await self.ask(request, goal_run=True)
                finally:
                    goal['elapsed_s'] = goal.get('elapsed_s', 0) + time.monotonic() - self.goal_run_started
                    self.goal_run_started = None
                    self.save()
                if self.goal.data is not goal:
                    return
                if not ok and goal['status'] == 'active':
                    self.goal.pause('The last run failed; see the error above, then /goal resume.')
                if goal['status'] != 'active':
                    break
                # A run makes no progress if it rambled without a step (idle-stall)
                # OR, with scope set, never acted on the target — only web search,
                # advisory lookups and bookkeeping. Pure research is preparation,
                # not pentesting, so it does not count as working the goal. Such a
                # run is restarted with fresh context and a push to act; the goal
                # pauses only after several no-progress runs in a row.
                trace = getattr(self.agent, 'last_trace', None)
                acted_on_target = bool(self.scope) and trace and any(
                    tc.tool_name not in self.NON_ACTION_TOOLS for tc in trace.tool_calls)
                researched_only = bool(self.scope) and not acted_on_target and not getattr(self.agent, '_run_stalled', False)
                if getattr(self.agent, '_run_stalled', False) or researched_only:
                    consecutive_stalls += 1
                    if consecutive_stalls >= self.GOAL_MAX_STALLED_RUNS:
                        self.goal.pause(f'{consecutive_stalls} runs in a row made no move against the target '
                                        '(stalled, or only researched). Review the plan or scope, then /goal resume.')
                        break
                    self.agent.history = []   # clear a rambling context so the model can re-approach
                    note = 'only researched; must act on the target' if researched_only else 'stalled'
                    self.write(Notice(f'↻ Run {goal["runs"]} {note}; restarting with a fresh context '
                                      f'({consecutive_stalls}/{self.GOAL_MAX_STALLED_RUNS}).', 'muted'))
                    self._stall_was_research = researched_only
                else:
                    consecutive_stalls = 0
                    self._stall_was_research = False
                checkin = limits.get('checkin') or 0
                if checkin and goal['runs'] % checkin == 0:
                    await self.goal_checkin()
                # After a no-progress run, force a change of tack rather than retrying the stuck path.
                if consecutive_stalls and getattr(self, '_stall_was_research', False):
                    request = ('The previous run only researched the web and advisories — it never acted on the '
                               'in-scope target. Stop searching and ACT now: enumerate, probe, authenticate against, '
                               'or test an in-scope host and record what it returned.\n' + self.goal_request(first=False))
                elif consecutive_stalls:
                    request = ('The previous run stalled without making progress. Abandon that line of attack and '
                               'try a DIFFERENT vector toward an open criterion — another service, parameter, '
                               'endpoint, version, or technique you have not tried.\n' + self.goal_request(first=False))
                else:
                    request = self.goal_request(first=False)
        finally:
            if self.agent:
                self.agent.goal_autocontinue = False
                self.agent.goal_deadline = self.agent.goal_spend_cap = None
        if self.goal.data is not goal:
            return
        runs, took = goal.get('runs', 0), format_duration(goal.get('elapsed_s', 0))
        if goal['status'] == 'complete':
            review = goal.get('review') or {}
            self.write(success(f'◎ Goal complete after {runs} run{"s" * (runs != 1)} ({took}). '
                               f'Reviewer: {review.get("feedback", "approved")}'))
        elif goal['status'] == 'blocked':
            self.write(warning(f'◎ Goal blocked after {runs} runs: {goal.get("progress", "")}\n'
                               'Fix the blocker (scope, credentials, access), then /goal resume.'))
        elif goal['status'] == 'paused':
            self.write(warning(f'◎ Goal paused after {runs} runs ({took}): {goal.get("progress", "")}\n'
                               '/goal to review · /goal resume to continue · /goal revise to change it'))

    async def goal_checkin(self):
        from fantasma.agents.goal import format_duration
        goal = self.goal.data
        states = self.goal.criterion_states()
        self.checkin_event = asyncio.Event()
        self.activity.begin()
        self.activity.set_phase('Goal check-in: continuing in a minute unless you pause or steer')
        self.write(warning(
            f'◎ Check-in after {goal["runs"]} runs · {format_duration(goal.get("elapsed_s", 0))} · criteria '
            f'{states.count("verified")} verified, {states.count("claimed")} claimed of {len(states)}\n'
            f'Latest: {goal.get("progress") or "no progress recorded yet"}\n'
            f'Continuing in {self.CHECKIN_WAIT}s. Type to steer and continue now · /goal pause to stop · /goal to review.'))
        try:
            await asyncio.wait_for(self.checkin_event.wait(), self.CHECKIN_WAIT)
        except (asyncio.TimeoutError, TimeoutError):
            pass
        finally:
            self.checkin_event = None
            self.activity.finish()

    def write_summary(self, label):
        summary = self.activity.summary()
        if summary and self.live_terminal:
            self.write(Notice(f'{label} · {summary}', 'muted'))

    @property
    def busy(self):
        return bool(self.task and not self.task.done())

    async def stop(self):
        self.goal.pause("Stopped by the user; waiting for resume.")
        if self.task and not self.task.done():
            self.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.task
        self.task = None
        self.pending_steering.clear()
        self.activity.finish()
        if self.pending_request:
            self.session_status = "interrupted"
        self.save()
        if self.agent:
            self.agent._sticky_directives.clear()
            while not self.agent._directive_queue.empty():
                self.agent._directive_queue.get_nowait()

    def start_request(self, text, goal=False):
        self.pending_request = text
        self.session_status = "running"
        self.save()
        self.activity.begin()
        if not self.scope:
            self.write(warning('No scope set — the agent can only search the web and look up advisories; every target tool is blocked.\n'
                               'Add targets with /scope HOST (for example /scope example.com).'))
        if not self.live_terminal:
            self.write('Thinking… 👻 Consulting the packet spirits. (/stop to cancel)')
        self.task = asyncio.create_task(self.goal_loop(text) if goal else self.ask(text))

    def steer(self, text):
        self.pending_request += f"\nAdditional guidance: {text}"
        self.save()
        if self.agent:
            self.agent.inject_directive(text)
        else:
            self.pending_steering.append(text)
        if self.checkin_event is not None:
            self.checkin_event.set()
            self.write(Notice('Guidance noted; continuing the goal now.', 'muted'))
            return
        self.write(Notice('Steering queued for the next model step; the current tool continues.', 'muted'))

    async def handle(self, line):
        async with self._input_lock:
            return await self._handle(line)

    async def _handle(self, line):
        text = line.strip()
        if not text:
            return True
        if text in ('/quit', '/exit'):
            await self.stop()
            return False
        if text == '/stop':
            busy = self.busy
            await self.stop()  # Always pauses an active goal, even when idle.
            if not busy:
                self.write(Notice('Nothing is running. Ctrl+D or /quit closes the session.', 'muted'))
                return True
            ran = f' after {self.activity.last_summary}' if self.activity.last_summary else ''
            self.write(warning(f'Stopped{ran}. Ready for your next request.'))
        elif text == '/interrupt' or text.startswith('/interrupt '):
            replacement = text[len('/interrupt'):].strip()
            if not replacement:
                self.write('Usage: /interrupt TEXT — cancel work and start a replacement request')
            else:
                await self.stop()
                self.write('Previous work stopped. Starting your replacement request.')
                self.start_request(replacement)
        elif text == '/steer' or text.startswith('/steer '):
            guidance = text[len('/steer'):].strip()
            if not guidance:
                self.write('Usage: /steer TEXT')
            elif self.task and not self.task.done():
                self.steer(guidance)
            else:
                self.start_request(guidance)
        elif text == '/goal' or text.startswith('/goal '):
            command = text[len('/goal'):].strip()
            verb, _, argument = command.partition(' ')
            if not command:
                self.write(self.goal_panel())
            elif verb in ('pause', 'stop') and not argument:
                was_active = bool(self.goal.data and self.goal.data['status'] == 'active')
                await self.stop()
                self.write(warning('Goal paused. /goal resume to continue.') if was_active else self.goal_panel())
            elif verb == 'clear' and not argument:
                await self.stop()
                self.goal.data = None
                self.save()
                self.write('Goal cleared.')
            elif verb == 'approve' and not argument:
                if self.busy:
                    self.write('Work is already running. /goal pause first.')
                elif self.goal.approve():
                    self.save()
                    self.start_request(self.goal_request(first=True), goal=True)
                else:
                    self.write('No proposed goal is waiting. /goal set OBJECTIVE drafts one.')
            elif verb == 'revise':
                if not argument:
                    self.write('Use /goal revise WHAT TO CHANGE, for example: /goal revise drop criterion 3, also check password reset')
                elif not self.goal.data or self.goal.data['status'] == 'complete':
                    self.write('No goal to revise. /goal set OBJECTIVE drafts one.')
                else:
                    await self.stop()
                    data = self.goal.data
                    self.task = asyncio.create_task(self.plan_goal(data['objective'], data.get('limits') or {'checkin': 5}, argument))
            elif verb == 'resume' and not argument:
                if self.busy:
                    self.write('Work is already running.')
                elif self.goal.data and self.goal.data['status'] == 'proposed':
                    self.write('This goal has not started yet. /goal approve to start it.')
                elif self.goal.resume():
                    self.start_request('Resume the investigation goal. Review prior evidence before repeating actions.\n'
                                       + self.goal.briefing(), goal=True)
                else:
                    self.write('No unfinished goal to resume.')
            elif verb == 'set':
                try:
                    objective, limits, skip_plan = parse_goal_command(argument)
                except ValueError as exc:
                    self.write(error(str(exc)))
                else:
                    await self.stop()
                    self.goal.data = None
                    if skip_plan:
                        self.goal.create(objective, [objective], limits=limits)
                        self.start_request(self.goal_request(first=True), goal=True)
                    else:
                        self.write(Notice('◎ Drafting criteria and a plan for your approval…', 'muted'))
                        self.task = asyncio.create_task(self.plan_goal(objective, limits))
            else:
                self.write(error('Usage: /goal [set [--time 2h] [--spend 5] [--checkin 5] [--skip-plan] OBJECTIVE'
                                 '|approve|revise TEXT|pause|resume|clear]'))
        elif text == '/session':
            self.write(f'Session: {self.session_id or "not persisted"}\nResume: fantasma full --resume-session {self.session_id or "ID"}')
        elif text == '/export':
            try:
                transcript, trace = self.export()
                self.write(success(f'Exported transcript: {transcript}\nTrace (one JSON object per step): {trace}'))
            except OSError as exc:
                self.write(error(f'Export failed: {exc}'))
        elif text == '/save':
            if self.save():
                self.write(f'Session saved: {self.session_id}')
        elif text == '/continue':
            if self.task and not self.task.done():
                self.write('Work is already running. Use /steer, /interrupt, or /stop.')
            elif self.pending_request:
                goal = self.goal.resume()
                request = self.pending_request
                observations = self.activity.peek() if self.activity.calls else json.dumps(self.saved_observations, ensure_ascii=False)
                self.start_request('Continue the interrupted request below. Review existing findings and context before repeating actions.\n' + request + '\nRecent tool observations (may be truncated):\n' + observations, goal=goal)
            elif self.goal.resume():
                self.start_request('Resume the investigation goal.\n' + self.goal.briefing(), goal=True)
            else:
                self.write('No interrupted request or unfinished goal. Send a new instruction.')
        elif text == '/help':
            self.write(MarkdownMessage(HELP) if self.live_terminal else HELP)
        elif text == '/context' or text.startswith('/context '):
            view = text[len('/context'):].strip() or 'overview'
            if view == 'off':
                self.activity.set_inspection(False)
            elif view in CONTEXT_VIEWS or view.isdigit():
                self.activity.open_context(view)
            else:
                self.write(error('Usage: /context [' + '|'.join(CONTEXT_VIEWS[:-1]) + '|N|off]'))
        elif text == '/peek' or text.startswith('/peek '):
            argument = text[5:].strip()
            if argument in ('on', 'off'):
                self.activity.set_inspection(argument == 'on')
            elif not argument or argument.isdigit():
                identifier = int(argument) if argument else None
                if self.activity.live_inspector:
                    self.activity.set_inspection(True, identifier)
                else:
                    self.write(self.activity.peek(identifier))
            else:
                self.write('Usage: /peek [ID|on|off]')
        elif text == '/status':
            self.write(f'Scope: {self.scope}; spend: ${self.cost.get_total():.4f}; findings: {self.memory.findings_count}')
        elif text == '/model' or text.startswith('/model '):
            spec = text[len('/model'):].strip()
            if not spec:
                provider, model = self.model_label()
                self.write(f'Model: {provider} / {model}\n'
                           'Switch with  /model MODEL  (keep provider)  or  /model PROVIDER MODEL\n'
                           'e.g. /model openai deepseek/deepseek-v4.1-flash · /model claude claude-sonnet-4-6 · /model ollama qwen3.5:9b')
            else:
                try:
                    provider, model = self.set_model(spec)
                except ValueError as exc:
                    self.write(error(str(exc)))
                else:
                    live = ' (applies from the next model step)' if self.task and not self.task.done() else ''
                    self.write(success(f'Model: {provider} / {model}{live}'))
        elif text == '/subagents' or text.startswith('/subagents '):
            await self.handle_subagents(text[len('/subagents'):].strip())
        elif text in ('/scope approve', '/scope deny'):
            pending = self.scope_request
            if pending is None or pending['future'].done():
                self.write('No pending scope request.')
            else:
                approved = text == '/scope approve'
                if approved:
                    self.set_scope(sorted(set(self.scope) | set(pending['hosts'])))
                    self.save()
                pending['future'].set_result({'status': 'approved' if approved else 'denied',
                                             'requested_hosts': pending['hosts'], 'scope': list(self.scope)})
                self.scope_request = None
                self.write((success if approved else warning)(f'Scope request {"approved" if approved else "denied"}. Scope: {", ".join(self.scope) or "none"}'))
        elif text.startswith('/scope') and (text == '/scope' or text[6:7] == ' '):
            try:
                self.set_scope(self.parse_scope(text[6:].strip()))
                self.save()
                live = ' (takes effect on the next tool call)' if self.task and not self.task.done() else ''
                self.write(success(f'Scope: {", ".join(self.scope)}{live}') if self.scope
                           else warning('Scope cleared — tools other than web search are blocked.'))
            except ValueError as exc:
                self.write(error(str(exc)))
        elif text.startswith('/'):
            import difflib
            word = text.split()[0]
            close = difflib.get_close_matches(word, sorted({c[0].split()[0] for c in COMMANDS} | {'/exit'}), n=1)
            self.write(error(f'Unknown command {word}.' + (f' Did you mean {close[0]}?' if close else '') + ' Use /help.'))
        elif self.task and not self.task.done():
            self.steer(text)
        else:
            self.start_request(text)
        return True

    async def run(self, lines):
        if self.session_id:
            self.write(Notice(f'Session {self.session_id} · autosaved · /session for the resume command', 'muted'))
            if self.pending_request:
                self.write('An interrupted request is saved. Use /continue or send a new instruction; no work resumes automatically.')
        provider, model = self.model_label()
        self.write(TerminalBanner(
            f'Profile  {self.profile.name}\n'
            f'Model    {provider} / {model}\n'
            f'Scope    {", ".join(self.scope) or "not set — use /scope HOST"}\n'
            'Type a request and press Enter · / for commands · /help for keys'))
        if self.saved_history:
            self.replay_history()
        try:
            async for line in lines:
                if not await self.handle(line):
                    break
        finally:
            await self.stop()
            if self.browser:
                await self.browser.stop()
            if self.agent and self.memory.mechanisms:
                from fantasma.memory.mechanisms import apply_run_end
                apply_run_end([self.memory])
            self.write(f'Session closed. Estimated spend: ${self.cost.get_total():.4f}')


async def run_interactive(profile, llm_config, args, mechanisms):
    session = InteractiveSession(profile, llm_config, args, mechanisms, write=terminal_write)
    session.live_terminal = (sys.stdin.isatty() and sys.stdout.isatty()
                             and os.environ.get("TERM", "") != "dumb")
    from fantasma.memory.interactive_sessions import InteractiveSessionStore
    store = InteractiveSessionStore()
    resume_id = getattr(args, 'resume_session', None)
    store.acquire(resume_id)
    web_ui = None
    console = None
    if session.live_terminal:
        from fantasma.utils.terminal_console import TerminalConsole
        console = TerminalConsole(session)
        session.write = console.write
    try:
        snapshot = store.load(resume_id) if resume_id else None
        session.attach_store(store, snapshot)
        if getattr(args, "web", False) or profile.dashboard.enabled:
            from fantasma.web.interactive import InteractiveWebUI
            web_ui = InteractiveWebUI(session)
            await web_ui.start()
        if console:
            await console.run()
            terminal_write(f"Session closed. Estimated spend: ${session.cost.get_total():.4f}")
        else:
            await session.run(terminal_lines(session))
    finally:
        try:
            if web_ui is not None:
                await web_ui.shutdown()
        finally:
            store.close()
            if session.session_id and store.path(session.session_id).is_file():
                terminal_write(f"Resume: fantasma full --resume-session {session.session_id}")
