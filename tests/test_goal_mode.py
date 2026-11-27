import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from fantasma.agents.interactive import InteractiveSession, parse_duration, parse_goal_command
from fantasma.profiles.loader import load_profile
from fantasma.utils.terminal_markdown import Notice


class FakeAgent:
    """Stands in for the pentester: each execute() is one run."""

    def __init__(self, session, script):
        self.session, self.script, self.runs = session, script, 0
        self.goal_autocontinue = False
        self.goal_deadline = self.goal_spend_cap = None
        self.directives = []
        self._sticky_directives = []
        self._directive_queue = asyncio.Queue()
        self.llm = None
        self._run_stalled = False
        self.history = []
        self.contexts = []
        # By default a run acts on the target; a research-only run sets tool names here.
        self.tool_calls_per_run = [SimpleNamespace(tool_name='http_fetch')]
        self.last_trace = SimpleNamespace(tool_calls=list(self.tool_calls_per_run),
                                          messages=[], final_answer=None, final_message=None, final_reasoning=None)

    def inject_directive(self, text):
        self.directives.append(text)

    async def execute(self, assignment):
        self.runs += 1
        self.contexts.append(assignment.context)
        self.seen_autocontinue = self.goal_autocontinue
        self.last_trace = SimpleNamespace(tool_calls=list(self.tool_calls_per_run),
                                          messages=[], final_answer=None, final_message=None, final_reasoning=None)
        outcome = self.script(self.runs, self.session.goal)
        if isinstance(outcome, Exception):
            return SimpleNamespace(success=False, error=str(outcome), reflection='', data={})
        return SimpleNamespace(success=True, reflection=outcome or f'run {self.runs}', data={})


class PlannerLLM:
    model = 'fake'

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    async def chat_with_tools(self, messages, tools, max_tokens):
        self.prompts.append(messages[0]['content'])
        return {'content': [{'type': 'text', 'text': self.reply}], 'usage': {}}

    def estimate_cost(self, *args):
        return 0.0


class GoalModeCase(unittest.IsolatedAsyncioTestCase):
    def session(self, script=lambda run, goal: None):
        self.output = []
        profile = load_profile('interactive')
        session = InteractiveSession(profile, profile.llm, SimpleNamespace(budget=0), [], self.output.append)
        session.agent = FakeAgent(session, script)
        session.ensure_agent = AsyncMock()
        session.scope = ['shop.example.test']
        session.CHECKIN_WAIT = 0.05
        return session

    def text(self):
        return '\n'.join(map(str, self.output))


class ParsingTests(unittest.TestCase):
    def test_durations_and_options(self):
        self.assertEqual([parse_duration(v) for v in ('90m', '2h', '1h30m', '45s', '30')], [5400, 7200, 5400, 45, 1800])
        for bad in ('soon', '0', '-5', 'h'):
            with self.assertRaises(ValueError):
                parse_duration(bad)
        objective, limits, skip = parse_goal_command('--time 2h --spend $5 --checkin 3 map the login flow')
        self.assertEqual((objective, limits, skip), ('map the login flow', {'checkin': 3, 'time_s': 7200, 'spend': 5.0}, False))
        self.assertEqual(parse_goal_command('--skip-plan --checkin 0 audit x')[1:], ({'checkin': 0}, True))
        self.assertEqual(parse_goal_command('check --time is not an option here')[0], 'check --time is not an option here')
        for bad in ('--time', '--spend abc x', '--checkin many x', '--fast x', '--time 2h'):
            with self.assertRaises(ValueError):
                parse_goal_command(bad)


class PlanningTests(GoalModeCase):
    async def test_plan_waits_for_approval_and_revise_keeps_context(self):
        session = self.session()
        planner = PlannerLLM('Here you go: {"criteria": ["Login endpoint identified", "Rate limiting assessed"], '
                             '"plan": ["Fetch login page", "Send 5 attempts", "Record result"]}')
        session.agent.llm = planner
        await session.handle('/goal set --time 1h check login rate limiting')
        await session.task
        goal = session.goal.data
        self.assertEqual(goal['status'], 'proposed')
        self.assertEqual(goal['criteria'], ['Login endpoint identified', 'Rate limiting assessed'])
        self.assertEqual(goal['limits'], {'checkin': 5, 'time_s': 3600})
        self.assertIn('/goal approve', self.text())
        self.assertIn('shop.example.test', planner.prompts[0])
        self.assertEqual(session.agent.runs, 0)                      # nothing ran before approval
        await session.handle('/goal resume')
        self.assertIn('/goal approve to start', self.text())

        planner.reply = '{"criteria": ["Rate limiting assessed"], "plan": ["Send attempts"]}'
        await session.handle('/goal revise drop the first criterion')
        await session.task
        self.assertIn('drop the first criterion', planner.prompts[1])
        self.assertIn('Login endpoint identified', planner.prompts[1])
        self.assertEqual(session.goal.data['criteria'], ['Rate limiting assessed'])
        self.assertEqual(session.goal.data['limits']['time_s'], 3600)

        session.start_request = Mock()
        await session.handle('/goal approve')
        self.assertEqual(session.goal.data['status'], 'active')
        self.assertTrue(session.start_request.call_args.kwargs['goal'])

    async def test_plan_is_recovered_from_reasoning_when_the_answer_is_empty(self):
        from fantasma.agents.interactive import extract_plan
        self.assertEqual(extract_plan('draft {"criteria": ["a"]} final {"criteria": ["b"], "plan": ["c"]} {"x": 1}'),
                         {'criteria': ['b'], 'plan': ['c']})
        self.assertIsNone(extract_plan('{"criteria": ["cut off'))
        session = self.session()
        planner = PlannerLLM('')
        async def thinking_only(messages, tools, max_tokens):
            return {'content': [], 'thinking': 'Let me draft: {"criteria": ["Find two write-ups"], "plan": ["Search"]}',
                    'usage': {}}
        planner.chat_with_tools = thinking_only
        session.agent.llm = planner
        await session.handle('/goal set find write-ups')
        await session.task
        self.assertEqual(session.goal.data['criteria'], ['Find two write-ups'])

    async def test_planning_failure_offers_skip_plan(self):
        session = self.session()
        session.agent.llm = PlannerLLM('I cannot help with that.')
        await session.handle('/goal set audit the api')
        await session.task
        self.assertIsNone(session.goal.data)
        self.assertIn('/goal set --skip-plan audit the api', self.text())


class LoopTests(GoalModeCase):
    def complete_on(self, run_number):
        def script(run, goal):
            if run == run_number:
                goal.data.update(status='complete', review={'approved': True, 'feedback': 'All criteria evidenced.'})
        return script

    async def test_runs_until_reviewer_accepts_completion(self):
        session = self.session(self.complete_on(3))
        session.goal.create('Assess login', ['Rate limiting assessed'], limits={'checkin': 0})
        session.start_request(session.goal_request(first=True), goal=True)
        await session.task
        self.assertEqual(session.agent.runs, 3)
        self.assertTrue(session.agent.seen_autocontinue)
        self.assertFalse(session.agent.goal_autocontinue)              # reset afterwards
        self.assertEqual(session.goal.data['runs'], 3)
        self.assertGreater(session.goal.data['elapsed_s'], 0)
        self.assertIn('◎ Goal run 2', self.text())
        self.assertIn('Goal complete after 3 runs', self.text())
        self.assertIn('All criteria evidenced.', self.text())

    async def test_stalled_runs_restart_with_fresh_context_then_pause(self):
        session = self.session()
        def script(run, goal):          # every run stalls (model rambles, no step)
            session.agent._run_stalled = True
        session.agent.script = script
        session.goal.create('Assess login', ['x'], limits={'checkin': 0})
        session.start_request(session.goal_request(first=True), goal=True)
        await session.task
        self.assertEqual(session.agent.runs, session.GOAL_MAX_STALLED_RUNS)   # not just one
        self.assertEqual(session.goal.data['status'], 'paused')
        self.assertIn('restarting with a fresh context', self.text())
        self.assertIn(f'{session.GOAL_MAX_STALLED_RUNS} runs in a row made no move against the target', self.text())
        # Each restart must push a different vector, not replay the stuck request.
        self.assertTrue(any('try a DIFFERENT vector' in c for c in session.agent.contexts))

    async def test_research_only_runs_count_as_no_progress_and_push_to_act(self):
        session = self.session()
        session.agent.tool_calls_per_run = [SimpleNamespace(tool_name='web_search')]   # never touches the target
        session.goal.create('Assess login', ['x'], limits={'checkin': 0})
        session.start_request(session.goal_request(first=True), goal=True)
        await session.task
        self.assertEqual(session.agent.runs, session.GOAL_MAX_STALLED_RUNS)
        self.assertEqual(session.goal.data['status'], 'paused')
        self.assertIn('only researched', self.text())
        self.assertIn('no move against the target', self.text())
        self.assertTrue(any('ACT now' in c for c in session.agent.contexts))

    async def test_a_run_that_acts_on_the_target_is_progress(self):
        # Mixing a search with a real action still counts as acting on the target.
        session = self.session(self.complete_on(2))
        session.agent.tool_calls_per_run = [SimpleNamespace(tool_name='web_search'),
                                            SimpleNamespace(tool_name='run_docker_tool')]
        session.goal.create('Assess login', ['x'], limits={'checkin': 0})
        session.start_request(session.goal_request(first=True), goal=True)
        await session.task
        self.assertEqual(session.goal.data['status'], 'complete')

    async def test_stall_recovers_when_a_later_run_makes_progress(self):
        session = self.session()
        def script(run, goal):
            if run < 3:
                session.agent._run_stalled = True   # stall twice
            else:
                session.agent._run_stalled = False   # then make real progress and finish
                goal.data.update(status='complete', review={'approved': True, 'feedback': 'done'})
        session.agent.script = script
        session.goal.create('Assess login', ['x'], limits={'checkin': 0})
        session.start_request(session.goal_request(first=True), goal=True)
        await session.task
        self.assertEqual(session.agent.runs, 3)
        self.assertEqual(session.goal.data['status'], 'complete')     # a stall did not kill the goal

    async def test_failed_run_pauses_goal(self):
        session = self.session(lambda run, goal: RuntimeError('provider down') if run == 2 else None)
        session.goal.create('Assess login', ['x'], limits={'checkin': 0})
        session.start_request(session.goal_request(first=True), goal=True)
        await session.task
        self.assertEqual(session.agent.runs, 2)
        self.assertEqual(session.goal.data['status'], 'paused')
        self.assertIn('Work stopped: provider down', self.text())
        self.assertIn('Goal paused after 2 runs', self.text())

    async def test_time_and_spend_limits_stop_between_runs(self):
        session = self.session()
        session.goal.create('Assess login', ['x'], limits={'checkin': 0, 'time_s': 60})
        session.goal.data['elapsed_s'] = 61
        session.start_request(session.goal_request(first=True), goal=True)
        await session.task
        self.assertEqual(session.agent.runs, 0)
        self.assertIn('Time limit reached', session.goal.data['progress'])

        def spend(run, goal):
            session.cost.add_cost('llm_api', 3.0, detail='fake')
        session = self.session(spend)
        session.goal.create('Assess login', ['x'], limits={'checkin': 0, 'spend': 5})
        session.start_request(session.goal_request(first=True), goal=True)
        await session.task
        self.assertEqual(session.agent.runs, 2)
        self.assertIn('Spend limit reached', session.goal.data['progress'])

    async def test_checkin_continues_by_itself_or_when_steered(self):
        session = self.session(self.complete_on(5))
        session.goal.create('Assess login', ['x'], limits={'checkin': 2})
        session.start_request(session.goal_request(first=True), goal=True)
        await session.task
        self.assertEqual(session.agent.runs, 5)             # check-ins after runs 2 and 4, none after completion
        checkins = [o for o in self.output if 'Check-in after' in str(o)]
        self.assertEqual(len(checkins), 2)
        self.assertEqual(checkins[0].level, 'warning')

        session = self.session(self.complete_on(2))
        session.CHECKIN_WAIT = 30
        session.goal.create('Assess login', ['x'], limits={'checkin': 1})
        session.start_request(session.goal_request(first=True), goal=True)
        for _ in range(200):
            if session.checkin_event is not None:
                break
            await asyncio.sleep(.01)
        await session.handle('focus on the password reset flow')
        self.assertIn('focus on the password reset flow', session.agent.directives)
        await asyncio.wait_for(session.task, 2)                       # did not wait 30s
        self.assertIn('continuing the goal now', self.text())

    async def test_pause_cancels_loop_and_resume_continues(self):
        gate = asyncio.Event()
        session = self.session()
        async def slow(assignment):
            await gate.wait()
        session.agent.execute = slow
        session.goal.create('Assess login', ['x'], limits={'checkin': 0})
        session.start_request(session.goal_request(first=True), goal=True)
        await asyncio.sleep(.05)
        self.assertIn('◎ Goal run 1', session.goal_status())
        await session.handle('/goal pause')
        self.assertEqual(session.goal.data['status'], 'paused')
        self.assertFalse(session.busy)
        self.assertIn('/goal resume', session.goal_status())
        session.start_request = Mock()
        await session.handle('/goal resume')
        self.assertTrue(session.start_request.call_args.kwargs['goal'])


class CompletionInstructionTests(unittest.TestCase):
    """The in-run stall counter must track *consecutive* idle turns, not cumulative."""

    def _agent(self):
        from fantasma.agents.interactive import InteractivePentester
        from fantasma.agents.goal import InvestigationGoal
        a = object.__new__(InteractivePentester)
        a.goal = InvestigationGoal()
        a.goal.create('obj', ['c'], limits={'checkin': 0})
        a.goal.data['status'] = 'active'
        a.goal_idle_turns = 0
        a.goal_max_idle_turns = 3
        a._last_idle_iteration = 0
        a._run_stalled = False
        return a

    def test_three_consecutive_idle_turns_end_the_run_as_stalled(self):
        a = self._agent()
        self.assertIsNotNone(a._completion_instruction(5))   # idle 1 — nudge
        self.assertIsNotNone(a._completion_instruction(6))   # idle 2 — nudge
        self.assertIsNone(a._completion_instruction(7))      # idle 3 — conclude
        self.assertTrue(a._run_stalled)
        self.assertEqual(a.goal.data['status'], 'active')    # goal stays active for a restart

    def test_tool_progress_between_idles_resets_the_counter(self):
        a = self._agent()
        a._completion_instruction(5)                         # idle 1
        a._completion_instruction(6)                         # idle 2 (consecutive)
        # a tool ran at iteration 7, so the next idle lands at 9 — a gap resets the count
        self.assertIsNotNone(a._completion_instruction(9))
        self.assertEqual(a.goal_idle_turns, 1)
        self.assertFalse(a._run_stalled)

    def test_no_active_goal_allows_immediate_conclusion(self):
        a = self._agent()
        a.goal.data['status'] = 'paused'
        self.assertIsNone(a._completion_instruction(5))
        self.assertFalse(a._run_stalled)


class PanelTests(GoalModeCase):
    async def test_panel_and_status_show_criteria_states(self):
        session = self.session()
        session.goal.create('Assess login', ['Endpoint found', 'Rate limit assessed', 'Report written'],
                            plan=['Fetch', 'Probe'], limits={'checkin': 5, 'time_s': 3600})
        await session.goal.update_tool({'status': 'active', 'progress': 'Found /api/login', 'criteria_met': [0, 1]})
        session.goal.data['review'] = {'approved': False, 'feedback': 'Need evidence for 2',
                                       'criteria': [{'index': 0, 'met': True, 'evidence_refs': ['E1']}]}
        panel = session.goal_panel()
        self.assertIn('☑ 1. Endpoint found', panel)
        self.assertIn('◐ 2. Rate limit assessed', panel)
        self.assertIn('☐ 3. Report written', panel)
        self.assertIn('1. Fetch', panel)
        self.assertIn('of 1h00m', panel)
        self.assertIn('Need evidence for 2', panel)
        self.assertIn('1/3 verified (1 claimed)', session.goal_status())
        self.assertIn('/1h00m', session.goal_status())
        self.assertIn('error', await session.goal.update_tool({'status': 'active', 'progress': 'x', 'criteria_met': [7]}))
        self.assertNotIn('claimed', session.goal.briefing())           # bookkeeping stays out of the prompt
        await session.handle('/goal')
        self.assertIn('GOAL · ACTIVE', self.text())

    async def test_active_goal_briefing_carries_attacker_mindset(self):
        session = self.session()
        session.goal.create('Assess login', ['x'], limits={'checkin': 0})
        session.goal.data['status'] = 'active'
        brief = session.goal.briefing()
        self.assertIn('go around it, above it, below it', brief)
        self.assertIn('BLOCKED only when progress needs something that only the user can grant', brief)
        # The mindset is pursuit-only: a paused goal must not read as authorization to keep attacking.
        session.goal.data['status'] = 'paused'
        self.assertNotIn('go around it, above it, below it', session.goal.briefing())

    async def test_empty_panel_explains_goal_mode(self):
        session = self.session()
        self.assertIn('--time 2h', session.goal_panel())
        self.assertIsNone(session.goal_status())
