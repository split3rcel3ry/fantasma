import asyncio
import copy
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from fantasma.agents.interactive import InteractivePentester, InteractiveSession
from fantasma.agents.messaging import MessageBus, TaskAssignment
from fantasma.memory.shared import SharedMemory
from fantasma.profiles.loader import load_profile


class ConversationTests(unittest.IsolatedAsyncioTestCase):
    async def test_plain_answers_return_control_and_history_survives(self):
        class Model:
            supports_tool_use = True
            model = 'fake'
            def __init__(self):
                self.requests = []
            async def chat_with_tools(self, messages, tools, **kwargs):
                self.requests.append(copy.deepcopy(messages))
                return {'content': [{'type': 'text', 'text': 'Ready to help.'}], 'usage': {}}
        model = Model()
        agent = InteractivePentester(agent_id='pentester', bus=MessageBus(), llm=model,
                                     shared_memory=SharedMemory(), methodology=load_profile('interactive').methodology)
        agent.in_scope = []
        agent._allowed_domains = set()
        first = await agent.execute(TaskAssignment(agent_name='pentester', task_type='interactive', context='Explain your approach'))
        self.assertTrue(first.success)
        self.assertEqual(agent.last_trace.iterations, 1)
        second = await agent.execute(TaskAssignment(agent_name='pentester', task_type='interactive', context='What did I ask?'))
        self.assertTrue(second.success)
        self.assertIn('Explain your approach', str(model.requests[1]))
        self.assertIn('Ready to help.', str(model.requests[1]))
        self.assertIn('No target scope', agent._check_scope_claim('http_fetch', {'url': 'http://localhost'}))

    async def test_default_command_selects_interactive_without_lab_construction(self):
        from fantasma.main import build_parser
        from fantasma.commands.full import run
        for flags in ([], ['--profile', 'interactive']):
            with patch('fantasma.agents.interactive.run_interactive', new_callable=AsyncMock) as runner, \
                 patch('fantasma.agents.pipeline.AgentPipeline') as lab:
                await run(build_parser().parse_args(['full', *flags]), None)
                self.assertEqual(runner.call_args.args[0].name, 'interactive')
                lab.assert_not_called()

    async def test_idle_controls_do_not_construct_agent_or_call_provider(self):
        profile = load_profile('interactive')
        output = []
        session = InteractiveSession(profile, profile.llm, SimpleNamespace(targets=None, budget=1), [], output.append)
        with patch('fantasma.agents.interactive.create_llm_for_agent') as factory:
            await session.handle('/scope localhost')
            await session.handle('/status')
            await session.handle('/quit')
            factory.assert_not_called()
        self.assertEqual(session.scope, ['localhost'])
        self.assertIsNone(session.agent)

    async def test_stop_cancels_work_and_next_request_is_possible(self):
        profile = load_profile('interactive')
        session = InteractiveSession(profile, profile.llm, SimpleNamespace(targets=None, budget=1), [], lambda text: None)
        started = asyncio.Event()
        finished = asyncio.Event()
        async def work(text):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                finished.set()
        session.ask = work
        await session.handle('Investigate')
        await started.wait()
        await session.handle('/stop')
        self.assertTrue(finished.is_set())
        self.assertIsNone(session.task)
        await session.handle('Next request')
        await session.handle('/quit')
        self.assertIsNone(session.task)

    async def test_redirect_and_scope_change_while_busy(self):
        profile = load_profile('interactive')
        output = []
        session = InteractiveSession(profile, profile.llm, SimpleNamespace(targets='localhost', budget=1), [], output.append)
        session.agent = Mock()
        session.agent._directive_queue = asyncio.Queue()
        session.agent._sticky_directives = []
        session.task = asyncio.create_task(asyncio.sleep(60))
        await session.handle('Focus on authentication')
        session.agent.inject_directive.assert_called_once_with('Focus on authentication')
        await session.handle('/scope other.test')
        # Scope changes apply live now — no need to /stop the run first.
        self.assertEqual(session.scope, ['other.test'])
        self.assertTrue(any('next tool call' in str(o) for o in output))
        await session.stop()

    async def test_model_switch_live_updates_config_and_agent(self):
        profile = load_profile('interactive')
        session = InteractiveSession(profile, profile.llm, SimpleNamespace(targets=None, budget=1), [], lambda t: None)
        provider_before = session.llm_config.default_worker.provider
        fake = SimpleNamespace(supports_tool_use=True)
        with patch('fantasma.agents.interactive.create_llm_for_agent', return_value=fake):
            # Bare model id keeps the current provider.
            provider, model = session.set_model('qwen/qwen3-vl-plus')
        self.assertEqual(provider, provider_before)
        self.assertEqual(session.llm_config.default_worker.model, 'qwen/qwen3-vl-plus')
        # 'PROVIDER MODEL' switches both, and a live agent gets the new provider.
        session.agent = Mock()
        with patch('fantasma.agents.interactive.create_llm_for_agent', return_value=fake):
            session.set_model('claude claude-sonnet-4-6')
        self.assertEqual((session.llm_config.default_worker.provider, session.llm_config.default_worker.model),
                         ('claude', 'claude-sonnet-4-6'))
        self.assertIs(session.agent.llm, fake)

    async def test_model_switch_rejects_unbuildable_provider_and_keeps_current(self):
        profile = load_profile('interactive')
        session = InteractiveSession(profile, profile.llm, SimpleNamespace(targets=None, budget=1), [], lambda t: None)
        before = session.llm_config.default_worker
        with patch('fantasma.agents.interactive.create_llm_for_agent', return_value=None):
            with self.assertRaises(ValueError):
                session.set_model('openai bogus/model')
        self.assertIs(session.llm_config.default_worker, before)
        # A provider that builds but can't call tools is also rejected.
        with patch('fantasma.agents.interactive.create_llm_for_agent',
                   return_value=SimpleNamespace(supports_tool_use=False)):
            with self.assertRaises(ValueError):
                session.set_model('ollama foundation-sec:8b')
        self.assertIs(session.llm_config.default_worker, before)

    async def test_model_command_shows_then_switches(self):
        profile = load_profile('interactive')
        output = []
        session = InteractiveSession(profile, profile.llm, SimpleNamespace(targets=None, budget=1), [], output.append)
        await session.handle('/model')
        self.assertTrue(any('Model:' in str(o) for o in output))
        with patch('fantasma.agents.interactive.create_llm_for_agent',
                   return_value=SimpleNamespace(supports_tool_use=True)):
            await session.handle('/model openai qwen/qwen3-vl-plus')
        self.assertEqual(session.llm_config.default_worker.model, 'qwen/qwen3-vl-plus')

    async def test_history_turns_pairs_requests_with_final_answers(self):
        history = [
            {'role': 'user', 'content': 'Map the login flow'},
            {'role': 'assistant', 'content': [{'type': 'text', 'text': 'Starting recon.'},
                                              {'type': 'tool_use', 'name': 'http_fetch', 'input': {}}]},
            {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'x', 'content': '200 OK'}]},
            {'role': 'assistant', 'content': 'The login posts to /api/session.'},
            {'role': 'user', 'content': 'Any CSRF protection?'},
            {'role': 'assistant', 'content': 'No CSRF token on that endpoint.'},
        ]
        turns = InteractiveSession._history_turns(history)
        self.assertEqual(turns, [
            ('Map the login flow', 'The login posts to /api/session.'),
            ('Any CSRF protection?', 'No CSRF token on that endpoint.'),
        ])
        # The tool_result user message is not treated as a request.
        self.assertEqual(len(turns), 2)

    async def test_replay_history_renders_recap_and_respects_limits(self):
        profile = load_profile('interactive')
        output = []
        session = InteractiveSession(profile, profile.llm, SimpleNamespace(targets=None, budget=1), [], output.append)
        session.saved_history = []
        for i in range(8):
            session.saved_history += [{'role': 'user', 'content': f'request {i}'},
                                      {'role': 'assistant', 'content': f'answer {i}'}]
        session.replay_history(max_turns=3)
        blob = '\n'.join(str(o) for o in output)
        self.assertIn('Where we left off', blob)
        self.assertIn('8 earlier turns', blob)
        self.assertIn('5 older hidden', blob)
        self.assertIn('request 7', blob)      # most recent shown
        self.assertNotIn('request 4', blob)   # beyond the 3-turn window
        # Nothing to replay on a fresh session.
        output.clear()
        session.saved_history = []
        session.replay_history()
        self.assertEqual(output, [])

    async def test_scope_rejects_ports_and_non_hostnames(self):
        for bad in ('20000', '502', 'iran电力.com', 'a.20000', '10.0.0.0/bad', 'http://x/y'):
            with self.assertRaises(ValueError):
                InteractiveSession.parse_scope(bad)
        self.assertEqual(InteractiveSession.parse_scope('Example.com, *.api.test, 10.0.0.1, localhost'),
                         ['*.api.test', '10.0.0.1', 'example.com', 'localhost'])
        # IPs and CIDR ranges are first-class and canonicalized.
        self.assertEqual(InteractiveSession.parse_scope('10.0.0.5/24, 203.0.113.9, 2001:db8::/32'),
                         ['10.0.0.0/24', '2001:db8::/32', '203.0.113.9'])
