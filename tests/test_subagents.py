import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import fantasma.agents.llm_config as llm_config
from fantasma.agents.tools import create_subagent_tools
from fantasma.config import override_settings
from fantasma.memory.shared import SharedMemory


class _FakeCost:
    def __init__(self, total=0.0):
        self._t = total

    def get_total(self):
        return self._t

    def add_cost(self, *a, **k):
        pass


async def _reply(**kwargs):
    return {"content": [{"type": "text", "text": "Checked the endpoint; nothing found."}], "usage": {}}


def _fake_llm(role, cfg):
    return SimpleNamespace(supports_tool_use=True, model="fixture", retain_thinking=False,
                           chat_with_tools=AsyncMock(side_effect=_reply))


class SubagentToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._orig = llm_config.create_llm_for_agent
        llm_config.create_llm_for_agent = _fake_llm
        override_settings(subagents_enabled=True, subagent_max_depth=1,
                          subagent_budget_fraction=0.25, subagent_max_iterations=5,
                          subagent_max_concurrent=2, session_budget=10.0)

    def tearDown(self):
        llm_config.create_llm_for_agent = self._orig
        override_settings(subagents_enabled=True, subagent_max_depth=1)

    def _registry(self, depth=0, cost_total=0.0):
        sm = SharedMemory()
        sm.allowed_domains = {"127.0.0.1"}
        return create_subagent_tools(llm_config={}, shared_memory=sm, cost_tracker=_FakeCost(cost_total),
                                     depth=depth, parent_id="pentester", budget_getter=lambda: 10.0)

    async def test_sync_spawn_runs_to_completion(self):
        reg = self._registry()
        out = await reg.get("spawn_subagent").handler({"task": "enumerate", "target": "127.0.0.1", "wait": True})
        self.assertTrue(out["success"])
        self.assertIn("nothing found", out["summary"])

    async def test_async_spawn_then_collect(self):
        reg = self._registry()
        handle = await reg.get("spawn_subagent").handler({"task": "verify idor", "wait": False})
        self.assertEqual(handle["status"], "running")
        collected = await reg.get("collect_subagents").handler({})
        self.assertEqual(len(collected), 1)
        self.assertTrue(collected[0]["success"])
        # Nothing left to collect afterwards.
        self.assertIsInstance(await reg.get("collect_subagents").handler({}), str)

    async def test_depth_cap_refuses(self):
        reg = self._registry(depth=1)  # max_depth is 1
        out = await reg.get("spawn_subagent").handler({"task": "x"})
        self.assertIn("depth limit", out)

    async def test_budget_guard(self):
        reg = self._registry(cost_total=10.0)  # budget fully spent
        out = await reg.get("spawn_subagent").handler({"task": "x"})
        self.assertIn("No budget", out)

    async def test_disabled_flag(self):
        override_settings(subagents_enabled=False)
        reg = self._registry()
        out = await reg.get("spawn_subagent").handler({"task": "x"})
        self.assertIn("disabled", out)

    async def test_requires_task(self):
        reg = self._registry()
        out = await reg.get("spawn_subagent").handler({"task": "   "})
        self.assertIn("needs a 'task'", out)


if __name__ == "__main__":
    unittest.main()
