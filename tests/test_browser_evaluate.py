import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fantasma.agents.tool_agent import ToolAgent
from fantasma.agents.tools import create_browser_tools


class BrowserEvaluateParamTests(unittest.IsolatedAsyncioTestCase):
    def _tool(self, session):
        return create_browser_tools(session).get("browser_evaluate")

    def test_js_synonyms_are_remapped(self):
        schema = self._tool(SimpleNamespace(evaluate=AsyncMock())).parameters
        for alias in ("script", "code", "expression", "javascript", "source"):
            self.assertEqual(
                ToolAgent._normalize_params({alias: "document.title"}, schema),
                {"js": "document.title"},
                alias,
            )

    async def test_missing_js_returns_readable_error_not_keyerror(self):
        session = SimpleNamespace(evaluate=AsyncMock())
        tool = self._tool(session)
        result = await tool.handler({})
        self.assertIn("js", result)
        session.evaluate.assert_not_awaited()

    async def test_valid_js_runs(self):
        session = SimpleNamespace(evaluate=AsyncMock(return_value=3))
        result = await self._tool(session).handler({"js": "1+2"})
        session.evaluate.assert_awaited_once_with("1+2")
        self.assertEqual(result, "3")


if __name__ == "__main__":
    unittest.main()
