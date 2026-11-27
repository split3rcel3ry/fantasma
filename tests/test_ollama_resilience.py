"""Ollama timeout failover: analyze() and chat_with_tools() must degrade, not crash."""
import asyncio
import unittest
from unittest.mock import AsyncMock

import httpx

from fantasma.llm.ollama_provider import OllamaProvider


def _provider(chat):
    p = object.__new__(OllamaProvider)
    p.model = 'fake'
    p._timeout = 0.01
    p._num_ctx = 0
    p.client = type('C', (), {'chat': staticmethod(chat)})()
    return p


class AnalyzeFailoverTests(unittest.IsolatedAsyncioTestCase):
    async def test_thinking_timeout_falls_back_to_non_thinking(self):
        calls = []

        async def chat(*, model, messages, options, think, tools=None):
            calls.append(think)
            if think:                       # first attempt: pretend thinking hangs
                raise httpx.ReadTimeout('too slow')
            return {'message': {'content': 'recovered answer'}}

        out = await _provider(chat).analyze('summarize')
        self.assertEqual(out, 'recovered answer')
        self.assertEqual(calls, [True, False])   # retried without thinking

    async def test_total_timeout_returns_empty_not_raises(self):
        async def chat(*, model, messages, options, think, tools=None):
            raise asyncio.TimeoutError()

        out = await _provider(chat).analyze('summarize')
        self.assertEqual(out, '')                # caller degrades to its own summary

    async def test_chat_with_tools_times_out_gracefully(self):
        async def chat(*, model, messages, options, think, tools=None):
            raise httpx.ReadTimeout('slow')

        result = await _provider(chat).chat_with_tools([{'role': 'user', 'content': 'hi'}], [])
        self.assertEqual(result['stop_reason'], 'end_turn')
        self.assertIn('TIMEOUT', result['content'][0]['text'])


if __name__ == '__main__':
    unittest.main()
