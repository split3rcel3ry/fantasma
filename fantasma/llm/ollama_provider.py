"""Ollama local LLM provider."""

import asyncio
import json
import logging
import re
from uuid import uuid4

import httpx
import ollama

from fantasma.config import get_settings
from fantasma.llm.base import LLMProvider

logger = logging.getLogger(__name__)
wire = logging.getLogger("llm.wire")


class OllamaProvider(LLMProvider):
    """Local Ollama LLM provider."""

    def __init__(self, base_url: str | None = None):
        settings = get_settings()
        timeout_sec = settings.ollama_timeout or 300
        self._timeout = timeout_sec
        # The httpx read ceiling is deliberately generous: per-attempt limits
        # (asyncio.wait_for below) govern failover, so a slow think=False pass
        # over a large context is not cut short by the transport.
        self.client = ollama.AsyncClient(
            host=base_url or settings.ollama_base_url,
            timeout=httpx.Timeout(timeout_sec * 3, connect=30.0),
        )
        self.model = settings.ollama_model
        self.base_url = base_url or settings.ollama_base_url
        self._num_ctx = settings.ollama_num_ctx

    def _build_options(self, num_predict: int = 4096) -> dict:
        """Build Ollama options dict with num_predict and optional num_ctx."""
        opts: dict = {"num_predict": num_predict}
        if self._num_ctx > 0:
            opts["num_ctx"] = self._num_ctx
        return opts

    async def _chat(self, *, messages, num_predict, think, timeout, tools=None):
        """One Ollama chat call bounded by a per-attempt timeout.

        A per-call ``asyncio.wait_for`` lets a stalled think=True pass fail over
        to the faster think=False retry quickly, instead of blocking on the
        transport's (much larger) read ceiling.
        """
        kwargs = dict(
            model=self.model,
            messages=messages,
            options=self._build_options(num_predict),
            think=think,
        )
        if tools is not None:
            kwargs["tools"] = tools
        return await asyncio.wait_for(self.client.chat(**kwargs), timeout=timeout)

    async def analyze(self, prompt: str, context: str = "") -> str:
        full_prompt = f"Context:\n{context}\n\n{prompt}" if context else prompt
        messages = [{"role": "user", "content": full_prompt}]
        # Mirror chat_with_tools: try thinking first, then fall back to a faster
        # non-thinking pass, and never raise — reflection/report callers degrade
        # to their own summaries on an empty return rather than crashing.
        attempts = [
            {"think": True,  "timeout": self._timeout},
            {"think": False, "timeout": self._timeout * 2},
        ]
        last_err = None
        for i, attempt in enumerate(attempts):
            try:
                response = await self._chat(
                    messages=messages, num_predict=4096,
                    think=attempt["think"], timeout=attempt["timeout"],
                )
                msg = response["message"]
                if hasattr(msg, "model_dump"):
                    msg = msg.model_dump(exclude_none=True)
                return msg.get("content", "") or ""
            except (httpx.TimeoutException, asyncio.TimeoutError) as e:
                last_err = e
                if i < len(attempts) - 1:
                    logger.warning(
                        "Ollama analyze timeout (attempt %d/%d, think=%s) — retrying with think=False",
                        i + 1, len(attempts), attempt["think"],
                    )
                    continue
            except ollama.ResponseError as e:
                last_err = e
                logger.warning("Ollama analyze ResponseError: %s", e)
                break
        logger.error("Ollama analyze gave up after %d attempts: %s", len(attempts), last_err)
        return ""

    async def generate_report(self, prompt: str) -> str:
        return await self.analyze(prompt)

    def estimate_cost(
        self, input_tokens: int, output_tokens: int, cached_input_tokens: int = 0
    ) -> float:
        return 0.0  # Local inference is free

    @property
    def session_cost(self) -> float:
        return 0.0

    @property
    def supports_tool_use(self) -> bool:
        return True

    async def chat_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        max_tokens: int = 4096,
    ) -> dict:
        # Convert tool schemas to Ollama format
        ollama_tools = [self._convert_tool_schema(t) for t in tools]
        # Normalize messages: Ollama expects string content + tool_calls,
        # but the agentic loop stores Anthropic-style content block lists.
        normalized = self._normalize_messages_for_ollama(messages)

        # Wire debug: log outgoing request
        self._wire_log_request(normalized, ollama_tools)

        # Progressive retry strategy on timeout:
        #   1) think=True,  full num_predict  — best quality
        #   2) think=False, halved num_predict — much faster
        #   3) give up, return error to agent loop
        attempts = [
            {"think": True,  "num_predict": max_tokens,      "timeout": self._timeout},
            {"think": False, "num_predict": max_tokens // 2, "timeout": self._timeout * 2},
        ]

        last_err = None
        for i, attempt in enumerate(attempts):
            try:
                response = await self._chat(
                    messages=normalized,
                    tools=ollama_tools,
                    num_predict=attempt["num_predict"],
                    think=attempt["think"],
                    timeout=attempt["timeout"],
                )
                result = self._parse_chat_response(response)
                self._wire_log_response(result)
                return result
            except (httpx.TimeoutException, asyncio.TimeoutError) as e:
                last_err = e
                if i < len(attempts) - 1:
                    next_a = attempts[i + 1]
                    logger.warning(
                        "Ollama timeout (attempt %d/%d, think=%s) — retrying with think=%s, num_predict=%d",
                        i + 1, len(attempts), attempt["think"],
                        next_a["think"], next_a["num_predict"],
                    )
                continue
            except ollama.ResponseError as e:
                last_err = e
                if i < len(attempts) - 1:
                    next_a = attempts[i + 1]
                    logger.warning(
                        "Ollama ResponseError (attempt %d/%d): %s — retrying with think=%s",
                        i + 1, len(attempts), e, next_a["think"],
                    )
                    continue
                logger.warning("Ollama ResponseError (all attempts failed): %s", e)
                return {
                    "content": [{"type": "text", "text": f"[Tool call failed: {e}. Call a tool now.]"}],
                    "thinking": "",
                    "stop_reason": "end_turn",
                    "usage": {"input": 0, "output": 0},
                }

        # All attempts timed out
        logger.error("Ollama timed out on all %d attempts: %s", len(attempts), last_err)
        return {
            "content": [{"type": "text", "text": "[TIMEOUT] LLM timed out even without thinking. Context is too large — compress and retry."}],
            "thinking": "",
            "stop_reason": "end_turn",
            "usage": {"input": 0, "output": 0},
        }

    def _parse_chat_response(self, response: dict) -> dict:
        """Parse an Ollama chat response into the standard agent format."""
        msg = response["message"]
        # ollama>=0.4 returns pydantic Message objects; normalize to a plain dict
        if hasattr(msg, "model_dump"):
            msg = msg.model_dump(exclude_none=True)
        thinking = msg.get("thinking", "") or ""
        content = []
        raw_text = msg.get("content", "") or ""
        # Strip raw <tool_call> XML that some models echo alongside real tool_calls
        if msg.get("tool_calls") and raw_text:
            raw_text = re.sub(
                r"<tool_call>.*?</tool_call>", "", raw_text, flags=re.DOTALL
            ).strip()
        if raw_text:
            content.append({"type": "text", "text": raw_text})
        tool_calls = msg.get("tool_calls") or []
        for tc in tool_calls:
            content.append({
                "type": "tool_use",
                "id": uuid4().hex[:12],
                "name": tc["function"]["name"],
                "input": tc["function"]["arguments"],
            })
        return {
            "content": content,
            "thinking": thinking,
            # Replay the assistant's content and tool calls, but NOT its thinking.
            # Qwen3/DeepSeek-style local reasoning models treat <think> as
            # ephemeral: feeding a prior turn's chain-of-thought back makes them
            # re-derive and repeat it. State lives in the tool results already in
            # context, not in replayed reasoning. (thinking is still surfaced live
            # to the UI via the "thinking" field above.)
            "history": {k: v for k, v in msg.items() if k in ("content", "tool_calls")} if thinking else None,
            "stop_reason": "tool_use" if tool_calls else "end_turn",
            "usage": {"input": 0, "output": 0},
        }

    def _wire_log_request(self, messages: list[dict], tools: list[dict]) -> None:
        """Log the full outgoing request to the wire debug log."""
        lines = [f">>> REQUEST to {self.model} | {len(messages)} msgs | {len(tools)} tools"]
        for i, m in enumerate(messages):
            role = m.get("role", "?")
            content = m.get("content", "")
            tcs = m.get("tool_calls")
            tc_info = f" + {len(tcs)} tool_calls" if tcs else ""
            preview = (str(content) or "")[:300]
            if len(str(content or "")) > 300:
                preview += "..."
            lines.append(f"  [{i}] {role}{tc_info}: {preview}")
            if tcs:
                for tc in tcs:
                    fn = tc.get("function", {})
                    lines.append(f"       -> {fn.get('name', '?')}({json.dumps(fn.get('arguments', ''))[:100]})")
        wire.debug("\n".join(lines))

    def _wire_log_response(self, result: dict) -> None:
        """Log the full incoming response to the wire debug log."""
        lines = [f"<<< RESPONSE from {self.model} | stop={result.get('stop_reason')} | usage={result.get('usage')}"]
        for block in result.get("content", []):
            if block.get("type") == "text":
                text = block.get("text", "")[:500]
                if len(block.get("text", "")) > 500:
                    text += "..."
                lines.append(f"  text: {text}")
            elif block.get("type") == "tool_use":
                args_str = json.dumps(block.get("input", {}))[:200]
                lines.append(f"  tool_use: {block.get('name', '?')}({args_str})")
        thinking = result.get("thinking", "")
        if thinking:
            lines.append(f"  thinking: {thinking[:300]}{'...' if len(thinking) > 300 else ''}")
        wire.debug("\n".join(lines))

    @staticmethod
    def _normalize_messages_for_ollama(messages: list[dict]) -> list[dict]:
        """Convert Anthropic-style messages to Ollama's expected format.

        Ollama expects:
          - assistant messages: content=str, tool_calls=[{function:{name,arguments}}]
          - user messages with tool results: role="tool", content=str
        The agentic loop stores:
          - assistant content as a list of {type:text/tool_use} blocks
          - tool results as user messages with list of {type:tool_result} dicts
        """
        normalized = []
        for msg in messages:
            payload = msg.get("_provider_history")
            content = msg.get("content")

            # Already a plain string — pass through
            if isinstance(content, str):
                normalized.append({k: v for k, v in msg.items() if k != "_provider_history"})
                continue

            # List of content blocks (Anthropic format)
            if isinstance(content, list) and len(content) > 0:
                first = content[0]

                # Check if these are tool_result blocks (user role)
                is_tool_result = False
                if isinstance(first, dict) and first.get("type") == "tool_result":
                    is_tool_result = True
                elif hasattr(first, "type") and getattr(first, "type") == "tool_result":
                    is_tool_result = True

                if is_tool_result:
                    # Convert each tool_result into a separate "tool" message
                    for block in content:
                        if isinstance(block, dict):
                            normalized.append({
                                "role": "tool",
                                "content": str(block.get("content", "")),
                            })
                        else:
                            normalized.append({
                                "role": "tool",
                                "content": str(getattr(block, "content", "")),
                            })
                    continue

                # Assistant message with text + tool_use blocks
                text_parts = []
                tool_calls = []
                for block in content:
                    if isinstance(block, dict):
                        if block.get("type") == "text":
                            text_parts.append(block.get("text", ""))
                        elif block.get("type") == "tool_use":
                            tool_calls.append({
                                "function": {
                                    "name": block["name"],
                                    "arguments": block.get("input", {}),
                                },
                            })
                    else:
                        btype = getattr(block, "type", None)
                        if btype == "text":
                            text_parts.append(getattr(block, "text", ""))
                        elif btype == "tool_use":
                            tool_calls.append({
                                "function": {
                                    "name": block.name,
                                    "arguments": getattr(block, "input", {}),
                                },
                            })

                out = {
                    "role": msg.get("role", "assistant"),
                    "content": "\n".join(text_parts),
                }
                if tool_calls:
                    out["tool_calls"] = tool_calls
                normalized.append(out)
                continue

            # Fallback — pass through
            normalized.append({k: v for k, v in msg.items() if k != "_provider_history"})

        assistants = iter(m for m in normalized if m.get("role") == "assistant")
        for msg in messages:
            if msg.get("role") != "assistant":
                continue
            out = next(assistants, None)
            payload = msg.get("_provider_history")
            if out is not None and payload and payload["provider"] == "OllamaProvider":
                out.update({k: v for k, v in payload["data"].items() if k != "tool_calls"})
        return normalized

    @staticmethod
    def _convert_tool_schema(tool: dict) -> dict:
        """Convert Anthropic-style tool schema to Ollama format."""
        return {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool.get("input_schema", {}),
            },
        }
