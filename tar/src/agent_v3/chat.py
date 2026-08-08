"""Multi-turn Gemini chat wrapper with function calling + token tracking.

Wraps google.genai's chats API so each turn returns both the raw response
and the token usage. Includes the same 5-attempt exponential backoff as
the V2 GeminiClient for 503 / rate-limit resilience.
"""
from __future__ import annotations
import time
from dataclasses import dataclass

from google import genai
from google.genai import types

from agent_v3.config import V3CFG, estimate_cost


@dataclass
class TurnResult:
    function_calls: list[types.FunctionCall]
    text: str
    finish_reason: str | None
    tokens_in: int
    tokens_out: int
    cost_usd: float
    latency_s: float


def _extract_token_counts(resp) -> tuple[int, int]:
    """Pull (prompt_tokens, candidates_tokens) from a Gemini response."""
    usage = getattr(resp, "usage_metadata", None)
    if usage is None:
        return 0, 0
    pt = getattr(usage, "prompt_token_count", 0) or 0
    ct = getattr(usage, "candidates_token_count", 0) or 0
    # Thinking tokens (if reported) are billed as output for our cost model
    tt = getattr(usage, "thoughts_token_count", 0) or 0
    return int(pt), int(ct) + int(tt)


def _extract_function_calls(resp) -> list[types.FunctionCall]:
    """Pull all function_call parts from the response."""
    calls: list[types.FunctionCall] = []
    if not resp.candidates:
        return calls
    cand = resp.candidates[0]
    if not getattr(cand, "content", None) or not getattr(cand.content, "parts", None):
        return calls
    for p in cand.content.parts:
        fc = getattr(p, "function_call", None)
        if fc is not None and getattr(fc, "name", None):
            calls.append(fc)
    return calls


def _extract_text(resp) -> str:
    """Concatenate any text parts in the response."""
    out: list[str] = []
    if not resp.candidates:
        return ""
    cand = resp.candidates[0]
    if not getattr(cand, "content", None) or not getattr(cand.content, "parts", None):
        return ""
    for p in cand.content.parts:
        t = getattr(p, "text", None)
        if t:
            out.append(t)
    return "\n".join(out)


def _finish_reason(resp) -> str | None:
    if not resp.candidates:
        return None
    fr = getattr(resp.candidates[0], "finish_reason", None)
    if fr is None:
        return None
    return getattr(fr, "name", str(fr))


class AgentChat:
    """Multi-turn chat session with a fixed tool palette.

    Usage:
        ch = AgentChat(client, model="gemini-2.5-flash",
                       system_instruction="...", tools=ALL_DECLARATIONS,
                       max_output_tokens=512, temperature=0.0)
        turn = ch.send([Part.from_text(...), Part.from_bytes(...)])
        # ... inspect turn.function_calls, run tools ...
        turn = ch.send([Part.from_function_response(name=..., response=...),
                        Part.from_bytes(...)])
    """

    def __init__(
        self,
        client: genai.Client,
        model: str,
        system_instruction: str,
        tool_declarations: list[types.FunctionDeclaration],
        max_output_tokens: int = 512,
        temperature: float = 0.0,
        max_retries: int = 5,
    ):
        self.client = client
        self.model = model
        self.max_retries = max_retries
        self._chat = client.chats.create(
            model=model,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                tools=[types.Tool(function_declarations=tool_declarations)],
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                # Force the model to call exactly ONE tool per turn so we can
                # process its response deterministically. ('AUTO' allows the
                # model to skip tool calls and end the turn, which would stall
                # the loop.)
                tool_config=types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(
                        mode="ANY",
                    ),
                ),
            ),
        )

    def send(self, parts: list[types.Part]) -> TurnResult:
        """Send one turn worth of parts. Returns parsed TurnResult."""
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            t0 = time.time()
            try:
                resp = self._chat.send_message(parts)
                lat = time.time() - t0
                pt, ct = _extract_token_counts(resp)
                cost = estimate_cost(self.model, pt, ct)
                return TurnResult(
                    function_calls=_extract_function_calls(resp),
                    text=_extract_text(resp),
                    finish_reason=_finish_reason(resp),
                    tokens_in=pt,
                    tokens_out=ct,
                    cost_usd=cost,
                    latency_s=lat,
                )
            except Exception as e:
                last_err = e
                if attempt + 1 == self.max_retries:
                    break
                wait = 2 ** attempt
                print(
                    f"[chat.{self.model}] attempt {attempt+1} failed "
                    f"({type(e).__name__}: {str(e)[:200]}); retrying in {wait}s",
                    flush=True,
                )
                time.sleep(wait)
        raise RuntimeError(
            f"Gemini chat {self.model} failed after {self.max_retries} retries: {last_err}"
        ) from last_err
