"""An agent behind an OpenAI-compatible server, observed at its first search."""

import json
import time
import urllib.request
from dataclasses import dataclass
from typing import Any

SEARCH_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "buscar",
        "description": "Busca en la Wikipedia en español y devuelve párrafos.",
        "parameters": {
            "type": "object",
            "properties": {"consulta": {"type": "string", "description": "Texto de la búsqueda."}},
            "required": ["consulta"],
        },
    },
}


@dataclass(frozen=True)
class AgentSettings:
    base_url: str
    model: str
    system_prompt: str
    temperature: float
    top_p: float
    top_k: int
    reasoning_effort: str
    max_tokens: int
    timeout_seconds: float


@dataclass(frozen=True)
class FirstTurn:
    """What the agent did when it first saw the question."""

    searches: tuple[str, ...]
    answer: str
    reasoning: str
    finish_reason: str
    completion_tokens: int
    seconds: float


def build_request(settings: AgentSettings, question: str, seed: int) -> dict[str, Any]:
    return {
        "model": settings.model,
        "messages": [
            {"role": "system", "content": settings.system_prompt},
            {"role": "user", "content": question},
        ],
        "tools": [SEARCH_TOOL],
        "tool_choice": "auto",
        "temperature": settings.temperature,
        "top_p": settings.top_p,
        "top_k": settings.top_k,
        "max_tokens": settings.max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"reasoning_effort": settings.reasoning_effort},
    }


def parse_response(response: dict[str, Any], seconds: float) -> FirstTurn:
    choice = response["choices"][0]
    message = choice["message"]
    return FirstTurn(
        searches=tuple(_search_texts(message.get("tool_calls") or [])),
        answer=message.get("content") or "",
        reasoning=message.get("reasoning_content") or "",
        finish_reason=choice["finish_reason"],
        completion_tokens=response["usage"]["completion_tokens"],
        seconds=seconds,
    )


def _search_texts(tool_calls: list[dict[str, Any]]) -> list[str]:
    texts = []
    for call in tool_calls:
        if call["function"]["name"] != SEARCH_TOOL["function"]["name"]:
            continue
        try:
            text = json.loads(call["function"]["arguments"]).get("consulta", "")
        except json.JSONDecodeError:
            continue
        if text.strip():
            texts.append(text.strip())
    return texts


def ask(settings: AgentSettings, question: str, seed: int) -> FirstTurn:
    """Send the question and stop at the agent's first turn: the search is not executed."""
    request = urllib.request.Request(
        f"{settings.base_url}/v1/chat/completions",
        data=json.dumps(build_request(settings, question, seed)).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=settings.timeout_seconds) as reply:
        response = json.load(reply)
    return parse_response(response, time.perf_counter() - started)
