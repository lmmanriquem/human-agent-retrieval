import json
from typing import Any

from human_agent_retrieval.agent import AgentSettings, build_request, parse_response

SETTINGS = AgentSettings("http://localhost", "m", "system", 1.0, 0.95, 64, "high", 10, 1.0)


def response(message: dict[str, Any], finish_reason: str = "tool_calls") -> dict[str, Any]:
    return {
        "choices": [{"message": message, "finish_reason": finish_reason}],
        "usage": {"completion_tokens": 5},
    }


def call(arguments: str, name: str = "buscar") -> dict[str, Any]:
    return {"function": {"name": name, "arguments": arguments}}


def test_request_carries_the_question_unchanged() -> None:
    request = build_request(SETTINGS, "¿Qué es un átomo?", seed=4)
    assert request["messages"][-1] == {"role": "user", "content": "¿Qué es un átomo?"}
    assert request["seed"] == 4
    assert request["chat_template_kwargs"] == {"reasoning_effort": "high"}


def test_parse_keeps_searches_in_order() -> None:
    calls = [call(json.dumps({"consulta": " uno "})), call(json.dumps({"consulta": "dos"}))]
    turn = parse_response(response({"content": None, "tool_calls": calls}), seconds=2.0)
    assert turn.searches == ("uno", "dos")
    assert turn.answer == ""


def test_parse_ignores_broken_empty_or_unknown_calls() -> None:
    calls = [call("{broken"), call(json.dumps({"consulta": " "})), call("{}", name="other")]
    assert parse_response(response({"tool_calls": calls}), seconds=1.0).searches == ()


def test_parse_reports_an_answer_without_search() -> None:
    turn = parse_response(response({"content": "Lima"}, "stop"), seconds=1.0)
    assert turn.searches == ()
    assert turn.answer == "Lima"
