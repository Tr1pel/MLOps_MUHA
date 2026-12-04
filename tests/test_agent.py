"""Ops agent: tools against fake HTTP services and the loop against a scripted LLM (no network)."""

import json
from types import SimpleNamespace

import httpx
import pytest

import agent_platform.agent.__main__ as cli
from agent_platform.agent.config import AgentSettings
from agent_platform.agent.loop import run_turn
from agent_platform.agent.tools import NEEDS_CONFIRMATION, TOOLS, Toolbox


def yes(name, arguments):
    return True


def no(name, arguments):
    return False


class FakeMlflow:
    def __init__(self):
        self.alias_calls = []

    def get_registered_model(self, name):
        return SimpleNamespace(aliases={"champion": "2"})

    def search_model_versions(self, filter_string):
        tags = {"variant": "baseline-gbdt", "test_f1_macro": "0.895"}
        return [
            SimpleNamespace(version="2", tags=tags),
            SimpleNamespace(version="1", tags={}),
        ]

    def set_registered_model_alias(self, name, alias, version):
        self.alias_calls.append((name, alias, version))


def handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if request.url.host == "prometheus":
        query = request.url.params["query"]
        if query == "bad(":
            return httpx.Response(400, json={"status": "error", "error": "parse error"})
        if query == "1":
            return httpx.Response(
                200,
                json={"status": "success", "data": {"resultType": "scalar", "result": [0, "1"]}},
            )
        result = [{"metric": {"queue": "tasks"}, "value": [0, "50"]}]
        data = {"resultType": "vector", "result": result}
        return httpx.Response(200, json={"status": "success", "data": data})
    if request.url.host == "loki":
        streams = [
            {"values": [["1", '{"event": "old"}'], ["3", '{"event": "new"}']]},
            {"values": [["2", "x" * 5000]]},
        ]
        return httpx.Response(200, json={"data": {"result": streams}})
    if request.url.host == "grafana":
        rule = {"name": "В DLQ появились сообщения", "state": "firing", "health": "ok"}
        return httpx.Response(200, json={"data": {"groups": [{"rules": [rule]}]}})
    if request.url.host == "rabbitmq" and request.method == "GET":
        queue = {
            "name": "tasks",
            "messages_ready": 50,
            "messages_unacknowledged": 2,
            "consumers": 1,
            "arguments": {"x-max-length": 50},
        }
        return httpx.Response(200, json=[queue, {"name": "tasks.dlq"}])
    if request.url.host == "rabbitmq" and request.method == "DELETE":
        return httpx.Response(204)
    if path == "/api/v1/tasks" and request.method == "POST":
        if json.loads(request.content)["seed"] == 503:
            return httpx.Response(503, json={"error": "queue_full"}, headers={"Retry-After": "13"})
        return httpx.Response(202, json={"task_id": "abc", "status": "PENDING"})
    if path.startswith("/api/v1/tasks/"):
        result = {"success": True, "steps": 9, "trajectory": [[0, 0]], "obstacles": []}
        return httpx.Response(200, json={"status": "DONE", "result": result})
    raise AssertionError(f"unexpected request {request.method} {request.url}")


@pytest.fixture
def requests_seen():
    return []


@pytest.fixture
def toolbox(requests_seen):
    def recording(request):
        requests_seen.append(request)
        return handler(request)

    return Toolbox(
        AgentSettings(_env_file=None),
        http=httpx.Client(transport=httpx.MockTransport(recording)),
        mlflow_client=FakeMlflow(),
    )


def test_every_declared_tool_has_a_handler_and_actions_are_marked():
    names = {tool["function"]["name"] for tool in TOOLS}
    assert all(hasattr(Toolbox, f"tool_{name}") for name in names)
    assert NEEDS_CONFIRMATION <= names


def test_query_metrics(toolbox):
    result = toolbox.call("query_metrics", '{"query": "up"}', yes)
    assert result == {"series": [{"labels": {"queue": "tasks"}, "value": "50"}], "total": 1}
    assert toolbox.call("query_metrics", '{"query": "1"}', yes) == [0, "1"]
    assert toolbox.call("query_metrics", '{"query": "bad("}', yes) == {"error": "parse error"}


def test_query_logs_builds_logql_and_orders_newest_first(toolbox, requests_seen):
    result = toolbox.call(
        "query_logs",
        '{"service": "worker", "level": "ERROR", "contains": "abc", "limit": 999}',
        yes,
    )
    assert result["logql"] == '{service="worker",level="error"} |= "abc"'
    assert result["lines"][0] == '{"event": "new"}'
    assert len(result["lines"][1]) == 600
    assert requests_seen[-1].url.params["limit"] == "50"
    # Without a service the agent's own console output is excluded.
    assert toolbox.call("query_logs", "{}", yes)["logql"] == '{service=~".+",service!="agent"}'


def test_read_tools(toolbox):
    assert toolbox.call("get_alerts", "", yes)[0]["state"] == "firing"
    queues = toolbox.call("get_queue_state", "{}", yes)
    assert queues[0] == {
        "queue": "tasks",
        "ready": 50,
        "unacked": 2,
        "consumers": 1,
        "max_length": 50,
    }
    assert queues[1]["ready"] == 0
    task = toolbox.call("get_task", '{"task_id": "abc"}', yes)
    assert task["result"] == {"success": True, "steps": 9}
    registry = toolbox.call("get_model_registry", "{}", yes)
    assert [v["version"] for v in registry["versions"]] == [1, 2]
    assert registry["versions"][1]["aliases"] == ["champion"]


def test_submit_task(toolbox):
    accepted = toolbox.call("submit_task", '{"seed": 7}', yes)
    assert accepted == {"http_status": 202, "task_id": "abc", "status": "PENDING"}
    rejected = toolbox.call("submit_task", '{"seed": 503}', yes)
    assert rejected["http_status"] == 503
    assert rejected["retry_after_seconds"] == "13"


def test_destructive_actions_run_only_after_confirmation(toolbox, requests_seen):
    assert "error" in toolbox.call("purge_dlq", "{}", no)
    assert "error" in toolbox.call("promote_model", '{"version": 1}', no)
    assert requests_seen == []
    assert toolbox.mlflow.alias_calls == []

    assert toolbox.call("purge_dlq", "{}", yes) == {"purged": "tasks.dlq"}
    assert requests_seen[-1].method == "DELETE"
    assert requests_seen[-1].url.raw_path == b"/api/queues/%2F/tasks.dlq/contents"
    assert toolbox.call("promote_model", '{"version": 1}', yes)["version"] == 1
    assert toolbox.mlflow.alias_calls == [("fly-policy", "champion", "1")]


def test_bad_calls_return_errors_instead_of_raising(toolbox):
    assert "unknown tool" in toolbox.call("drop_database", "{}", yes)["error"]
    assert "error" in toolbox.call("query_metrics", "not json", yes)
    assert "error" in toolbox.call("query_metrics", "[1]", yes)
    assert "TypeError" in toolbox.call("get_task", "{}", yes)["error"]


def test_default_mlflow_client_is_created_lazily():
    assert Toolbox(AgentSettings(_env_file=None)).mlflow is not None


def reply(content=None, tool_calls=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))]
    )


def tool_call(call_id, name, arguments):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))


class FakeLLM:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs["messages"])))
        return next(self.replies)


def test_loop_runs_tools_and_returns_the_answer(toolbox):
    llm = FakeLLM(
        [
            reply(tool_calls=[tool_call("c1", "get_queue_state", "{}")]),
            reply(content="В очереди 50 задач."),
        ]
    )
    messages = [{"role": "user", "content": "что с очередью?"}]
    seen = []
    answer = run_turn(
        llm, "m", messages, toolbox, yes, lambda name, arguments, result: seen.append(name)
    )
    assert answer == "В очереди 50 задач."
    assert seen == ["get_queue_state"]
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant"]
    assert messages[1]["tool_calls"][0]["id"] == "c1"
    assert messages[2]["tool_call_id"] == "c1"
    assert json.loads(messages[2]["content"])[0]["ready"] == 50
    # The second request already carries the tool result.
    assert llm.requests[1][-1]["role"] == "tool"


def test_loop_stops_at_the_step_limit(toolbox):
    llm = FakeLLM([reply(tool_calls=[tool_call("c", "get_alerts", "{}")]) for _ in range(3)])
    answer = run_turn(llm, "m", [{"role": "user", "content": "?"}], toolbox, yes, max_steps=3)
    assert "лимит" in answer
    assert len(llm.requests) == 3


def test_cli_needs_a_key(monkeypatch, capsys):
    monkeypatch.setattr(cli, "AgentSettings", lambda: AgentSettings(_env_file=None))
    assert cli.main() == 1
    assert "LLM_API_KEY" in capsys.readouterr().out


def test_cli_dialogue(monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "AgentSettings", lambda: AgentSettings(_env_file=None, llm_api_key="k")
    )
    answers = iter(["ok", RuntimeError("gateway down")])

    def fake_run_turn(llm, model, messages, toolbox, confirm, on_tool, max_steps):
        on_tool("get_alerts", "{}", [])
        on_tool("get_task", "{}", {"error": "x"})
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(cli, "run_turn", fake_run_turn)
    questions = iter(["первый", "второй", ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(questions))
    assert cli.main() == 0
    out = capsys.readouterr().out
    assert "агент> ok" in out
    assert "[ok]" in out and "[ошибка]" in out
    assert "Ошибка LLM: RuntimeError: gateway down" in out


def test_cli_confirm_and_exit_on_eof(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt="": "Да ")
    assert cli.confirm("purge_dlq", {}) is True
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    assert cli.confirm("purge_dlq", {}) is False

    monkeypatch.setattr(
        cli, "AgentSettings", lambda: AgentSettings(_env_file=None, llm_api_key="k")
    )

    def eof(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", eof)
    assert cli.main() == 0
