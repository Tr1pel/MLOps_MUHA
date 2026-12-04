"""The agent's tools: the complete list of what the LLM can read and change.

Every tool is one HTTP call to a service that already exists in the stack. There is no shell,
no SQL and no arbitrary URL. A failing tool returns ``{"error": ...}`` to the model instead of
raising, so one service being down does not end the conversation.
"""

import json
import time
from collections.abc import Callable
from typing import Any

import httpx

from agent_platform.agent.config import AgentSettings
from mlflow import MlflowClient

# Caps on what one tool result may put into the model's context.
MAX_SERIES = 50
MAX_LOG_LINES = 50
MAX_LOG_LINE_CHARS = 600

# Tools that change state irreversibly: run only after the human says yes.
NEEDS_CONFIRMATION = {"purge_dlq", "promote_model"}

Confirm = Callable[[str, dict], bool]


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


TOOLS = [
    _tool(
        "query_metrics",
        "Выполнить мгновенный PromQL-запрос в Prometheus. Для счётчиков используй rate(...[1m]).",
        {"query": {"type": "string", "description": "PromQL-выражение"}},
        ["query"],
    ),
    _tool(
        "query_logs",
        "Получить последние записи логов из Loki (JSON-строки), новые сверху.",
        {
            "service": {
                "type": "string",
                "description": "api, worker, source или имя сервиса Compose; без него — все",
            },
            "level": {"type": "string", "enum": ["debug", "info", "warning", "error", "critical"]},
            "contains": {
                "type": "string",
                "description": "подстрока для поиска: task_id, trace_id, имя события",
            },
            "minutes": {"type": "integer", "description": "глубина поиска, по умолчанию 15"},
            "limit": {"type": "integer", "description": "число строк, по умолчанию 20"},
        },
        [],
    ),
    _tool("get_alerts", "Состояние правил алертов Grafana (inactive, pending, firing).", {}, []),
    _tool(
        "get_queue_state",
        "Очереди RabbitMQ: сообщений готово, не подтверждено, число потребителей.",
        {},
        [],
    ),
    _tool(
        "get_task",
        "Статус и результат задачи по её task_id (UUID).",
        {"task_id": {"type": "string"}},
        ["task_id"],
    ),
    _tool(
        "get_model_registry",
        "Версии модели в MLflow Model Registry, их метрики и alias (champion).",
        {},
        [],
    ),
    _tool(
        "submit_task",
        "ДЕЙСТВИЕ: поставить в очередь один эпизод (POST /api/v1/tasks).",
        {
            "seed": {"type": "integer", "description": "seed мира, от 0"},
            "max_steps": {"type": "integer", "description": "лимит шагов, по умолчанию 50"},
        },
        ["seed"],
    ),
    _tool(
        "purge_dlq",
        "ДЕЙСТВИЕ: удалить все сообщения из dead-letter очереди. Необратимо, "
        "пользователь подтверждает сам.",
        {},
        [],
    ),
    _tool(
        "promote_model",
        "ДЕЙСТВИЕ: переключить alias champion на указанную версию модели. "
        "Пользователь подтверждает сам. Воркер подхватит версию только после перезапуска.",
        {"version": {"type": "integer"}},
        ["version"],
    ),
]


class Toolbox:
    def __init__(
        self,
        settings: AgentSettings,
        http: httpx.Client | None = None,
        mlflow_client: MlflowClient | None = None,
    ) -> None:
        self.settings = settings
        self.http = http or httpx.Client(timeout=settings.http_timeout_seconds)
        self._mlflow = mlflow_client

    @property
    def mlflow(self) -> MlflowClient:
        if self._mlflow is None:
            self._mlflow = MlflowClient(tracking_uri=self.settings.mlflow_tracking_uri)
        return self._mlflow

    @property
    def _rabbit_auth(self) -> tuple[str, str]:
        return self.settings.rabbitmq_user, self.settings.rabbitmq_password.get_secret_value()

    def call(self, name: str, raw_arguments: str, confirm: Confirm) -> Any:
        """Run the tool the model asked for and return a JSON-serialisable result."""
        handler = getattr(self, f"tool_{name}", None)
        if handler is None:
            return {"error": f"unknown tool {name}"}
        try:
            arguments = json.loads(raw_arguments or "{}")
            if not isinstance(arguments, dict):
                raise ValueError("arguments must be a JSON object")
            if name in NEEDS_CONFIRMATION and not confirm(name, arguments):
                return {"error": "пользователь отклонил действие, оно не выполнено"}
            return handler(**arguments)
        except Exception as exc:
            # The message goes back to the model, which can retry or report the failure.
            return {"error": f"{type(exc).__name__}: {exc}"[:500]}

    def tool_query_metrics(self, query: str) -> Any:
        response = self.http.get(
            f"{self.settings.prometheus_url}/api/v1/query", params={"query": query}
        )
        body = response.json()
        if body.get("status") != "success":
            return {"error": body.get("error", f"HTTP {response.status_code}")}
        result = body["data"]["result"]
        if body["data"].get("resultType") != "vector":
            # Scalars, strings and range matrices go back as Prometheus returned them.
            return result
        series = [{"labels": item.get("metric", {}), "value": item["value"][1]} for item in result]
        return {"series": series[:MAX_SERIES], "total": len(series)}

    def tool_query_logs(
        self,
        service: str | None = None,
        level: str | None = None,
        contains: str | None = None,
        minutes: int = 15,
        limit: int = 20,
    ) -> Any:
        # The agent's own console output is in Loki too; it must not read itself.
        # Loki needs one matcher that cannot match an empty value, hence the `=~".+"`.
        selector = [
            f"service={json.dumps(service)}" if service else 'service=~".+",service!="agent"'
        ]
        if level:
            selector.append(f"level={json.dumps(level.lower())}")
        query = "{" + ",".join(selector) + "}"
        if contains:
            query += f" |= {json.dumps(contains)}"
        end = time.time_ns()
        response = self.http.get(
            f"{self.settings.loki_url}/loki/api/v1/query_range",
            params={
                "query": query,
                "start": end - max(1, minutes) * 60 * 10**9,
                "end": end,
                "limit": max(1, min(limit, MAX_LOG_LINES)),
                "direction": "backward",
            },
        )
        response.raise_for_status()
        entries = [
            (int(timestamp), line)
            for stream in response.json()["data"]["result"]
            for timestamp, line in stream["values"]
        ]
        entries.sort(reverse=True)
        lines = [line[:MAX_LOG_LINE_CHARS] for _, line in entries[:MAX_LOG_LINES]]
        return {"logql": query, "lines": lines}

    def tool_get_alerts(self) -> Any:
        response = self.http.get(
            f"{self.settings.grafana_url}/api/prometheus/grafana/api/v1/rules",
            auth=("admin", self.settings.grafana_admin_password.get_secret_value()),
        )
        response.raise_for_status()
        return [
            {"name": rule["name"], "state": rule["state"], "health": rule.get("health")}
            for group in response.json()["data"]["groups"]
            for rule in group["rules"]
        ]

    def tool_get_queue_state(self) -> Any:
        response = self.http.get(
            f"{self.settings.rabbitmq_management_url}/api/queues/%2F", auth=self._rabbit_auth
        )
        response.raise_for_status()
        return [
            {
                "queue": queue["name"],
                "ready": queue.get("messages_ready", 0),
                "unacked": queue.get("messages_unacknowledged", 0),
                "consumers": queue.get("consumers", 0),
                "max_length": queue.get("arguments", {}).get("x-max-length"),
            }
            for queue in response.json()
        ]

    def tool_get_task(self, task_id: str) -> Any:
        response = self.http.get(f"{self.settings.api_url}/api/v1/tasks/{task_id}")
        body = response.json()
        if isinstance(body.get("result"), dict):
            # Coordinates of every step are of no use to the model and cost tokens.
            for key in ("trajectory", "obstacles"):
                body["result"].pop(key, None)
        return body

    def tool_get_model_registry(self) -> Any:
        name = self.settings.model_name
        aliases: dict[str, list[str]] = {}
        for alias, version in self.mlflow.get_registered_model(name).aliases.items():
            aliases.setdefault(str(version), []).append(alias)
        versions = self.mlflow.search_model_versions(f"name = '{name}'")
        return {
            "model": name,
            "versions": [
                {
                    "version": int(mv.version),
                    "aliases": aliases.get(str(mv.version), []),
                    "variant": mv.tags.get("variant", ""),
                    "test_f1_macro": mv.tags.get("test_f1_macro", ""),
                    "episode_success_rate": mv.tags.get("episode_success_rate", ""),
                }
                for mv in sorted(versions, key=lambda v: int(v.version))
            ],
        }

    def tool_submit_task(self, seed: int, max_steps: int = 50) -> Any:
        response = self.http.post(
            f"{self.settings.api_url}/api/v1/tasks", json={"seed": seed, "max_steps": max_steps}
        )
        result = {"http_status": response.status_code, **response.json()}
        if "Retry-After" in response.headers:
            result["retry_after_seconds"] = response.headers["Retry-After"]
        return result

    def tool_purge_dlq(self) -> Any:
        queue = f"{self.settings.tasks_queue}.dlq"
        response = self.http.delete(
            f"{self.settings.rabbitmq_management_url}/api/queues/%2F/{queue}/contents",
            auth=self._rabbit_auth,
        )
        response.raise_for_status()
        return {"purged": queue}

    def tool_promote_model(self, version: int) -> Any:
        self.mlflow.set_registered_model_alias(
            self.settings.model_name, self.settings.model_alias, str(version)
        )
        return {
            "alias": self.settings.model_alias,
            "version": version,
            "note": "воркер загрузит эту версию после `docker compose restart worker`",
        }
