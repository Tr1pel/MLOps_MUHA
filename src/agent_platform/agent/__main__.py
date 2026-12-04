"""Console chat with the ops agent: ``docker compose --profile agent run --rm agent``."""

import json
import sys
from typing import Any

from openai import OpenAI

from agent_platform.agent.config import AgentSettings
from agent_platform.agent.loop import SYSTEM_PROMPT, run_turn
from agent_platform.agent.tools import Toolbox


def confirm(name: str, arguments: dict) -> bool:
    answer = input(f"  ? выполнить {name}({json.dumps(arguments, ensure_ascii=False)})? [y/N] ")
    return answer.strip().lower() in {"y", "yes", "д", "да"}


def show_tool(name: str, arguments: str, result: Any) -> None:
    status = "ошибка" if isinstance(result, dict) and "error" in result else "ok"
    print(f"  → {name}({arguments}) [{status}]")


def main() -> int:
    settings = AgentSettings()
    if not settings.llm_api_key.get_secret_value():
        print("LLM_API_KEY не задан: укажите его в .env")
        return 1
    llm = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key.get_secret_value())
    toolbox = Toolbox(settings)
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("Дежурный агент MLOps MUHA. Пустая строка или Ctrl+D — выход.")
    while True:
        try:
            question = input("\nвы> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        messages.append({"role": "user", "content": question})
        try:
            answer = run_turn(
                llm,
                settings.llm_model,
                messages,
                toolbox,
                confirm,
                show_tool,
                settings.agent_max_steps,
            )
        except Exception as exc:
            answer = f"Ошибка LLM: {type(exc).__name__}: {exc}"
        print(f"\nагент> {answer}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
