from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentSettings(BaseSettings):
    """Where the agent finds the LLM and the services it may query.

    The defaults are the Compose service names: the agent runs inside the project network.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Any OpenAI-compatible chat completions API with tool calling.
    llm_base_url: str = "https://ftii.llm.actcognitive.org/v1"
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = "bonsai2-27b"
    # LLM calls allowed for one user message: bounds cost and stops tool-call loops.
    agent_max_steps: int = Field(default=8, ge=1, le=30)
    http_timeout_seconds: float = Field(default=10.0, gt=0, le=60)

    prometheus_url: str = "http://prometheus:9090"
    loki_url: str = "http://loki:3100"
    grafana_url: str = "http://grafana:3000"
    grafana_admin_password: SecretStr = SecretStr("")
    rabbitmq_management_url: str = "http://rabbitmq:15672"
    rabbitmq_user: str = "guest"
    rabbitmq_password: SecretStr = SecretStr("guest")
    api_url: str = "http://app:8000"
    mlflow_tracking_uri: str = "http://mlflow:5000"

    tasks_queue: str = "tasks"
    model_name: str = "fly-policy"
    model_alias: str = "champion"
