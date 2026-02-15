"""Configuration."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_path: str = "./data/llm_monitor.db"
    dashboard_port: int = 8003

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
