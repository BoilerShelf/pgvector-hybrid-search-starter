"""Settings. The only place that reads the environment."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # An empty line in .env means "use the default".
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    # Port 5435, so it does not clash with a PostgreSQL already on 5432.
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5435/search"


@lru_cache
def get_settings() -> Settings:
    return Settings()
