from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = "postgresql+asyncpg://carvision:carvision@postgres:5432/carvision"
    database_url_sync: str = "postgresql+psycopg2://carvision:carvision@postgres:5432/carvision"
    redis_url: str = "redis://redis:6379/0"
    ai_engine_url: str = "http://ai-engine:9000"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
