from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Wartości domyślne służą tylko do lokalnego developmentu; w compose nadpisuje je plik .env
    database_url: str = "postgresql+asyncpg://carvision:carvision@postgres:5432/carvision"
    database_url_sync: str = "postgresql+psycopg2://carvision:carvision@postgres:5432/carvision"
    redis_url: str = "redis://redis:6379/0"
    ai_engine_url: str = "http://ai-engine:9000"
    cors_origins: str = "http://localhost:8502,http://127.0.0.1:8502"
    max_upload_mb: float = 10.0
    image_ttl_seconds: int = 3600
    pipelines_cache_seconds: int = 30
    ai_engine_timeout_seconds: float = 300.0

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
