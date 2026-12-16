from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="SHOPSENSE_",
        extra="ignore",
    )

    database_url: str = "postgresql+psycopg://shopsense:shopsense@localhost:5433/shopsense"
    redis_url: str = "redis://localhost:6380/0"
    debug: bool = True


settings = Settings()
