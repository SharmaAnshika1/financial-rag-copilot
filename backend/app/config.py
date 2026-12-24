from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
ROOT_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
class Settings(BaseSettings):
    database_url: str
    supabase_url: str = ""
    supabase_anon_key: str = ""
    openai_api_key: str = ""
    cors_origins: str = "http://localhost:8501,http://localhost:5173"
    model_config = SettingsConfigDict(
        env_file=ROOT_ENV_FILE,
        env_file_encoding = "utf-8",
        extra = "ignore",
    )
    @property
    def sqlalchemy_database_url(self) -> str:
        """Ensure SQLAlchemy uses the psycopg v3 drver"""
        if self.database_url.startswith("postgresql://"):
            return self.database_url.replace("postgresql://", "postgresql+psycopg://", 1)
        return self.database_url
settings = Settings() 
