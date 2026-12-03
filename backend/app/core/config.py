from pathlib import Path
from pydantic_settings import BaseSettings


BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    APP_NAME: str = "FairWork AI"
    APP_VERSION: str = "1.0.0"
    API_PREFIX: str = "/api"

    # Supports PostgreSQL (e.g. postgresql+psycopg://...) or local SQLite fallback
    DATABASE_URL: str = f"sqlite:///{(BASE_DIR / 'fairwork.db').as_posix()}"

    SECRET_KEY: str = "fairwork-ai-dev-secret-change-in-production-2026"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24

    DATA_DIR: Path = BASE_DIR / "data"
    MODEL_DIR: Path = BASE_DIR / "models"
    UPLOAD_DIR: Path = BASE_DIR / "uploads"

    # Bootstrap admin credentials for local review/testing (change in production)
    DEFAULT_ADMIN_EMAIL: str = "admin@fairwork.ai"
    DEFAULT_ADMIN_PASSWORD: str = "FairWorkAdmin#2026"

    CORS_ORIGINS: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ]

    model_config = {"env_file": ".env", "extra": "ignore"}


settings = Settings()
settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
settings.MODEL_DIR.mkdir(parents=True, exist_ok=True)
settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
