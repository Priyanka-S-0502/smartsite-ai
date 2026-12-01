from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    APP_NAME: str = "SmartSite AI"
    APP_ENV: str = "development"
    API_HOST: str = "127.0.0.1"
    API_PORT: int = 8000

    DATABASE_URL: str = f"sqlite:///{BASE_DIR / 'smartsite.db'}"
    EVIDENCE_DIR: Path = BASE_DIR / "evidence"
    MODELS_PRETRAINED_DIR: Path = BASE_DIR / "models" / "pretrained"
    MODELS_TRAINED_DIR: Path = BASE_DIR / "models" / "trained"
    DATASETS_DIR: Path = BASE_DIR / "datasets"

    DEFAULT_CONFIDENCE_THRESHOLD: float = 0.50
    ALERT_COOLDOWN_SECONDS: int = 15

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()

settings.EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
settings.MODELS_PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
settings.MODELS_TRAINED_DIR.mkdir(parents=True, exist_ok=True)
