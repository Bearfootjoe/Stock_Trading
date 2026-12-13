"""Configuration: secrets from the environment/.env, everything else from config.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Secrets(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    alpaca_api_key: str = ""
    alpaca_secret_key: str = ""
    trading_mode: Literal["paper", "live"] = "paper"


class ScheduleConfig(BaseModel):
    timezone: str = "America/New_York"
    times: list[str] = Field(default_factory=lambda: ["10:00", "12:30", "15:30"])


class DataConfig(BaseModel):
    bar_days: int = 120
    news_per_symbol: int = 5
    news_lookback_days: int = 3


class AnalystConfig(BaseModel):
    model: str = "claude-opus-5-5"
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "high"
    max_tokens: int = 16000


class RiskConfig(BaseModel):
    max_position_pct: float = 0.10
    max_total_exposure_pct: float = 0.80
    max_open_positions: int = 8
    min_confidence: float = 0.65
    max_stop_loss_pct: float = 0.08
    default_stop_loss_pct: float = 0.05
    default_take_profit_pct: float = 0.10
    daily_loss_limit_pct: float = 0.03
    cooldown_minutes: int = 120


class StorageConfig(BaseModel):
    db_path: str = "data/trading.db"
    log_path: str = "logs/bot.log"


class AppConfig(BaseModel):
    watchlist: list[str]
    allow_live: bool = False
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    analyst: AnalystConfig = Field(default_factory=AnalystConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)


class Settings(BaseModel):
    app: AppConfig
    secrets: Secrets

    @property
    def paper(self) -> bool:
        return self.secrets.trading_mode == "paper"


class LiveTradingNotAllowed(RuntimeError):
    pass


def load_settings(config_path: str | Path = "config.yaml") -> Settings:
    raw = yaml.safe_load(Path(config_path).read_text())
    app = AppConfig.model_validate(raw)
    app.watchlist = [s.upper() for s in app.watchlist]
    secrets = Secrets()
    if secrets.trading_mode == "live" and not app.allow_live:
        raise LiveTradingNotAllowed(
            "TRADING_MODE=live but config.yaml has allow_live: false. Refusing to start."
        )
    return Settings(app=app, secrets=secrets)
