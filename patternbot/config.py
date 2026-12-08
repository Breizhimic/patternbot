"""Chargement de la configuration.

Toute la configuration vit dans `config.yaml` à la racine du projet.
On la charge dans une dataclass pour bénéficier de l'autocomplétion et
détecter les fautes de frappe tôt, plutôt que de trimballer un dict brut.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@dataclass
class UniverseConfig:
    """Quelles paires on surveille."""

    quote: str = "USDT"          # devise de cotation (USDT = paires ...  /USDT)
    top_n: int = 40              # on garde les N paires les plus liquides
    min_quote_volume: float = 5_000_000.0   # volume 24h minimum, en USDT
    exclude_patterns: list[str] = field(
        default_factory=lambda: ["UP/", "DOWN/", "BULL/", "BEAR/"]
    )
    explicit: list[str] = field(default_factory=list)  # si non vide, écrase la sélection auto


@dataclass
class DataConfig:
    """Où et comment on récupère les bougies."""

    exchange: str = "binance"
    timeframe: str = "1h"
    lookback_days: int = 365
    cache_dir: str = "data/cache"


@dataclass
class ContextConfig:
    """Paramètres des indicateurs de contexte."""

    ema_fast: int = 50
    ema_slow: int = 200
    atr_period: int = 14
    rsi_period: int = 14
    volume_ma: int = 20


@dataclass
class StudyConfig:
    """Paramètres de l'étude d'edge (rendements futurs)."""

    horizons: list[int] = field(default_factory=lambda: [1, 4, 12, 24])
    min_occurrences: int = 30   # en dessous, la statistique n'a aucune valeur


@dataclass
class Config:
    universe: UniverseConfig = field(default_factory=UniverseConfig)
    data: DataConfig = field(default_factory=DataConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    study: StudyConfig = field(default_factory=StudyConfig)

    @property
    def cache_path(self) -> Path:
        p = PROJECT_ROOT / self.data.cache_dir
        p.mkdir(parents=True, exist_ok=True)
        return p


def _section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key) or {}
    if not isinstance(value, dict):
        raise TypeError(f"La section '{key}' de config.yaml doit être un mapping, pas {type(value).__name__}")
    return value


def load_config(path: str | Path | None = None) -> Config:
    """Lit config.yaml et renvoie un objet Config validé.

    Si le fichier n'existe pas, on renvoie la configuration par défaut :
    le projet reste utilisable sans configuration.
    """
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not path.exists():
        return Config()

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return Config(
        universe=UniverseConfig(**_section(raw, "universe")),
        data=DataConfig(**_section(raw, "data")),
        context=ContextConfig(**_section(raw, "context")),
        study=StudyConfig(**_section(raw, "study")),
    )
