"""Étape 1 — récupération des bougies OHLCV.

Trois responsabilités :

1. `DataFeed.universe()`  : choisir *quelles* paires surveiller (filtre de liquidité).
2. `DataFeed.load()`      : récupérer les bougies, avec pagination et cache disque.
3. L'hygiène des données  : bougie en cours retirée, doublons supprimés, index UTC trié.

Le point 3 est le plus important et le moins visible. La dernière bougie renvoyée
par un exchange est la bougie *en cours de formation* : son `close` bouge encore.
Si on la garde, on détecte des patterns sur une bougie qui n'existe pas encore —
c'est du look-ahead bias, et c'est la première cause de backtests qui brillent
en simulation et perdent de l'argent en réel.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import ccxt
import pandas as pd

log = logging.getLogger(__name__)

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]

# Durée d'une bougie en millisecondes, pour la pagination et le calcul de clôture.
TIMEFRAME_MS: dict[str, int] = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}

# Paires stable/stable : le prix ne bouge pas, aucun pattern n'a de sens dessus.
# La liste explicite couvre les stables sans « USD » dans leur nom ; le test
# `"USD" in base` attrape automatiquement les nouveaux (USD1, RLUSD, PYUSD...)
# sans qu'il faille maintenir la liste à chaque lancement de stablecoin.
_STABLE_BASES = {"DAI", "EUR", "GBP", "AEUR", "EURI", "TRY", "BRL", "ARS"}


def _is_stablecoin(base: str) -> bool:
    return base in _STABLE_BASES or "USD" in base


class DataFeed:
    """Accès aux données de marché via ccxt, avec cache parquet local."""

    def __init__(
        self,
        exchange_id: str = "binance",
        cache_dir: str | Path = "data/cache",
        rate_limit: bool = True,
    ) -> None:
        self.exchange_id = exchange_id
        # enableRateLimit=True fait dormir ccxt entre les appels pour rester
        # sous la limite de l'exchange. Le désactiver = risque de ban IP.
        self.exchange: ccxt.Exchange = getattr(ccxt, exchange_id)({"enableRateLimit": rate_limit})
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._markets: dict | None = None

    # ------------------------------------------------------------------ univers

    def markets(self) -> dict:
        """Charge (une seule fois) la liste des marchés de l'exchange."""
        if self._markets is None:
            self._markets = self.exchange.load_markets()
        return self._markets

    def universe(
        self,
        quote: str = "USDT",
        top_n: int = 40,
        min_quote_volume: float = 5_000_000.0,
        exclude_patterns: list[str] | None = None,
    ) -> list[str]:
        """Renvoie les paires les plus liquides cotées en `quote`.

        Pourquoi filtrer plutôt que prendre "toutes les paires USDT" (~400 sur
        Binance) : sur une paire à faible volume, le spread et le slippage
        dépassent largement l'edge d'un pattern. Le backtest sera flatteur et
        irréaliste. La liquidité est un filtre de qualité, pas une restriction.
        """
        exclude_patterns = exclude_patterns or []
        markets = self.markets()
        tickers = self.exchange.fetch_tickers()

        rows = []
        for symbol, ticker in tickers.items():
            market = markets.get(symbol)
            if not market or not market.get("active") or not market.get("spot"):
                continue
            if market.get("quote") != quote:
                continue
            if _is_stablecoin(market.get("base", "")):
                continue
            if any(pat in symbol for pat in exclude_patterns):
                continue

            volume = ticker.get("quoteVolume") or 0.0
            if volume < min_quote_volume:
                continue
            rows.append((symbol, float(volume)))

        rows.sort(key=lambda r: r[1], reverse=True)
        selected = [symbol for symbol, _ in rows[:top_n]]
        log.info("Univers : %d paires retenues sur %d tickers", len(selected), len(tickers))
        return selected

    # ------------------------------------------------------------------- données

    def _cache_file(self, symbol: str, timeframe: str) -> Path:
        safe = symbol.replace("/", "").replace(":", "_")
        return self.cache_dir / f"{self.exchange_id}_{safe}_{timeframe}.parquet"

    def _fetch_paginated(self, symbol: str, timeframe: str, since: int, until: int) -> pd.DataFrame:
        """Récupère les bougies entre `since` et `until` en enchaînant les appels.

        Un exchange plafonne le nombre de bougies par requête (1000 chez Binance).
        Pour un an en 1h (~8760 bougies) il faut donc une dizaine de requêtes.
        """
        step_ms = TIMEFRAME_MS.get(timeframe)
        if step_ms is None:
            raise ValueError(f"Timeframe non supporté : {timeframe!r}. Connus : {sorted(TIMEFRAME_MS)}")

        all_rows: list[list] = []
        cursor = since
        while cursor < until:
            batch = self.exchange.fetch_ohlcv(symbol, timeframe, since=cursor, limit=1000)
            if not batch:
                break
            all_rows.extend(batch)
            last_ts = batch[-1][0]
            if last_ts <= cursor:      # l'exchange ne progresse plus : on sort
                break
            cursor = last_ts + step_ms
            if len(batch) < 1000:      # dernier lot disponible
                break

        return self._to_frame(all_rows)

    @staticmethod
    def _to_frame(rows: list[list]) -> pd.DataFrame:
        """Convertit la liste brute de ccxt en DataFrame propre indexé en UTC."""
        if not rows:
            empty_index = pd.DatetimeIndex([], tz="UTC", name="timestamp")
            return pd.DataFrame(columns=OHLCV_COLUMNS, index=empty_index, dtype="float64")

        df = pd.DataFrame(rows, columns=["timestamp", *OHLCV_COLUMNS])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df = df.set_index("timestamp").sort_index()
        # Les pages se chevauchent d'une bougie : on déduplique sur l'index.
        df = df[~df.index.duplicated(keep="last")]
        return df.astype("float64")

    @staticmethod
    def drop_unclosed(df: pd.DataFrame, timeframe: str, now_ms: int | None = None) -> pd.DataFrame:
        """Retire la bougie en cours de formation.

        Une bougie ouverte à `t` est close à `t + durée`. Si cet instant est
        dans le futur, la bougie n'est pas terminée : son close, son high et son
        low peuvent encore changer. On la retire systématiquement.
        """
        if df.empty:
            return df
        step_ms = TIMEFRAME_MS[timeframe]
        now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        # `as_unit("ms")` avant `astype("int64")` : sans lui on récupère la
        # résolution interne de l'index, qui vaut la nanoseconde en pandas 2 mais
        # la microseconde en pandas 3. Diviser par une constante devinée donnait
        # des secondes comparées à des millisecondes, et la bougie en cours
        # n'était jamais retirée.
        close_times_ms = df.index.as_unit("ms").astype("int64") + step_ms
        return df[close_times_ms <= now_ms]

    def load(
        self,
        symbol: str,
        timeframe: str = "1h",
        lookback_days: int = 365,
        use_cache: bool = True,
        refresh: bool = True,
    ) -> pd.DataFrame:
        """Renvoie les bougies closes de `symbol` sur `lookback_days` jours.

        Stratégie de cache : on relit le parquet local et on ne redemande à
        l'exchange que les bougies manquantes depuis la dernière en cache. Un
        backtest relancé 20 fois ne retélécharge pas 20 fois un an d'historique.
        """
        cache_file = self._cache_file(symbol, timeframe)
        now_ms = int(time.time() * 1000)
        want_since = now_ms - lookback_days * 86_400_000

        cached = pd.DataFrame()
        if use_cache and cache_file.exists():
            cached = pd.read_parquet(cache_file)

        if cached.empty:
            df = self._fetch_paginated(symbol, timeframe, since=want_since, until=now_ms)
        elif refresh:
            last_ms = int(cached.index[-1].timestamp() * 1000)
            fresh = self._fetch_paginated(symbol, timeframe, since=last_ms, until=now_ms)
            frames = [f for f in (cached, fresh) if not f.empty]
            df = pd.concat(frames) if frames else cached
            df = df[~df.index.duplicated(keep="last")].sort_index()
        else:
            df = cached

        # Si le cache ne remonte pas assez loin pour le lookback demandé,
        # on complète le début de l'historique.
        if not df.empty and int(df.index[0].timestamp() * 1000) > want_since + TIMEFRAME_MS[timeframe]:
            older = self._fetch_paginated(
                symbol, timeframe, since=want_since, until=int(df.index[0].timestamp() * 1000)
            )
            if not older.empty:
                df = pd.concat([older, df])
                df = df[~df.index.duplicated(keep="last")].sort_index()

        if use_cache and not df.empty:
            df.to_parquet(cache_file)

        df = self.drop_unclosed(df, timeframe, now_ms=now_ms)
        cutoff = pd.Timestamp(want_since, unit="ms", tz="UTC")
        return df[df.index >= cutoff]

    def load_many(
        self,
        symbols: list[str],
        timeframe: str = "1h",
        lookback_days: int = 365,
        use_cache: bool = True,
        refresh: bool = True,
        on_progress=None,
    ) -> dict[str, pd.DataFrame]:
        """Charge plusieurs paires en série (ccxt gère lui-même le rate limit)."""
        out: dict[str, pd.DataFrame] = {}
        for i, symbol in enumerate(symbols, start=1):
            try:
                df = self.load(symbol, timeframe, lookback_days, use_cache, refresh)
                if df.empty:
                    log.warning("%s : aucune donnée", symbol)
                else:
                    out[symbol] = df
            except Exception as exc:  # une paire cassée ne doit pas tuer le scan
                log.warning("%s : échec de récupération (%s)", symbol, exc)
            if on_progress:
                on_progress(i, len(symbols), symbol)
        return out
