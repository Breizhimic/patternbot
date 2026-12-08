"""Contexte de marché — le filtre qui rend un pattern exploitable.

Pourquoi ce module existe : un pattern chandelier seul ne dit presque rien. Un
marteau au milieu d'un range latéral est du bruit ; le même marteau sur un
support, après une baisse, dans un marché haussier, est une information. La
littérature comme les tests empiriques vont dans le même sens — l'edge d'un
pattern isolé est proche de zéro, et ce qui le rend positif ou négatif, c'est le
contexte dans lequel il apparaît.

On calcule donc pour chaque bougie :

* **tendance**   : position du prix vs EMA rapide/lente (régime haussier ou baissier)
* **volatilité** : ATR, et ATR rapporté au prix (pour comparer BTC et une altcoin)
* **momentum**   : RSI, pour repérer les zones d'excès
* **volume**     : volume relatif à sa moyenne (un pattern sans volume convainc peu)
* **position**   : où se situe le prix dans son canal récent (proche d'un haut/bas)

Tous les indicateurs sont *causaux* : la valeur à la bougie `t` n'utilise que les
bougies `<= t`. Aucun `shift(-1)`, aucune moyenne centrée.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, period: int) -> pd.Series:
    """Moyenne mobile exponentielle : réagit plus vite qu'une moyenne simple."""
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI de Wilder, entre 0 et 100.

    Mesure le rapport entre hausses et baisses moyennes sur `period` bougies.
    Au-dessus de 70 le marché est « suracheté », en dessous de 30 « survendu » —
    étant entendu qu'en tendance forte, ces zones peuvent durer très longtemps.
    """
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    # Lissage de Wilder = EMA de facteur 1/period.
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100.0).where(avg_loss.notna())


def true_range(df: pd.DataFrame) -> pd.Series:
    """Amplitude réelle : prend en compte le gap avec la clôture précédente."""
    prev_close = df["close"].shift(1)
    return pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range — la mesure de volatilité de référence.

    Sert à deux choses : dimensionner les stops (un stop à 1.5 ATR s'adapte
    automatiquement à la nervosité du marché) et normaliser les comparaisons
    entre paires de prix très différents.
    """
    return true_range(df).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def add_context(
    df: pd.DataFrame,
    ema_fast: int = 50,
    ema_slow: int = 200,
    atr_period: int = 14,
    rsi_period: int = 14,
    volume_ma: int = 20,
    channel: int = 20,
) -> pd.DataFrame:
    """Enrichit un DataFrame OHLCV avec les colonnes de contexte.

    Renvoie une copie : on ne modifie jamais le DataFrame d'origine, pour que le
    cache de données reste une source de vérité intacte.
    """
    out = df.copy()

    out["ema_fast"] = ema(out["close"], ema_fast)
    out["ema_slow"] = ema(out["close"], ema_slow)
    out["atr"] = atr(out, atr_period)
    out["atr_pct"] = out["atr"] / out["close"]
    out["rsi"] = rsi(out["close"], rsi_period)

    vol_ma = out["volume"].rolling(volume_ma, min_periods=volume_ma).mean()
    out["volume_ratio"] = out["volume"] / vol_ma.replace(0.0, np.nan)

    # Position dans le canal récent : 0 = sur le plus bas, 1 = sur le plus haut.
    high_n = out["high"].rolling(channel, min_periods=channel).max()
    low_n = out["low"].rolling(channel, min_periods=channel).min()
    span = (high_n - low_n).replace(0.0, np.nan)
    out["channel_pos"] = ((out["close"] - low_n) / span).clip(0.0, 1.0)

    # Régime : trois états lisibles plutôt qu'un score continu difficile à auditer.
    bull = (out["close"] > out["ema_slow"]) & (out["ema_fast"] > out["ema_slow"])
    bear = (out["close"] < out["ema_slow"]) & (out["ema_fast"] < out["ema_slow"])
    out["regime"] = np.select([bull, bear], ["bull", "bear"], default="neutral")

    # Taille du corps rapportée à l'ATR : un pattern « large » pèse plus lourd
    # qu'un pattern minuscule, et cette mesure est comparable entre paires.
    out["body_atr"] = (out["close"] - out["open"]).abs() / out["atr"].replace(0.0, np.nan)

    return out


def context_summary(row: pd.Series) -> str:
    """Résumé lisible du contexte d'une bougie, pour les logs et le CLI."""
    parts = [
        f"régime={row.get('regime', '?')}",
        f"RSI={row.get('rsi', float('nan')):.0f}",
        f"vol×{row.get('volume_ratio', float('nan')):.1f}",
        f"canal={row.get('channel_pos', float('nan')):.2f}",
        f"ATR={row.get('atr_pct', float('nan')) * 100:.2f}%",
    ]
    return "  ".join(parts)
