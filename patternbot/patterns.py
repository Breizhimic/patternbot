"""Étape 2 — détection des patterns chandeliers.

Deux implémentations coexistent volontairement :

* **TA-Lib** (`detect`) : 61 patterns codés, testés depuis 20 ans, en C donc rapides.
  C'est le moteur de production.
* **Natif** (`native.*`) : 5 patterns réécrits en pandas vectorisé, une trentaine
  de lignes chacun. Ils servent à deux choses — comprendre ce qu'une bibliothèque
  fait réellement quand elle dit « engulfing », et disposer d'un filet si TA-Lib
  n'est pas installable (par exemple sur un Raspberry Pi ARM où il faut compiler).

`compare_engines()` mesure l'accord entre les deux : c'est le test qui révèle que
« marteau » n'a pas la même définition partout.

Convention de sortie, identique aux deux moteurs :
    score > 0 = pattern haussier, score < 0 = baissier, 0 = rien.

L'**amplitude** n'est pas toujours 100 : TA-Lib renvoie 80, 100 ou 120 selon la
variante détectée (l'engulfing et le harami sortent à +/-80, le marteau à 100).
Seul le *signe* est donc utilisé en aval — s'appuyer sur `== 100` ferait
silencieusement disparaître les deux patterns les plus fréquents du projet.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

try:
    import talib

    TALIB_AVAILABLE = True
except ImportError:  # pragma: no cover - dépend de l'environnement
    talib = None
    TALIB_AVAILABLE = False
    log.warning("TA-Lib absent : seuls les patterns natifs seront disponibles.")


@dataclass(frozen=True)
class PatternSpec:
    """Description d'un pattern : son nom TA-Lib, son sens, et ce qu'il raconte."""

    key: str            # notre nom court, utilisé partout dans le projet
    talib_name: str     # nom de la fonction TA-Lib
    bars: int           # nombre de bougies impliquées
    direction: str      # "both", "bull" ou "bear"
    description: str


# Sélection de départ : patterns simples, fréquents, et documentés.
# On écarte volontairement les figures exotiques à 5 bougies (Concealing Baby
# Swallow, etc.) : elles apparaissent 3 fois par an, ce qui interdit toute
# validation statistique.
PATTERN_LIBRARY: dict[str, PatternSpec] = {
    spec.key: spec
    for spec in [
        # --- Retournement, 1 bougie ---
        PatternSpec("hammer", "CDLHAMMER", 1, "bull",
                    "Petit corps en haut, longue mèche basse : les vendeurs ont poussé puis échoué."),
        PatternSpec("inverted_hammer", "CDLINVERTEDHAMMER", 1, "bull",
                    "Longue mèche haute en fin de baisse : tentative de rebond."),
        PatternSpec("hanging_man", "CDLHANGINGMAN", 1, "bear",
                    "Même forme que le marteau mais en haut de tendance : essoufflement."),
        PatternSpec("shooting_star", "CDLSHOOTINGSTAR", 1, "bear",
                    "Longue mèche haute en fin de hausse : les acheteurs ont été rejetés."),
        PatternSpec("marubozu", "CDLMARUBOZU", 1, "both",
                    "Corps plein sans mèche : une seule partie a contrôlé toute la séance."),
        PatternSpec("doji", "CDLDOJI", 1, "both",
                    "Ouverture = clôture : indécision. Neutre, à lire avec le contexte."),
        PatternSpec("dragonfly_doji", "CDLDRAGONFLYDOJI", 1, "bull",
                    "Doji avec longue mèche basse : rejet net des prix bas."),
        PatternSpec("gravestone_doji", "CDLGRAVESTONEDOJI", 1, "bear",
                    "Doji avec longue mèche haute : rejet net des prix hauts."),
        # --- Retournement, 2 bougies ---
        PatternSpec("engulfing", "CDLENGULFING", 2, "both",
                    "Le corps de la bougie 2 avale celui de la bougie 1 : reprise de contrôle."),
        PatternSpec("harami", "CDLHARAMI", 2, "both",
                    "Petit corps contenu dans le précédent : la tendance perd son élan."),
        PatternSpec("piercing", "CDLPIERCING", 2, "bull",
                    "Ouverture en gap bas puis clôture au-dessus de la moitié du corps rouge."),
        PatternSpec("dark_cloud_cover", "CDLDARKCLOUDCOVER", 2, "bear",
                    "Miroir baissier du piercing."),
        # --- Retournement, 3 bougies ---
        PatternSpec("morning_star", "CDLMORNINGSTAR", 3, "bull",
                    "Baisse, pause indécise, puis reprise haussière franche."),
        PatternSpec("evening_star", "CDLEVENINGSTAR", 3, "bear",
                    "Miroir baissier du morning star."),
        PatternSpec("three_white_soldiers", "CDL3WHITESOLDIERS", 3, "bull",
                    "Trois hausses consécutives à clôtures croissantes : poussée acheteuse."),
        PatternSpec("three_black_crows", "CDL3BLACKCROWS", 3, "bear",
                    "Miroir baissier des trois soldats."),
    ]
}

#: Sous-ensemble recommandé pour démarrer — fréquents et lisibles.
STARTER_PATTERNS: tuple[str, ...] = (
    "engulfing",
    "hammer",
    "shooting_star",
    "morning_star",
    "evening_star",
    "harami",
    "piercing",
    "dark_cloud_cover",
)


def available_patterns() -> list[str]:
    """Liste des clés de patterns connues du projet."""
    return sorted(PATTERN_LIBRARY)


def _ohlc_arrays(df: pd.DataFrame) -> tuple[np.ndarray, ...]:
    """TA-Lib attend des tableaux numpy float64 contigus, pas des Series."""
    missing = {"open", "high", "low", "close"} - set(df.columns)
    if missing:
        raise KeyError(f"Colonnes OHLC manquantes : {sorted(missing)}")
    return tuple(
        np.ascontiguousarray(df[col].to_numpy(dtype="float64"))
        for col in ("open", "high", "low", "close")
    )


def detect(df: pd.DataFrame, patterns: list[str] | tuple[str, ...] | None = None) -> pd.DataFrame:
    """Applique les détecteurs TA-Lib et renvoie une colonne par pattern.

    Le résultat est aligné sur l'index de `df` : chaque ligne dit quels patterns
    se sont formés *à la clôture de cette bougie*. Aucune information future
    n'entre dans le calcul — TA-Lib ne regarde que les bougies passées.
    """
    if not TALIB_AVAILABLE:
        raise RuntimeError(
            "TA-Lib n'est pas installé. Utilisez patternbot.patterns.detect_native() "
            "ou installez-le avec : pip install TA-Lib"
        )

    keys = list(patterns) if patterns else list(PATTERN_LIBRARY)
    unknown = [k for k in keys if k not in PATTERN_LIBRARY]
    if unknown:
        raise KeyError(f"Patterns inconnus : {unknown}. Disponibles : {available_patterns()}")

    if df.empty:
        return pd.DataFrame(index=df.index, columns=keys, dtype="int16")

    o, h, l, c = _ohlc_arrays(df)
    out = {}
    for key in keys:
        spec = PATTERN_LIBRARY[key]
        func = getattr(talib, spec.talib_name)
        out[key] = func(o, h, l, c).astype("int16")

    return pd.DataFrame(out, index=df.index)


def to_events(scores: pd.DataFrame, symbol: str | None = None) -> pd.DataFrame:
    """Transforme la matrice de scores en liste d'événements (format long).

    Passer d'un tableau large (une colonne par pattern, surtout des zéros) à une
    liste d'occurrences rend tout le reste plus simple : compter, grouper par
    pattern, joindre au contexte, écrire dans un CSV de log.
    """
    if scores.empty:
        return pd.DataFrame(columns=["timestamp", "symbol", "pattern", "score", "direction"])

    stacked = scores.stack()
    stacked = stacked[stacked != 0]
    if stacked.empty:
        return pd.DataFrame(columns=["timestamp", "symbol", "pattern", "score", "direction"])

    events = stacked.reset_index()
    events.columns = ["timestamp", "pattern", "score"]
    events["direction"] = np.where(events["score"] > 0, "bull", "bear")
    events["symbol"] = symbol
    return events[["timestamp", "symbol", "pattern", "score", "direction"]]


# ---------------------------------------------------------------------------
# Implémentations natives — pédagogiques et utilisables sans TA-Lib
# ---------------------------------------------------------------------------


class native:
    """Patterns réécrits en pandas vectorisé.

    Chaque méthode prend le DataFrame OHLCV et renvoie une Series int16
    (+100 / -100 / 0), avec la même convention que TA-Lib.

    Ces définitions sont *les nôtres* : les seuils (« petit corps », « longue
    mèche ») sont explicites et modifiables, là où TA-Lib les fige.
    """

    @staticmethod
    def _parts(df: pd.DataFrame) -> dict[str, pd.Series]:
        """Décompose chaque bougie en corps, mèches et amplitude."""
        body = (df["close"] - df["open"]).abs()
        upper = df["high"] - df[["open", "close"]].max(axis=1)
        lower = df[["open", "close"]].min(axis=1) - df["low"]
        rng = (df["high"] - df["low"]).replace(0.0, np.nan)
        return {
            "body": body,
            "upper": upper,
            "lower": lower,
            "range": rng,
            "bullish": df["close"] > df["open"],
            "bearish": df["close"] < df["open"],
        }

    @staticmethod
    def engulfing(df: pd.DataFrame) -> pd.Series:
        """Le corps de la bougie courante contient entièrement le corps précédent."""
        p = native._parts(df)
        prev_top = df[["open", "close"]].max(axis=1).shift(1)
        prev_bottom = df[["open", "close"]].min(axis=1).shift(1)
        cur_top = df[["open", "close"]].max(axis=1)
        cur_bottom = df[["open", "close"]].min(axis=1)

        engulfs = (cur_top >= prev_top) & (cur_bottom <= prev_bottom) & (p["body"] > 0)
        bull = engulfs & p["bullish"] & p["bearish"].shift(1).fillna(False)
        bear = engulfs & p["bearish"] & p["bullish"].shift(1).fillna(False)
        return native._score(bull, bear, df.index)

    @staticmethod
    def hammer(
        df: pd.DataFrame,
        body_max: float = 0.35,
        wick_min: float = 2.0,
        opposite_max: float = 0.15,
    ) -> pd.Series:
        """Petit corps en haut de bougie, longue mèche basse, mèche haute courte.

        `body_max`     : corps <= 35 % de l'amplitude totale.
        `wick_min`     : mèche basse >= 2 corps.
        `opposite_max` : mèche haute <= 15 % de l'amplitude.

        La mèche haute se compare à l'**amplitude**, pas au corps : sur un
        marteau franc le corps est minuscule, et exiger « mèche haute <= corps »
        rejetait justement les marteaux les plus nets.
        """
        p = native._parts(df)
        small_body = (p["body"] / p["range"]) <= body_max
        long_lower = p["lower"] >= wick_min * p["body"].replace(0.0, np.nan)
        short_upper = (p["upper"] / p["range"]) <= opposite_max
        bull = (small_body & long_lower & short_upper).fillna(False)
        return native._score(bull, pd.Series(False, index=df.index), df.index)

    @staticmethod
    def shooting_star(
        df: pd.DataFrame,
        body_max: float = 0.35,
        wick_min: float = 2.0,
        opposite_max: float = 0.15,
    ) -> pd.Series:
        """Miroir du marteau : petit corps en bas, longue mèche haute."""
        p = native._parts(df)
        small_body = (p["body"] / p["range"]) <= body_max
        long_upper = p["upper"] >= wick_min * p["body"].replace(0.0, np.nan)
        short_lower = (p["lower"] / p["range"]) <= opposite_max
        bear = (small_body & long_upper & short_lower).fillna(False)
        return native._score(pd.Series(False, index=df.index), bear, df.index)

    @staticmethod
    def doji(df: pd.DataFrame, body_max: float = 0.05) -> pd.Series:
        """Corps quasi nul : ouverture et clôture se touchent."""
        p = native._parts(df)
        is_doji = ((p["body"] / p["range"]) <= body_max).fillna(False)
        return native._score(is_doji, pd.Series(False, index=df.index), df.index)

    @staticmethod
    def inside_bar(df: pd.DataFrame) -> pd.Series:
        """Bougie entièrement contenue dans la précédente : compression.

        Absent de TA-Lib sous ce nom, mais très utilisé : une inside bar signale
        une contraction de volatilité, souvent suivie d'une expansion.
        """
        inside = (df["high"] <= df["high"].shift(1)) & (df["low"] >= df["low"].shift(1))
        inside = inside.fillna(False)
        return native._score(inside, pd.Series(False, index=df.index), df.index)

    @staticmethod
    def _score(bull: pd.Series, bear: pd.Series, index: pd.Index) -> pd.Series:
        values = np.zeros(len(index), dtype="int16")
        values[np.asarray(bull, dtype=bool)] = 100
        values[np.asarray(bear, dtype=bool)] = -100
        return pd.Series(values, index=index, dtype="int16")


NATIVE_DETECTORS = {
    "engulfing": native.engulfing,
    "hammer": native.hammer,
    "shooting_star": native.shooting_star,
    "doji": native.doji,
    "inside_bar": native.inside_bar,
}


def detect_native(df: pd.DataFrame, patterns: list[str] | None = None) -> pd.DataFrame:
    """Équivalent de `detect()` en pur pandas, sans dépendance TA-Lib."""
    keys = patterns or list(NATIVE_DETECTORS)
    unknown = [k for k in keys if k not in NATIVE_DETECTORS]
    if unknown:
        raise KeyError(f"Pas d'implémentation native pour : {unknown}")
    return pd.DataFrame({k: NATIVE_DETECTORS[k](df) for k in keys}, index=df.index)


def compare_engines(df: pd.DataFrame, patterns: list[str] | None = None) -> pd.DataFrame:
    """Compare TA-Lib et l'implémentation native, pattern par pattern.

    Les écarts sont normaux et instructifs : TA-Lib exige souvent un contexte
    de tendance préalable (calculé sur une moyenne mobile interne) là où notre
    version ne regarde que la forme de la bougie. Savoir *lequel* on utilise
    évite de croire qu'on teste une chose alors qu'on en teste une autre.
    """
    keys = [k for k in (patterns or NATIVE_DETECTORS) if k in NATIVE_DETECTORS]
    if not TALIB_AVAILABLE:
        raise RuntimeError("Comparaison impossible sans TA-Lib.")

    talib_keys = [k for k in keys if k in PATTERN_LIBRARY]
    tl = detect(df, talib_keys)
    nv = detect_native(df, keys)

    rows = []
    for key in keys:
        native_hits = (nv[key] != 0)
        if key in tl.columns:
            talib_hits = (tl[key] != 0)
            both = (native_hits & talib_hits).sum()
            union = (native_hits | talib_hits).sum()
            agreement = float(both / union) if union else float("nan")
            talib_count = int(talib_hits.sum())
        else:
            talib_count, both, agreement = 0, 0, float("nan")

        rows.append(
            {
                "pattern": key,
                "talib": talib_count,
                "natif": int(native_hits.sum()),
                "communs": int(both),
                "accord_jaccard": agreement,
            }
        )
    return pd.DataFrame(rows).sort_values("natif", ascending=False).reset_index(drop=True)
