"""Mesure empirique de l'edge d'un pattern.

C'est le module qui répond à la question « quels patterns prioriser ? » avec des
chiffres plutôt qu'avec des opinions de forums.

Méthode : pour chaque occurrence d'un pattern à la bougie `t`, on simule une
entrée réaliste — **à l'ouverture de la bougie `t+1`**, jamais à la clôture de
`t`. Au moment où la bougie `t` se ferme, l'ordre ne peut pas être déjà exécuté
à ce prix ; supposer le contraire est le biais qui fait briller les backtests
d'amateur. On mesure ensuite le rendement jusqu'à la clôture de `t+h`.

Trois garde-fous appliqués systématiquement :

1. **Référence (baseline)** — sur un an de marché haussier, *tout* signal d'achat
   affiche un rendement moyen positif. Ce qui compte n'est pas le rendement du
   pattern mais son écart au rendement moyen de toutes les bougies. C'est la
   colonne `edge`.
2. **Frais** — un aller-retour coûte 2 x les frais de taker. À 0.1 % chez Binance,
   cela fait 0.2 % à absorber avant tout gain. Sur des mouvements horaires de
   0.5 %, ce n'est pas un détail d'ajustement, c'est souvent l'edge entier.
3. **Significativité** — un t-stat et un nombre d'occurrences accompagnent chaque
   ligne. 12 occurrences à +3 % ne prouvent rien.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import patterns as pat

#: Frais taker Binance spot par défaut, en fraction (0.1 %).
DEFAULT_FEE = 0.001


def forward_returns(df: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    """Rendement futur à chaque horizon, sous hypothèse d'entrée réaliste.

    Pour un signal détecté à la clôture de `t` :
        entrée = open[t+1]      (première exécution possible)
        sortie = close[t+h]
        rendement = close[t+h] / open[t+1] - 1
    """
    entry = df["open"].shift(-1)
    out = {}
    for h in horizons:
        exit_price = df["close"].shift(-h)
        out[f"fwd_{h}"] = exit_price / entry - 1.0
    return pd.DataFrame(out, index=df.index)


def _stats(returns: pd.Series, baseline: pd.Series, fee: float) -> dict:
    """Statistiques d'un échantillon de rendements, nets de frais.

    Deux t-stats, parce que ce sont deux questions différentes :

    * `t_zero` — « ce pattern gagne-t-il de l'argent, frais déduits ? »
      Teste la moyenne nette contre 0.
    * `t_edge` — « ce pattern fait-il mieux qu'une bougie prise au hasard ? »
      Test de Welch entre l'échantillon du pattern et la référence. C'est
      *celui-ci* qui dit s'il y a une information dans le pattern : sur un an
      de marché haussier, acheter n'importe quand rapporte déjà quelque chose,
      et confondre les deux fait prendre la tendance du marché pour un edge.

    Les frais s'annulent dans `t_edge` (ils frappent les deux échantillons de la
    même façon) mais pas dans `t_zero`.
    """
    clean = returns.dropna()
    n = len(clean)
    if n == 0:
        return {"n": 0}

    cost = 2 * fee  # entrée + sortie
    net = clean - cost
    base = baseline.dropna()

    std = float(clean.std(ddof=1)) if n > 1 else float("nan")
    mean_net = float(net.mean())
    t_zero = mean_net / (std / np.sqrt(n)) if std and std > 0 and n > 1 else float("nan")

    if len(base) > 1 and n > 1:
        base_mean = float(base.mean())
        base_std = float(base.std(ddof=1))
        se = np.sqrt(std**2 / n + base_std**2 / len(base))
        edge = float(clean.mean()) - base_mean
        t_edge = edge / se if se > 0 else float("nan")
        base_net = base_mean - cost
    else:
        edge = t_edge = base_net = float("nan")

    return {
        "n": n,
        "rendement_moyen": mean_net,
        "rendement_median": float(net.median()),
        "win_rate": float((net > 0).mean()),
        "ecart_type": std,
        "t_zero": t_zero,
        "baseline": base_net,
        "edge": edge,
        "t_edge": t_edge,
    }


def study_symbol(
    df: pd.DataFrame,
    horizons: list[int],
    pattern_keys: list[str] | None = None,
    fee: float = DEFAULT_FEE,
    use_talib: bool = True,
) -> pd.DataFrame:
    """Étudie tous les patterns sur une paire, tous horizons confondus."""
    scores = (
        pat.detect(df, pattern_keys)
        if use_talib
        else pat.detect_native(df, pattern_keys)
    )
    fwd = forward_returns(df, horizons)

    rows = []
    for key in scores.columns:
        series = scores[key]
        for direction, mask in (("bull", series > 0), ("bear", series < 0)):
            if not mask.any():
                continue
            for h in horizons:
                col = f"fwd_{h}"
                sample = fwd.loc[mask, col]
                # Un signal baissier est jugé sur la baisse : on inverse le signe
                # pour que « positif = le signal avait raison » dans les deux cas.
                sign = 1.0 if direction == "bull" else -1.0
                stats = _stats(sign * sample, sign * fwd[col], fee)
                if stats["n"] == 0:
                    continue
                rows.append({"pattern": key, "direction": direction, "horizon": h, **stats})

    return pd.DataFrame(rows)


def study_universe(
    data: dict[str, pd.DataFrame],
    horizons: list[int],
    pattern_keys: list[str] | None = None,
    fee: float = DEFAULT_FEE,
    use_talib: bool = True,
) -> pd.DataFrame:
    """Agrège l'étude sur tout l'univers de paires.

    On met en commun les occurrences de toutes les paires plutôt que de faire une
    moyenne de moyennes : une paire avec 4 occurrences ne doit pas peser autant
    qu'une paire qui en compte 400.
    """
    pooled: dict[tuple, list[pd.Series]] = {}
    baselines: dict[int, list[pd.Series]] = {h: [] for h in horizons}

    for symbol, df in data.items():
        if len(df) < max(horizons) + 250:  # il faut de quoi calculer EMA200 + horizon
            continue
        scores = (
            pat.detect(df, pattern_keys)
            if use_talib
            else pat.detect_native(df, pattern_keys)
        )
        fwd = forward_returns(df, horizons)

        for h in horizons:
            baselines[h].append(fwd[f"fwd_{h}"])

        for key in scores.columns:
            series = scores[key]
            for direction, mask in (("bull", series > 0), ("bear", series < 0)):
                if not mask.any():
                    continue
                for h in horizons:
                    pooled.setdefault((key, direction, h), []).append(fwd.loc[mask, f"fwd_{h}"])

    rows = []
    base_pooled = {h: pd.concat(v, ignore_index=True) if v else pd.Series(dtype=float)
                   for h, v in baselines.items()}

    for (key, direction, h), chunks in pooled.items():
        sample = pd.concat(chunks, ignore_index=True)
        sign = 1.0 if direction == "bull" else -1.0
        stats = _stats(sign * sample, sign * base_pooled[h], fee)
        if stats["n"] == 0:
            continue
        rows.append({"pattern": key, "direction": direction, "horizon": h, **stats})

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values(["horizon", "edge"], ascending=[True, False]).reset_index(drop=True)


def filter_significant(study: pd.DataFrame, min_n: int = 30, min_t: float = 2.0) -> pd.DataFrame:
    """Ne garde que les lignes statistiquement défendables.

    On filtre sur `t_edge` : un pattern n'est intéressant que s'il se distingue
    de la moyenne du marché, pas s'il suit simplement la tendance générale.

    `min_t = 2.0` correspond grosso modo à un seuil de 5 %. Attention : on teste
    ici des dizaines de combinaisons pattern x sens x horizon, donc une poignée
    de lignes passeront ce seuil par pur hasard. C'est le problème des tests
    multiples — un edge n'est crédible que s'il tient aussi hors échantillon.
    """
    if study.empty:
        return study
    keep = (study["n"] >= min_n) & (study["t_edge"].abs() >= min_t)
    return study[keep].sort_values("edge", ascending=False).reset_index(drop=True)
