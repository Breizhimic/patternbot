"""Pattern x contexte -> signal.

Ce module est délibérément le plus simple et le plus explicite du projet : c'est
lui qui décidera un jour d'engager de l'argent, donc chaque condition doit être
lisible, justifiable et modifiable sans relire 300 lignes.

Règle de base retenue pour la v1 — **le repli en tendance** :

    régime haussier (prix > EMA200, EMA50 > EMA200)
  + repli récent (RSI sous un seuil, prix dans le bas de son canal)
  + pattern chandelier haussier
  + volume au moins normal
  -> candidat à l'achat

Pourquoi celle-là plutôt qu'un simple « pattern haussier = j'achète » : on ne
demande au pattern que ce qu'il sait faire, c'est-à-dire *dater* un point de
retournement local. La direction, elle, vient de la tendance de fond, qui est un
signal beaucoup plus robuste que la forme d'une bougie.

Ces seuils sont des **hypothèses de départ**, pas des vérités. Ils sont là pour
être testés par `study.py` puis ajustés — et non l'inverse.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import context as ctx
from . import patterns as pat


@dataclass
class SignalRules:
    """Paramètres de la règle de décision. Tout est ici, rien n'est caché ailleurs."""

    #: Patterns haussiers pris en compte pour un signal d'achat.
    bull_patterns: tuple[str, ...] = ("engulfing", "hammer", "morning_star", "piercing")
    #: Patterns baissiers pris en compte pour un signal de vente / sortie.
    bear_patterns: tuple[str, ...] = ("engulfing", "shooting_star", "evening_star", "dark_cloud_cover")

    #: Exiger un régime de tendance cohérent avec le sens du signal.
    require_regime: bool = True
    #: RSI maximum pour un achat (on achète un repli, pas une extension).
    rsi_max_long: float = 55.0
    #: RSI minimum pour une vente.
    rsi_min_short: float = 45.0
    #: Position maximum dans le canal pour un achat (0 = plus bas, 1 = plus haut).
    channel_max_long: float = 0.45
    channel_min_short: float = 0.55
    #: Volume minimum, en multiple de sa moyenne 20 périodes.
    min_volume_ratio: float = 0.8
    #: Corps minimum du pattern, en multiple d'ATR (filtre les micro-bougies).
    min_body_atr: float = 0.3

    #: Autoriser les signaux baissiers (inutile si on ne trade que du spot long).
    allow_short: bool = False

    #: Distance du stop et de l'objectif, en multiples d'ATR.
    stop_atr: float = 1.5
    target_atr: float = 3.0

    context_params: dict = field(default_factory=dict)


@dataclass
class Signal:
    """Un signal prêt à être journalisé ou exécuté."""

    timestamp: pd.Timestamp
    symbol: str
    side: str          # "long" ou "short"
    pattern: str
    price: float       # clôture de la bougie de signal (référence, pas prix d'entrée)
    stop: float
    target: float
    rsi: float
    regime: str
    volume_ratio: float
    reasons: list[str]

    def as_row(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "symbol": self.symbol,
            "side": self.side,
            "pattern": self.pattern,
            "price": self.price,
            "stop": self.stop,
            "target": self.target,
            "rsi": self.rsi,
            "regime": self.regime,
            "volume_ratio": self.volume_ratio,
            "reasons": " | ".join(self.reasons),
        }


def _passes_long(row: pd.Series, rules: SignalRules) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if rules.require_regime and row["regime"] != "bull":
        return False, [f"régime {row['regime']} (attendu bull)"]
    reasons.append("régime haussier")

    if pd.notna(row["rsi"]) and row["rsi"] > rules.rsi_max_long:
        return False, [f"RSI {row['rsi']:.0f} > {rules.rsi_max_long:.0f}"]
    reasons.append(f"RSI {row['rsi']:.0f} (repli)")

    if pd.notna(row["channel_pos"]) and row["channel_pos"] > rules.channel_max_long:
        return False, [f"prix haut dans le canal ({row['channel_pos']:.2f})"]
    reasons.append(f"bas de canal ({row['channel_pos']:.2f})")

    if pd.notna(row["volume_ratio"]) and row["volume_ratio"] < rules.min_volume_ratio:
        return False, [f"volume faible (x{row['volume_ratio']:.2f})"]
    reasons.append(f"volume x{row['volume_ratio']:.2f}")

    if pd.notna(row["body_atr"]) and row["body_atr"] < rules.min_body_atr:
        return False, [f"corps trop petit ({row['body_atr']:.2f} ATR)"]

    return True, reasons


def _passes_short(row: pd.Series, rules: SignalRules) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if rules.require_regime and row["regime"] != "bear":
        return False, [f"régime {row['regime']} (attendu bear)"]
    reasons.append("régime baissier")

    if pd.notna(row["rsi"]) and row["rsi"] < rules.rsi_min_short:
        return False, [f"RSI {row['rsi']:.0f} < {rules.rsi_min_short:.0f}"]
    reasons.append(f"RSI {row['rsi']:.0f} (rebond)")

    if pd.notna(row["channel_pos"]) and row["channel_pos"] < rules.channel_min_short:
        return False, [f"prix bas dans le canal ({row['channel_pos']:.2f})"]
    reasons.append(f"haut de canal ({row['channel_pos']:.2f})")

    if pd.notna(row["volume_ratio"]) and row["volume_ratio"] < rules.min_volume_ratio:
        return False, [f"volume faible (x{row['volume_ratio']:.2f})"]
    reasons.append(f"volume x{row['volume_ratio']:.2f}")

    return True, reasons


def generate(
    df: pd.DataFrame,
    symbol: str,
    rules: SignalRules | None = None,
    last_only: bool = False,
) -> list[Signal]:
    """Produit les signaux d'une paire sur tout son historique.

    `last_only=True` ne renvoie que le signal éventuel de la dernière bougie
    close : c'est le mode utilisé par le scan en direct.
    """
    rules = rules or SignalRules()
    if df.empty:
        return []

    enriched = ctx.add_context(df, **rules.context_params)
    wanted = sorted(set(rules.bull_patterns) | set(rules.bear_patterns))
    scores = pat.detect(enriched, wanted)

    rows = enriched.iloc[-1:] if last_only else enriched
    signals: list[Signal] = []

    for timestamp, row in rows.iterrows():
        if pd.isna(row.get("ema_slow")) or pd.isna(row.get("atr")):
            continue  # période de chauffe : indicateurs pas encore définis

        score_row = scores.loc[timestamp]

        bull_hits = [p for p in rules.bull_patterns if score_row.get(p, 0) > 0]
        if bull_hits:
            ok, reasons = _passes_long(row, rules)
            if ok:
                signals.append(
                    Signal(
                        timestamp=timestamp,
                        symbol=symbol,
                        side="long",
                        pattern="+".join(bull_hits),
                        price=float(row["close"]),
                        stop=float(row["close"] - rules.stop_atr * row["atr"]),
                        target=float(row["close"] + rules.target_atr * row["atr"]),
                        rsi=float(row["rsi"]),
                        regime=str(row["regime"]),
                        volume_ratio=float(row["volume_ratio"]),
                        reasons=reasons,
                    )
                )

        if rules.allow_short:
            bear_hits = [p for p in rules.bear_patterns if score_row.get(p, 0) < 0]
            if bear_hits:
                ok, reasons = _passes_short(row, rules)
                if ok:
                    signals.append(
                        Signal(
                            timestamp=timestamp,
                            symbol=symbol,
                            side="short",
                            pattern="+".join(bear_hits),
                            price=float(row["close"]),
                            stop=float(row["close"] + rules.stop_atr * row["atr"]),
                            target=float(row["close"] - rules.target_atr * row["atr"]),
                            rsi=float(row["rsi"]),
                            regime=str(row["regime"]),
                            volume_ratio=float(row["volume_ratio"]),
                            reasons=reasons,
                        )
                    )

    return signals


def to_frame(signals: list[Signal]) -> pd.DataFrame:
    """Convertit une liste de signaux en DataFrame prêt pour le CSV de log."""
    if not signals:
        return pd.DataFrame(
            columns=[
                "timestamp", "symbol", "side", "pattern", "price", "stop",
                "target", "rsi", "regime", "volume_ratio", "reasons",
            ]
        )
    return pd.DataFrame([s.as_row() for s in signals]).sort_values("timestamp")
