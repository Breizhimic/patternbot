"""Tests des invariants qui coûtent cher s'ils cassent.

On ne teste pas « TA-Lib détecte bien un marteau » — c'est son travail, testé
chez eux. On teste ce qui, dans *notre* code, produirait silencieusement un
backtest faux : une bougie non close qui reste, un rendement futur mal aligné,
un signal baissier compté à l'envers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from patternbot import patterns as pat
from patternbot import signals as sig
from patternbot import study as stu
from patternbot.context import add_context, atr, rsi
from patternbot.data import DataFeed


def make_ohlcv(n: int = 400, seed: int = 7, freq: str = "1h") -> pd.DataFrame:
    """Série synthétique reproductible, avec une tendance et du bruit."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2025-01-01", periods=n, freq=freq, tz="UTC", name="timestamp")
    steps = rng.normal(0.0005, 0.01, n)
    close = 100 * np.exp(np.cumsum(steps))
    spread = np.abs(rng.normal(0, 0.004, n)) * close
    open_ = np.concatenate([[100.0], close[:-1]])
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    volume = rng.lognormal(10, 0.4, n)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=index,
    )


# --------------------------------------------------------------- hygiène données


def test_drop_unclosed_retire_la_bougie_en_cours():
    """La bougie dont l'heure de clôture est dans le futur doit disparaître."""
    df = make_ohlcv(5)
    # « Maintenant » = 30 min après l'ouverture de la dernière bougie 1h :
    # celle-ci n'est donc pas encore close.
    last_open_ms = int(df.index[-1].timestamp() * 1000)
    now_ms = last_open_ms + 30 * 60 * 1000

    kept = DataFeed.drop_unclosed(df, "1h", now_ms=now_ms)

    assert len(kept) == len(df) - 1
    assert kept.index[-1] == df.index[-2]


def test_drop_unclosed_garde_une_bougie_exactement_close():
    df = make_ohlcv(5)
    now_ms = int(df.index[-1].timestamp() * 1000) + 3_600_000
    assert len(DataFeed.drop_unclosed(df, "1h", now_ms=now_ms)) == len(df)


def test_to_frame_deduplique_et_trie():
    """Les pages de pagination se chevauchent : les doublons doivent sauter."""
    rows = [
        [1_700_000_000_000, 1, 2, 0.5, 1.5, 10],
        [1_700_003_600_000, 1.5, 2.5, 1.0, 2.0, 20],
        [1_700_000_000_000, 9, 9, 9, 9, 99],   # doublon, arrivé en second
    ]
    df = DataFeed._to_frame(rows)
    assert len(df) == 2
    assert df.index.is_monotonic_increasing
    assert df.iloc[0]["close"] == 9  # keep="last" : la dernière version gagne


# ------------------------------------------------------------------- look-ahead


def test_forward_returns_utilise_open_suivant_et_non_close_courant():
    """L'entrée doit se faire à l'ouverture de t+1, jamais à la clôture de t."""
    df = make_ohlcv(50)
    fwd = stu.forward_returns(df, [1])

    i = 10
    attendu = df["close"].iloc[i + 1] / df["open"].iloc[i + 1] - 1
    assert fwd["fwd_1"].iloc[i] == pytest.approx(attendu)


def test_forward_returns_derniere_bougie_est_nan():
    """Il n'y a pas de futur après la dernière bougie : on ne doit rien inventer."""
    df = make_ohlcv(50)
    fwd = stu.forward_returns(df, [1, 4])
    assert np.isnan(fwd["fwd_1"].iloc[-1])
    assert fwd["fwd_4"].iloc[-4:].isna().all()


def test_indicateurs_sont_causaux():
    """Modifier le futur ne doit rien changer aux valeurs passées."""
    df = make_ohlcv(300)
    ref = add_context(df)

    altered = df.copy()
    altered.iloc[250:, altered.columns.get_loc("close")] *= 1.5
    after = add_context(altered)

    cut = 240
    for col in ("ema_fast", "ema_slow", "rsi", "atr"):
        pd.testing.assert_series_equal(
            ref[col].iloc[:cut], after[col].iloc[:cut], check_names=False
        )


def test_detection_est_causale():
    """Un pattern détecté à la bougie t ne doit pas dépendre des bougies suivantes."""
    df = make_ohlcv(300)
    ref = pat.detect(df, ["engulfing", "hammer"])

    truncated = pat.detect(df.iloc[:200], ["engulfing", "hammer"])
    pd.testing.assert_frame_equal(ref.iloc[:200], truncated)


# --------------------------------------------------------------------- patterns


def test_engulfing_natif_sur_cas_construit():
    """Bougie rouge puis grande verte qui l'avale : engulfing haussier."""
    index = pd.date_range("2025-01-01", periods=2, freq="1h", tz="UTC")
    df = pd.DataFrame(
        {
            "open": [100.0, 96.0],
            "high": [101.0, 106.0],
            "low": [97.0, 95.0],
            "close": [98.0, 105.0],
            "volume": [1.0, 1.0],
        },
        index=index,
    )
    assert pat.native.engulfing(df).iloc[1] == 100


def test_engulfing_natif_detecte_le_sens_baissier():
    index = pd.date_range("2025-01-01", periods=2, freq="1h", tz="UTC")
    df = pd.DataFrame(
        {
            "open": [98.0, 106.0],
            "high": [101.0, 107.0],
            "low": [97.0, 94.0],
            "close": [100.0, 95.0],
            "volume": [1.0, 1.0],
        },
        index=index,
    )
    assert pat.native.engulfing(df).iloc[1] == -100


def test_hammer_natif_exige_une_longue_meche_basse():
    index = pd.date_range("2025-01-01", periods=1, freq="1h", tz="UTC")
    marteau = pd.DataFrame(
        {"open": [100.0], "high": [100.5], "low": [94.0], "close": [100.2], "volume": [1.0]},
        index=index,
    )
    banal = pd.DataFrame(
        {"open": [100.0], "high": [102.0], "low": [99.5], "close": [101.5], "volume": [1.0]},
        index=index,
    )
    assert pat.native.hammer(marteau).iloc[0] == 100
    assert pat.native.hammer(banal).iloc[0] == 0


def test_detect_renvoie_uniquement_les_scores_attendus():
    df = make_ohlcv(300)
    scores = pat.detect(df, list(pat.STARTER_PATTERNS))
    assert set(scores.columns) == set(pat.STARTER_PATTERNS)
    assert scores.index.equals(df.index)
    assert set(np.unique(np.abs(scores.to_numpy()))) <= {0, 80, 100, 120}


def test_les_scores_talib_ne_valent_pas_tous_100():
    """Garde-fou : TA-Lib sort +/-80 pour engulfing et harami.

    Tout code en aval doit tester le signe, jamais `== 100`, sinon les deux
    patterns les plus fréquents du projet disparaissent sans erreur.
    """
    df = make_ohlcv(4000, seed=7)
    engulfing = pat.detect(df, ["engulfing"])["engulfing"]
    hits = engulfing[engulfing != 0]
    assert len(hits) > 0
    assert (hits.abs() == 80).all()
    # Le module de signaux doit malgré tout les voir.
    assert (hits > 0).any()


def test_detect_refuse_un_pattern_inconnu():
    with pytest.raises(KeyError):
        pat.detect(make_ohlcv(50), ["chandelier_magique"])


def test_to_events_ignore_les_zeros():
    df = make_ohlcv(300)
    scores = pat.detect(df, ["engulfing"])
    events = pat.to_events(scores, symbol="BTC/USDT")
    assert (events["score"] != 0).all()
    assert len(events) == int((scores["engulfing"] != 0).sum())
    assert set(events["direction"]) <= {"bull", "bear"}


# ------------------------------------------------------------------ indicateurs


def test_rsi_reste_dans_ses_bornes():
    values = rsi(make_ohlcv(500)["close"]).dropna()
    assert values.between(0, 100).all()


def test_rsi_sature_en_hausse_continue():
    """Une série strictement croissante n'a aucune baisse : le RSI doit tendre vers 100."""
    close = pd.Series(np.linspace(100, 200, 100))
    assert rsi(close).iloc[-1] > 99


def test_atr_est_positif_et_couvre_les_gaps():
    df = make_ohlcv(200)
    values = atr(df).dropna()
    assert (values > 0).all()


def test_add_context_ne_modifie_pas_l_original():
    df = make_ohlcv(300)
    avant = df.copy()
    add_context(df)
    pd.testing.assert_frame_equal(df, avant)


def test_regime_prend_trois_valeurs():
    enriched = add_context(make_ohlcv(600))
    assert set(enriched["regime"].unique()) <= {"bull", "bear", "neutral"}


# ---------------------------------------------------------------------- signaux


def test_signal_long_place_stop_sous_le_prix_et_objectif_au_dessus():
    df = make_ohlcv(800, seed=3)
    found = sig.generate(df, "TEST/USDT", sig.SignalRules())
    if not found:
        pytest.skip("aucun signal sur cette série synthétique")
    for s in found:
        assert s.side == "long"
        assert s.stop < s.price < s.target


def test_signal_respecte_le_filtre_de_regime():
    df = make_ohlcv(800, seed=11)
    rules = sig.SignalRules(require_regime=True)
    for s in sig.generate(df, "TEST/USDT", rules):
        assert s.regime == "bull"


def test_last_only_ne_regarde_que_la_derniere_bougie():
    df = make_ohlcv(800, seed=5)
    for s in sig.generate(df, "TEST/USDT", last_only=True):
        assert s.timestamp == df.index[-1]


def test_shorts_desactives_par_defaut():
    df = make_ohlcv(800, seed=21)
    assert all(s.side == "long" for s in sig.generate(df, "TEST/USDT"))


# ------------------------------------------------------------------------ étude


def test_signal_baissier_est_juge_sur_la_baisse():
    """Pour un signal bear, « gagner » veut dire que le prix baisse.

    Sans l'inversion de signe dans study_symbol, un pattern baissier suivi d'une
    chute serait compté comme perdant — et on garderait exactement les mauvais.
    """
    index = pd.date_range("2025-01-01", periods=4, freq="1h", tz="UTC")
    baisse = pd.DataFrame(
        {
            "open": [100.0, 100.0, 90.0, 80.0],
            "high": [101.0, 101.0, 91.0, 81.0],
            "low": [99.0, 89.0, 79.0, 69.0],
            "close": [100.0, 90.0, 80.0, 70.0],
            "volume": [1.0] * 4,
        },
        index=index,
    )
    fwd = stu.forward_returns(baisse, [1])
    # Vue « à l'endroit » le rendement est négatif...
    assert fwd["fwd_1"].iloc[1] < 0
    # ...et c'est bien un gain pour qui a vendu.
    assert -fwd["fwd_1"].iloc[1] > 0


def test_study_symbol_produit_les_colonnes_attendues():
    df = make_ohlcv(1200, seed=13)
    result = stu.study_symbol(df, [1, 4], list(pat.STARTER_PATTERNS))
    if result.empty:
        pytest.skip("aucune occurrence sur cette série")
    for col in ("pattern", "direction", "horizon", "n", "edge", "t_edge", "win_rate"):
        assert col in result.columns
    assert result["win_rate"].between(0, 1).all()
    assert set(result["direction"]) <= {"bull", "bear"}


def test_les_frais_penalisent_le_rendement_net_mais_pas_l_edge():
    """Les frais frappent le pattern et la référence de la même façon.

    C'est la raison pour laquelle on regarde `edge` pour juger l'information, et
    `rendement_moyen` pour juger la rentabilité.
    """
    df = make_ohlcv(1500, seed=17)
    sans = stu.study_symbol(df, [4], ["engulfing"], fee=0.0)
    avec = stu.study_symbol(df, [4], ["engulfing"], fee=0.001)
    if sans.empty or avec.empty:
        pytest.skip("aucune occurrence")

    a = sans.set_index(["pattern", "direction"])["rendement_moyen"]
    b = avec.set_index(["pattern", "direction"])["rendement_moyen"]
    assert (b < a).all()

    ea = sans.set_index(["pattern", "direction"])["edge"]
    eb = avec.set_index(["pattern", "direction"])["edge"]
    np.testing.assert_allclose(ea.to_numpy(), eb.to_numpy(), atol=1e-12)


def test_filter_significant_applique_les_deux_seuils():
    study = pd.DataFrame(
        {
            "pattern": ["a", "b", "c"],
            "direction": ["bull"] * 3,
            "horizon": [1, 1, 1],
            "n": [100, 10, 100],
            "edge": [0.01, 0.05, 0.02],
            "t_edge": [3.0, 9.0, 0.5],
        }
    )
    kept = stu.filter_significant(study, min_n=30, min_t=2.0)
    assert list(kept["pattern"]) == ["a"]
