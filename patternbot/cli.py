"""Interface en ligne de commande.

    python -m patternbot patterns          # la bibliothèque de patterns
    python -m patternbot universe          # les paires retenues
    python -m patternbot fetch             # télécharge et met en cache
    python -m patternbot compare           # TA-Lib vs implémentation native
    python -m patternbot study             # mesure l'edge de chaque pattern
    python -m patternbot scan              # signaux sur la dernière bougie close
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

from . import patterns as pat
from . import signals as sig
from . import study as stu
from .config import PROJECT_ROOT, load_config
from .data import DataFeed

# Quand la sortie est redirigée (fichier, `| Select-Object`, CI), rich ne peut
# pas mesurer le terminal et retombe à 80 colonnes, ce qui hache les tableaux.
# On lui donne alors une largeur utilisable ; en terminal interactif il mesure
# tout seul et cette valeur est ignorée.
console = Console(width=None if sys.stdout.isatty() else 150)


def _feed(cfg) -> DataFeed:
    return DataFeed(exchange_id=cfg.data.exchange, cache_dir=cfg.cache_path)


def _resolve_symbols(cfg, feed: DataFeed, limit: int | None = None) -> list[str]:
    if cfg.universe.explicit:
        symbols = list(cfg.universe.explicit)
    else:
        symbols = feed.universe(
            quote=cfg.universe.quote,
            top_n=cfg.universe.top_n,
            min_quote_volume=cfg.universe.min_quote_volume,
            exclude_patterns=cfg.universe.exclude_patterns,
        )
    return symbols[:limit] if limit else symbols


def _load(cfg, feed: DataFeed, symbols: list[str], refresh: bool = True) -> dict:
    with console.status("[cyan]Chargement des bougies...") as status:
        def progress(i, total, symbol):
            status.update(f"[cyan]{i}/{total}  {symbol}")

        return feed.load_many(
            symbols,
            timeframe=cfg.data.timeframe,
            lookback_days=cfg.data.lookback_days,
            refresh=refresh,
            on_progress=progress,
        )


# --------------------------------------------------------------------- commandes


def cmd_patterns(args, cfg) -> int:
    table = Table(title="Bibliothèque de patterns", show_lines=False)
    table.add_column("clé", style="cyan")
    table.add_column("TA-Lib", style="dim")
    table.add_column("n", justify="right")
    table.add_column("sens")
    table.add_column("lecture")

    for key in pat.available_patterns():
        spec = pat.PATTERN_LIBRARY[key]
        star = "*" if key in pat.STARTER_PATTERNS else " "
        table.add_row(f"{star}{spec.key}", spec.talib_name, str(spec.bars), spec.direction, spec.description)

    console.print(table)
    console.print("[dim]* = sélection de démarrage recommandée[/dim]")
    console.print(f"[dim]TA-Lib disponible : {pat.TALIB_AVAILABLE}[/dim]")
    return 0


def cmd_universe(args, cfg) -> int:
    feed = _feed(cfg)
    with console.status("[cyan]Récupération des tickers..."):
        symbols = _resolve_symbols(cfg, feed, args.limit)

    table = Table(title=f"Univers — {cfg.data.exchange} / {cfg.universe.quote}")
    table.add_column("#", justify="right", style="dim")
    table.add_column("paire", style="cyan")
    for i, symbol in enumerate(symbols, start=1):
        table.add_row(str(i), symbol)
    console.print(table)
    console.print(f"[green]{len(symbols)} paires[/green] — timeframe {cfg.data.timeframe}")
    return 0


def cmd_fetch(args, cfg) -> int:
    feed = _feed(cfg)
    symbols = _resolve_symbols(cfg, feed, args.limit)
    data = _load(cfg, feed, symbols)

    table = Table(title="Données en cache")
    table.add_column("paire", style="cyan")
    table.add_column("bougies", justify="right")
    table.add_column("début", style="dim")
    table.add_column("fin", style="dim")
    for symbol, df in data.items():
        table.add_row(
            symbol,
            str(len(df)),
            df.index[0].strftime("%Y-%m-%d %H:%M"),
            df.index[-1].strftime("%Y-%m-%d %H:%M"),
        )
    console.print(table)
    console.print(f"[green]{len(data)} paires téléchargées[/green] -> {cfg.cache_path}")
    return 0


def cmd_compare(args, cfg) -> int:
    feed = _feed(cfg)
    symbol = args.symbol or "BTC/USDT"
    df = feed.load(symbol, cfg.data.timeframe, cfg.data.lookback_days)
    console.print(f"[cyan]{symbol}[/cyan] — {len(df)} bougies {cfg.data.timeframe}")

    result = pat.compare_engines(df)
    table = Table(title="TA-Lib vs implémentation native")
    for col in result.columns:
        table.add_column(col, justify="right" if col != "pattern" else "left")
    for _, row in result.iterrows():
        accord = "—" if pd.isna(row["accord_jaccard"]) else f"{row['accord_jaccard']:.1%}"
        table.add_row(row["pattern"], str(row["talib"]), str(row["natif"]), str(row["communs"]), accord)
    console.print(table)
    console.print(
        "[dim]Un accord faible n'est pas un bug : TA-Lib exige un contexte de tendance\n"
        "préalable que notre version, purement géométrique, ignore.[/dim]"
    )
    return 0


def cmd_study(args, cfg) -> int:
    feed = _feed(cfg)
    symbols = _resolve_symbols(cfg, feed, args.limit)
    data = _load(cfg, feed, symbols, refresh=not args.no_refresh)
    if not data:
        console.print("[red]Aucune donnée chargée.[/red]")
        return 1

    console.print(f"[cyan]Étude sur {len(data)} paires, horizons {cfg.study.horizons}[/cyan]")
    result = stu.study_universe(data, cfg.study.horizons, fee=args.fee)
    if result.empty:
        console.print("[red]Aucune occurrence exploitable.[/red]")
        return 1

    out_dir = PROJECT_ROOT / "data" / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"study_{cfg.data.timeframe}.csv"
    result.to_csv(out_file, index=False)

    for horizon in cfg.study.horizons:
        subset = result[result["horizon"] == horizon].head(args.top)
        table = Table(title=f"Horizon {horizon} bougies — frais {args.fee:.2%} par côté")
        table.add_column("pattern", style="cyan")
        table.add_column("sens")
        table.add_column("n", justify="right")
        table.add_column("net de frais", justify="right")
        table.add_column("win rate", justify="right")
        table.add_column("edge brut", justify="right")
        table.add_column("t_edge", justify="right")

        for _, row in subset.iterrows():
            edge, net = row["edge"], row["rendement_moyen"]
            table.add_row(
                row["pattern"],
                row["direction"],
                str(int(row["n"])),
                f"[{'green' if net > 0 else 'red'}]{net:+.3%}[/]",
                f"{row['win_rate']:.1%}",
                f"[{'green' if edge > 0 else 'red'}]{edge:+.3%}[/]",
                f"{row['t_edge']:+.2f}" if pd.notna(row["t_edge"]) else "—",
            )
        console.print(table)

    significant = stu.filter_significant(result, min_n=cfg.study.min_occurrences)
    profitable = result[result["rendement_moyen"] > 0]
    console.print(
        f"\n[bold]{len(significant)}[/bold] / {len(result)} lignes se distinguent du marché "
        f"(n>={cfg.study.min_occurrences}, |t_edge|>=2)."
    )
    console.print(
        f"[bold]{len(profitable)}[/bold] / {len(result)} lignes sont rentables une fois "
        f"les frais payés ({2 * args.fee:.2%} l'aller-retour)."
    )
    console.print(f"[dim]Résultat complet : {out_file}[/dim]")
    return 0


def cmd_scan(args, cfg) -> int:
    feed = _feed(cfg)
    symbols = _resolve_symbols(cfg, feed, args.limit)
    data = _load(cfg, feed, symbols, refresh=not args.no_refresh)

    rules = sig.SignalRules(allow_short=args.allow_short)
    found: list[sig.Signal] = []
    for symbol, df in data.items():
        found.extend(sig.generate(df, symbol, rules, last_only=not args.history))

    if not found:
        console.print("[yellow]Aucun signal sur la dernière bougie close.[/yellow]")
        console.print("[dim]C'est le cas normal : les filtres de contexte sont "
                      "volontairement sélectifs.[/dim]")
        return 0

    frame = sig.to_frame(found)
    shown = frame.tail(args.top)
    table = Table(title=f"Signaux — {len(found)} détecté(s), {len(shown)} affiché(s)")
    table.add_column("date", style="dim", no_wrap=True)
    table.add_column("paire", style="cyan", no_wrap=True)
    table.add_column("sens", no_wrap=True)
    table.add_column("pattern", max_width=22, no_wrap=True)
    table.add_column("prix", justify="right", no_wrap=True)
    table.add_column("stop", justify="right", no_wrap=True)
    table.add_column("objectif", justify="right", no_wrap=True)
    table.add_column("RSI", justify="right", no_wrap=True)
    table.add_column("canal", justify="right", no_wrap=True)
    table.add_column("vol", justify="right", no_wrap=True)

    for _, row in shown.iterrows():
        color = "green" if row["side"] == "long" else "red"
        # Le canal n'apparaît que dans les raisons ; on le relit pour l'afficher
        # en colonne plutôt qu'en phrase, beaucoup plus dense à lire.
        canal = next(
            (part.split("(")[-1].rstrip(")") for part in row["reasons"].split(" | ") if "canal" in part),
            "—",
        )
        table.add_row(
            row["timestamp"].strftime("%m-%d %H:%M"),
            row["symbol"],
            f"[{color}]{row['side']}[/{color}]",
            row["pattern"],
            f"{row['price']:.6g}",
            f"{row['stop']:.6g}",
            f"{row['target']:.6g}",
            f"{row['rsi']:.0f}",
            canal,
            f"x{row['volume_ratio']:.2f}",
        )
    console.print(table)

    par_paire = frame["symbol"].value_counts()
    console.print(
        f"[dim]Répartition : {len(par_paire)} paires concernées, "
        f"max {int(par_paire.iloc[0])} signaux sur {par_paire.index[0]}[/dim]"
    )

    out_dir = PROJECT_ROOT / "data" / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "signals.csv"
    frame.to_csv(out_file, mode="a", header=not out_file.exists(), index=False)
    console.print(f"[dim]Journalisé dans {out_file}[/dim]")
    return 0


# ------------------------------------------------------------------------ entrée


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="patternbot", description="Détection de patterns crypto")
    parser.add_argument("--config", help="chemin d'un config.yaml alternatif")
    parser.add_argument("-v", "--verbose", action="store_true", help="logs détaillés")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("patterns", help="liste la bibliothèque de patterns").set_defaults(func=cmd_patterns)

    p = sub.add_parser("universe", help="affiche les paires retenues")
    p.add_argument("--limit", type=int, help="ne garder que les N premières")
    p.set_defaults(func=cmd_universe)

    p = sub.add_parser("fetch", help="télécharge et met en cache les bougies")
    p.add_argument("--limit", type=int)
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("compare", help="compare TA-Lib et l'implémentation native")
    p.add_argument("--symbol", help="paire à analyser (défaut BTC/USDT)")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("study", help="mesure le rendement futur de chaque pattern")
    p.add_argument("--limit", type=int)
    p.add_argument("--top", type=int, default=12, help="lignes affichées par horizon")
    p.add_argument("--fee", type=float, default=stu.DEFAULT_FEE, help="frais par côté (0.001 = 0.1%%)")
    p.add_argument("--no-refresh", action="store_true", help="utiliser le cache sans appeler l'exchange")
    p.set_defaults(func=cmd_study)

    p = sub.add_parser("scan", help="signaux sur la dernière bougie close")
    p.add_argument("--limit", type=int)
    p.add_argument("--history", action="store_true", help="tout l'historique, pas seulement la dernière bougie")
    p.add_argument("--allow-short", action="store_true")
    p.add_argument("--no-refresh", action="store_true")
    p.add_argument("--top", type=int, default=25, help="nombre de signaux affichés")
    p.set_defaults(func=cmd_scan)

    return parser


def _force_utf8() -> None:
    """Sous Windows, la console utilise cp1252 et mange les accents.

    On force l'UTF-8 sur les flux de sortie plutôt que de demander à
    l'utilisateur de positionner PYTHONIOENCODING à chaque lancement.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def main(argv: list[str] | None = None) -> int:
    _force_utf8()
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    try:
        return args.func(args, cfg)
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrompu.[/yellow]")
        return 130


if __name__ == "__main__":
    sys.exit(main())
