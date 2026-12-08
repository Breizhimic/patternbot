# PatternBot

Étude statistique des figures de chandeliers japonais sur le marché crypto.
Le projet récupère les données, détecte les patterns, puis mesure leur
rendement réel par rapport au marché, frais compris.

![Edge mesuré de chaque pattern](docs/apercu.png)

## Résultat

Étude sur **30 paires Binance**, un an de bougies horaires (environ 260 000
bougies), 76 combinaisons pattern × sens × horizon.

| Mesure | Résultat |
|---|---|
| Combinaisons rentables après frais | 3 / 76, aucune significative |
| Combinaisons qui se distinguent du hasard (\|t\| ≥ 2) | 7 / 76, dont 6 avec un edge négatif |
| Edges bruts supérieurs au coût d'un aller-retour (0,20 %) | 4 / 76 |

**Aucun pattern ne paie ses propres frais.** L'information contenue dans un
pattern existe mais elle est environ dix fois plus petite que le coût d'une
transaction. Le résultat le plus solide est même inversé : une grande bougie
verte (marubozu haussier) est suivie d'une performance inférieure au marché,
de façon significative sur quatre horizons.

## Méthode

- Univers filtré sur la liquidité : sur une paire peu échangée, le spread
  dépasse l'edge et le backtest devient flatteur.
- Bougies closes uniquement, rendements futurs alignés sans regarder l'avenir.
- Comparaison à une référence (rendement moyen du marché sur la même période),
  pas à zéro.
- Frais intégrés dès la première mesure.
- Chaque pattern est implémenté nativement et confronté à TA-Lib.

## Stack

Python, ccxt, pandas, NumPy, TA-Lib, Parquet, pytest.

## Utilisation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python -m patternbot fetch --limit 30
python -m patternbot study --limit 30 --no-refresh
```

| Commande | Rôle |
|---|---|
| `patterns` | bibliothèque de patterns |
| `universe` | paires retenues après filtre de liquidité |
| `fetch` | téléchargement et cache des bougies |
| `compare` | TA-Lib contre implémentation native |
| `study` | rendement futur et edge de chaque pattern |
| `scan` | signaux sur la dernière bougie close |

## Suite possible

Un backtest complet avec gestion de position et courbe de capital. L'étude
actuelle mesure des rendements moyens, ce qui suffit à écarter l'idée d'une
stratégie fondée sur ces seuls patterns.

## Documentation

[docs/GUIDE.md](docs/GUIDE.md) : résultats détaillés et choix de conception.
