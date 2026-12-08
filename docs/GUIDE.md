# PatternBot

Détection de patterns techniques sur les marchés crypto, en Python.

Ce dépôt couvre les **étapes 1 et 2** du projet (récupération des données,
détection des patterns) et ajoute un outil qui n'était pas prévu mais qui s'est
révélé être le plus utile : la **mesure empirique de l'edge** de chaque pattern.

---

## Démarrage

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

```bash
python -m patternbot patterns
```

| Commande | Ce qu'elle fait |
|---|---|
| `patterns` | Affiche la bibliothèque de patterns et leur lecture |
| `universe` | Liste les paires retenues (filtre de liquidité) |
| `fetch` | Télécharge et met en cache les bougies |
| `compare` | Confronte TA-Lib et l'implémentation native |
| `study` | Mesure le rendement futur de chaque pattern |
| `scan` | Signaux sur la dernière bougie close |

Exemple complet sur 30 paires :

```bash
python -m patternbot fetch --limit 30
```

```bash
python -m patternbot study --limit 30 --no-refresh
```

Toute la configuration est dans `config.yaml`.

---

## Le résultat le plus important

L'étude a tourné sur **30 paires, un an de bougies horaires** (environ 260 000
bougies, 76 combinaisons pattern × sens × horizon testées).

**Aucun pattern chandelier ne paie ses propres frais.**

| Mesure | Résultat |
|---|---|
| Lignes rentables nettes de frais | **3 / 76** — et aucune n'est statistiquement significative |
| Lignes qui se distinguent du hasard (\|t\| ≥ 2) | **7 / 76** — dont **6 avec un edge négatif** |
| Edges bruts dépassant le coût d'un aller-retour (0.20 %) | **4 / 76** |

Concrètement : l'information contenue dans un pattern vaut entre +0.01 % et
+0.03 % de rendement, quand un aller-retour chez Binance en coûte 0.20 %. L'edge
est réel mais **dix fois trop petit pour survivre aux frais**.

Le résultat statistiquement le plus solide de toute l'étude est d'ailleurs
inversé :

| Pattern | Horizon | n | Edge | t |
|---|---|---|---|---|
| `marubozu` haussier | 1 bougie | 4 835 | −0.042 % | −2.78 |
| `marubozu` haussier | 4 bougies | 4 835 | −0.098 % | −3.50 |
| `marubozu` haussier | 12 bougies | 4 831 | −0.167 % | −3.30 |
| `marubozu` haussier | 24 bougies | 4 823 | −0.182 % | −2.38 |

Une grande bougie verte pleine est suivie, de façon constante et significative,
d'une performance **inférieure** au marché — et l'effet grandit avec l'horizon.
Acheter la force est perdant ; c'est un signal de retour à la moyenne, pas de
continuation. C'est le seul effet du tableau qui soit à la fois cohérent sur
quatre horizons et statistiquement net.

**Ce que ça ne veut pas dire.** Que les patterns sont inutiles. Ce qu'ils font
correctement, c'est *dater* un point de retournement local. Ce qu'ils ne font
pas, c'est indiquer une direction assez fiable pour payer 0.20 % à chaque
tentative. D'où l'architecture retenue : le contexte décide de la direction, le
pattern décide du moment.

---

## Écarts assumés par rapport au cahier des charges initial

### 1. `pandas-ta` → TA-Lib

`pandas-ta` **n'est plus installable** : le paquet a disparu de PyPI pour
Python 3.11, et seules subsistent des versions bêta 0.4.x exigeant Python ≥ 3.12.

Ce n'est de toute façon pas une perte. Pour les patterns chandeliers, `pandas-ta`
n'était qu'une couche mince au-dessus de TA-Lib — sans TA-Lib installé, ses
fonctions `cdl_*` ne fonctionnaient pas. La dépendance réelle a toujours été
TA-Lib.

Bonne nouvelle côté installation : TA-Lib 0.7.1 publie désormais des wheels
Windows précompilés. L'obstacle historique (compiler une bibliothèque C sous
Windows) n'existe plus — `pip install TA-Lib` suffit. Vérifié ici sur
Python 3.11 : 61 patterns disponibles, zéro compilation.

*(À noter pour plus tard : sur Raspberry Pi ARM, le wheel n'existe pas et il
faudra compiler. C'est là que le module natif sert de porte de sortie.)*

### 2. Deux moteurs de détection au lieu d'un

Le cahier des charges disait « plutôt que de les recoder à la main ». TA-Lib
reste bien le moteur de production. Mais 5 patterns sont aussi réécrits en pandas
(`patterns.native`), et la commande `compare` explique pourquoi :

```
pattern          talib   natif  communs  accord
engulfing         1643    1642     1642   99.9%
doji              1336     488      487   36.4%
hammer             262     429      101   17.1%
shooting_star       40     357       10    2.6%
```

Sur l'engulfing, les deux moteurs sont d'accord à 99.9 % : la définition est
purement géométrique, il n'y a rien à interpréter. Sur le shooting star,
l'accord tombe à **2.6 %** — TA-Lib exige une tendance haussière préalable,
calculée sur une moyenne mobile interne, là où la définition géométrique ne
regarde que la forme de la bougie. Les deux ont raison ; ce sont deux patterns
différents portant le même nom.

Sans cette comparaison, on croit tester une chose et on en teste une autre. Ces
30 lignes de code par pattern sont le prix à payer pour savoir ce qu'on mesure.

### 3. Les frais sont intégrés dès le premier backtest

Le cahier des charges prévoyait de les ignorer « dans un premier temps ». C'est
justement le point où ça se joue : les edges mesurés valent 0.01–0.03 % et un
aller-retour coûte 0.20 %. Ignorer les frais ne « simplifie » pas le premier
jet — cela inverse complètement la conclusion, et fait passer pour prometteuses
des stratégies systématiquement perdantes.

L'étude affiche donc deux colonnes distinctes, qui répondent à deux questions
différentes :

* `edge brut` — le pattern contient-il de l'information ? (frais neutralisés,
  ils frappent le pattern et la référence de la même façon)
* `net de frais` — cette information paie-t-elle le ticket d'entrée ?

### 4. Timeframe 1h, et pas 1m/5m

La question était ouverte dans le cahier des charges. Les frais tranchent : ils
sont fixes par transaction, alors que l'amplitude d'une bougie décroît avec le
timeframe. En 1 minute, le mouvement typique est du même ordre que le coût de
l'aller-retour — la stratégie perd par construction. Le 1h donne ~8 760 bougies
par an et par paire, assez pour faire des statistiques, avec des mouvements qui
dominent (un peu) les frais.

### 5. Univers filtré par liquidité, pas « toutes les paires USDT »

Sur une paire à faible volume, le spread et le slippage dépassent l'edge d'un
pattern : le backtest est flatteur parce qu'il suppose une exécution qui
n'existe pas. Les 40 paires les plus liquides (`config.yaml`) sont un point de
départ ; le filtre écarte aussi automatiquement les stablecoins — dont les plus
récents, `USD1` et `RLUSD`, apparus dans le top 10 du volume Binance et sur
lesquels aucun pattern n'a de sens.

---

## Architecture

```
patternbot/
  config.py    configuration typée depuis config.yaml
  data.py      étape 1 — ccxt, pagination, cache parquet, hygiène des données
  patterns.py  étape 2 — TA-Lib (61 patterns) + 5 implémentations natives
  context.py   régime, ATR, RSI, volume, position dans le canal
  signals.py   pattern × contexte → signal avec stop et objectif
  study.py     rendements futurs, edge vs référence, significativité
  cli.py       interface en ligne de commande
```

### Le point de vigilance central : le look-ahead bias

C'est la première cause de backtests qui brillent en simulation et perdent en
réel. Trois protections, chacune couverte par un test :

**1. La bougie en cours est retirée.** La dernière bougie renvoyée par un
exchange est encore en formation : son `close` bouge. Détecter un pattern dessus,
c'est utiliser une information qui n'existe pas encore.

Ce garde-fou a *effectivement* échoué pendant le développement, et le test l'a
attrapé : pandas 3.0 indexe en microsecondes (`datetime64[us]`) là où pandas 2
utilisait la nanoseconde. La conversion en millisecondes par division
hardcodée produisait des secondes, comparées à des millisecondes — la condition
était toujours vraie et la bougie non close n'était **jamais** retirée. Le code
force désormais l'unité explicitement (`as_unit("ms")`).

**2. L'entrée est simulée à l'ouverture de la bougie suivante.** Au moment où la
bougie `t` se ferme, aucun ordre ne peut avoir été exécuté à ce prix. L'étude
calcule donc `close[t+h] / open[t+1] - 1`, jamais `close[t+h] / close[t] - 1`.

**3. Les indicateurs sont causaux.** Un test vérifie que modifier les 50
dernières bougies ne change aucune valeur d'EMA, RSI ou ATR calculée avant.

### L'autre piège rencontré

TA-Lib ne renvoie pas toujours ±100 : l'engulfing et le harami sortent à **±80**.
Un code qui teste `score == 100` fait donc disparaître silencieusement les deux
patterns les plus fréquents du projet, sans lever la moindre erreur. Tout le code
en aval ne teste que le signe, et un test verrouille cette convention.

---

## Règle de décision de la v1

Le module `signals.py` implémente le **repli en tendance** :

```
régime haussier (prix > EMA200 et EMA50 > EMA200)
+ repli en cours (RSI < 55, prix dans le bas de son canal 20 périodes)
+ pattern chandelier haussier
+ volume au moins normal
→ candidat à l'achat, stop à 1.5 ATR, objectif à 3 ATR
```

La logique découle directement de l'étude : on ne demande au pattern que ce qu'il
sait faire — dater un point de retournement local. La direction vient de la
tendance de fond, signal bien plus robuste que la forme d'une bougie.

Sur 30 paires et un an, cela produit **589 signaux**, soit environ 1.6 par jour.
Les seuils sont des **hypothèses de départ**, pas des vérités : ils sont là pour
être testés, puis ajustés.

---

## Tests

```bash
python -m pytest tests/ -q
```

27 tests. Ils ne vérifient pas que TA-Lib détecte correctement un marteau — c'est
son travail. Ils vérifient ce qui, dans *ce* code, produirait silencieusement un
backtest faux : bougie non close, rendement futur mal aligné, indicateur qui
regarde dans le futur, signal baissier compté à l'envers, frais qui polluent
l'edge.

Deux des trois bugs décrits plus haut ont été trouvés par ces tests, pas par
relecture.

---

## Suite

**Étape 3 — backtest complet.** Ce qui manque aujourd'hui : la gestion de
position (stop, objectif, sortie sur signal opposé), l'equity curve, le drawdown
maximum. `study.py` mesure des rendements moyens, pas une courbe de capital.

**Piste à explorer en priorité.** L'étude dit que le pattern seul ne suffit pas.
La question ouverte est donc : *le filtre de contexte rend-il l'ensemble
rentable ?* Le test consiste à comparer le rendement des 589 signaux filtrés à
celui de toutes les occurrences de patterns non filtrées. Si l'écart ne dépasse
pas 0.20 %, la conclusion sera que cette famille de stratégies ne fonctionne pas
sur ces marchés — et il vaudra mieux le savoir maintenant qu'après six semaines
de paper trading.

**Étape 4 — paper trading.** Testnet Binance, plusieurs semaines, et seulement si
l'étape 3 est concluante.
