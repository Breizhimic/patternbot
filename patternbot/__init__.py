"""PatternBot — détection de patterns techniques sur données crypto.

Modules :
  config   : chargement de la configuration (config.yaml)
  data     : récupération + cache des bougies OHLCV via ccxt
  patterns : détection des patterns chandeliers (TA-Lib + implémentation native)
  context  : indicateurs de contexte (tendance, volatilité, volume)
  signals  : combinaison pattern x contexte -> signal exploitable
  study    : mesure empirique du rendement futur de chaque pattern
"""

__version__ = "0.1.0"
