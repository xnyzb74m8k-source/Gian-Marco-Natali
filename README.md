# AI Betting Predictions

Sistema di predizione scommesse calcistiche basato su ensemble di modelli ML e analisi statistica avanzata.

> **DISCLAIMER:** Questo strumento fornisce stime statistiche a scopo informativo e didattico.
> Nessun sistema può garantire vincite nelle scommesse sportive. Gioca responsabilmente.
> Il gioco d'azzardo può causare dipendenza (Numero Verde: 800 274 274).

---

## Architettura

```
betting_ai/
├── data/
│   └── loader.py          # Caricamento dati: football-data.co.uk / dati sintetici
├── features/
│   └── engineering.py     # ELO rating, forma recente, Poisson, H2H
├── models/
│   └── predictor.py       # Ensemble: Random Forest + GBM + XGBoost + Logistic Regression
├── schedina/
│   └── generator.py       # Generatore schedina con filtro value bet (Kelly criterion)
└── utils/
    └── display.py          # Output Rich per terminale
```

## Modelli e Feature

### Modelli ML (Ensemble con pesi da cross-validation)
- **Random Forest** (200 alberi, calibrato isotonicamente)
- **Gradient Boosting** (150 estimatori, learning_rate=0.05)
- **XGBoost** (se installato)
- **Logistic Regression** (multinomiale, come baseline)

### Feature Engineering
| Feature | Descrizione |
|---------|-------------|
| ELO rating | Rating dinamico aggiornato partita per partita |
| Forma recente | Punti, gol fatti/subiti, % vittorie (ultime 5) |
| Poisson strengths | Forza attacco/difesa normalizzata (Dixon-Coles) |
| Distribuzione Poisson | Probabilità 1X2, Over/Under, BTTS dalla matrice gol |
| Head-to-Head | Win rate, % pareggi, media gol negli ultimi 10 scontri |

### Mercati Predetti
- **1X2**: Vittoria Casa / Pareggio / Vittoria Ospite
- **Over/Under 2.5**: più o meno di 2.5 gol totali
- **BTTS**: entrambe le squadre segnano (Goal/Goal)

## Installazione

```bash
pip install -r requirements.txt
```

## Utilizzo

### Demo rapido (dati sintetici)
```bash
python main.py demo
```

### Addestramento su dati reali
```bash
# Serie A, ultime 3 stagioni (richiede connessione internet)
python main.py train --league serie_a --seasons "2021,2022,2023"
```

### Predizione singola partita
```bash
python main.py predict --home "Inter" --away "Juventus" \
    --odds-h 2.10 --odds-d 3.30 --odds-a 3.50
```

### Genera schedina da file fixture
```bash
python main.py schedina --fixtures-file fixtures_example.json \
    --min-ev 0.05 --bankroll 100
```

## Formato fixtures JSON

```json
[
  {
    "home": "Inter",
    "away": "Juventus",
    "odds": {
      "H": 2.10, "D": 3.30, "A": 3.50,
      "OVER25": 1.85, "UNDER25": 1.95,
      "BTTS_YES": 1.90, "BTTS_NO": 1.80
    }
  }
]
```

Le quote sono opzionali: se assenti, vengono stimate automaticamente applicando un margine del 8%.

## Kelly Criterion

Lo stake suggerito usa il **Half-Kelly** (Kelly frazionale al 50%):

```
stake = bankroll × (b×p - q) / b × 0.5
```

dove `b = quota - 1`, `p = probabilità modello`, `q = 1 - p`.

## Leghe Supportate (dati storici gratuiti)

| Chiave | Campionato |
|--------|-----------|
| `serie_a` | Serie A (Italia) |
| `serie_b` | Serie B (Italia) |
| `premier` | Premier League (Inghilterra) |
| `la_liga` | La Liga (Spagna) |
| `bundesliga` | Bundesliga (Germania) |
| `ligue1` | Ligue 1 (Francia) |
| `eredivisie` | Eredivisie (Olanda) |

Fonte dati: [football-data.co.uk](https://www.football-data.co.uk)
