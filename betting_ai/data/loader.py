"""
Caricamento dati storici partite.
Supporta: football-data.co.uk CSV, API football-data.org, dati locali.
"""

import os
import io
import requests
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional

# URL base per dati storici gratuiti (football-data.co.uk)
FOOTBALL_DATA_BASE = "https://www.football-data.co.uk/mmz4281"

LEAGUE_CODES = {
    "serie_a":      ("I1", "Italy"),
    "serie_b":      ("I2", "Italy"),
    "premier":      ("E0", "England"),
    "championship": ("E1", "England"),
    "la_liga":      ("SP1", "Spain"),
    "bundesliga":   ("D1", "Germany"),
    "ligue1":       ("F1", "France"),
    "eredivisie":   ("N1", "Netherlands"),
    "primeira":     ("P1", "Portugal"),
    "jupiler":      ("B1", "Belgium"),
}

CORE_COLS = [
    "Date", "HomeTeam", "AwayTeam",
    "FTHG", "FTAG", "FTR",   # Full-time goals & result
    "HTHG", "HTAG", "HTR",   # Half-time
    "HS", "AS",               # Shots
    "HST", "AST",             # Shots on target
    "HC", "AC",               # Corners
    "HY", "AY",               # Yellow cards
    "HR", "AR",               # Red cards
    # Odds (B365 = Bet365)
    "B365H", "B365D", "B365A",
]

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw"


def _season_str(season_start: int) -> str:
    """2023 -> '2324'"""
    return f"{str(season_start)[2:]}{str(season_start + 1)[2:]}"


def fetch_season(league: str, season_start: int, cache: bool = True) -> pd.DataFrame:
    """Scarica una stagione da football-data.co.uk."""
    code, _ = LEAGUE_CODES[league]
    season = _season_str(season_start)
    url = f"{FOOTBALL_DATA_BASE}/{season}/{code}.csv"

    cache_path = DATA_DIR / f"{league}_{season}.csv"
    if cache and cache_path.exists():
        return _load_csv(cache_path)

    resp = requests.get(url, timeout=15)
    resp.raise_for_status()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(resp.content)
    return _load_csv(cache_path)


def _load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin-1")
    # Mantieni solo colonne disponibili tra quelle core
    cols = [c for c in CORE_COLS if c in df.columns]
    df = df[cols].copy()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def load_multi_season(
    league: str,
    seasons: list[int],
    cache: bool = True,
) -> pd.DataFrame:
    """Carica e concatena più stagioni."""
    frames = []
    for s in seasons:
        try:
            frames.append(fetch_season(league, s, cache=cache))
        except Exception as e:
            print(f"[warn] {league} {s}/{s+1}: {e}")
    if not frames:
        raise ValueError("Nessun dato caricato.")
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def load_sample_data() -> pd.DataFrame:
    """Genera dati sintetici realistici per testing offline."""
    rng = np.random.default_rng(42)
    teams = [
        "Juventus", "Inter", "Milan", "Napoli", "Roma", "Lazio",
        "Atalanta", "Fiorentina", "Bologna", "Torino",
        "Udinese", "Sassuolo", "Verona", "Empoli", "Lecce",
        "Monza", "Salernitana", "Cagliari", "Frosinone", "Genoa",
    ]
    n_matchdays = 38
    records = []
    base_date = pd.Timestamp("2023-08-20")

    # Ogni squadra ha una forza latente
    strength = {t: rng.normal(0, 0.5) for t in teams}

    for md in range(n_matchdays):
        shuffled = rng.permutation(teams)
        pairs = [(shuffled[i], shuffled[i + 1]) for i in range(0, len(teams), 2)]
        match_date = base_date + pd.Timedelta(weeks=md)
        for home, away in pairs:
            h_lambda = max(0.3, 1.4 + 0.3 + strength[home] - strength[away])
            a_lambda = max(0.3, 1.1 - 0.3 + strength[away] - strength[home])
            hg = int(rng.poisson(h_lambda))
            ag = int(rng.poisson(a_lambda))
            ftr = "H" if hg > ag else ("A" if ag > hg else "D")
            records.append({
                "Date": match_date,
                "HomeTeam": home,
                "AwayTeam": away,
                "FTHG": hg,
                "FTAG": ag,
                "FTR": ftr,
                "HS": int(rng.integers(4, 20)),
                "AS": int(rng.integers(3, 16)),
                "HST": int(rng.integers(1, 9)),
                "AST": int(rng.integers(1, 7)),
                "HC": int(rng.integers(2, 12)),
                "AC": int(rng.integers(2, 10)),
                # Quote sintetiche vicino al valore reale
                "B365H": round(1 / (0.45 + rng.normal(0, 0.08)), 2),
                "B365D": round(1 / (0.28 + rng.normal(0, 0.04)), 2),
                "B365A": round(1 / (0.30 + rng.normal(0, 0.07)), 2),
            })

    df = pd.DataFrame(records)
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def get_upcoming_fixtures(
    home_teams: list[str],
    away_teams: list[str],
    date: Optional[str] = None,
) -> pd.DataFrame:
    """Crea un DataFrame di partite future da predire."""
    rows = []
    for h, a in zip(home_teams, away_teams):
        rows.append({"HomeTeam": h, "AwayTeam": a})
    df = pd.DataFrame(rows)
    df["Date"] = pd.Timestamp(date) if date else pd.Timestamp.now()
    return df
