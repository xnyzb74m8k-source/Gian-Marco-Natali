"""
Feature engineering per predizione partite calcistiche.
Calcola: forma recente, ELO rating, statistiche H2H, Poisson attack/defence.
"""

import numpy as np
import pandas as pd
from scipy.stats import poisson


# ---------------------------------------------------------------------------
# ELO
# ---------------------------------------------------------------------------

ELO_K = 20
ELO_DEFAULT = 1500


def _elo_expected(ra: float, rb: float) -> float:
    return 1 / (1 + 10 ** ((rb - ra) / 400))


def compute_elo_ratings(df: pd.DataFrame) -> dict[str, float]:
    """Calcola i rating ELO finali iterando sulle partite storiche."""
    ratings: dict[str, float] = {}

    for _, row in df.iterrows():
        h, a = row["HomeTeam"], row["AwayTeam"]
        rh = ratings.get(h, ELO_DEFAULT)
        ra = ratings.get(a, ELO_DEFAULT)

        eh = _elo_expected(rh, ra)
        ea = _elo_expected(ra, rh)

        ftr = row["FTR"]
        if ftr == "H":
            sh, sa = 1.0, 0.0
        elif ftr == "A":
            sh, sa = 0.0, 1.0
        else:
            sh, sa = 0.5, 0.5

        ratings[h] = rh + ELO_K * (sh - eh)
        ratings[a] = ra + ELO_K * (sa - ea)

    return ratings


def build_elo_series(df: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge colonne ELO pre-partita al DataFrame storico."""
    ratings: dict[str, float] = {}
    elo_h, elo_a = [], []

    for _, row in df.iterrows():
        h, a = row["HomeTeam"], row["AwayTeam"]
        rh = ratings.get(h, ELO_DEFAULT)
        ra = ratings.get(a, ELO_DEFAULT)
        elo_h.append(rh)
        elo_a.append(ra)

        eh = _elo_expected(rh, ra)
        ea = _elo_expected(ra, rh)
        ftr = row["FTR"]
        if ftr == "H":
            sh, sa = 1.0, 0.0
        elif ftr == "A":
            sh, sa = 0.0, 1.0
        else:
            sh, sa = 0.5, 0.5

        ratings[h] = rh + ELO_K * (sh - eh)
        ratings[a] = ra + ELO_K * (sa - ea)

    df = df.copy()
    df["elo_home"] = elo_h
    df["elo_away"] = elo_a
    df["elo_diff"] = df["elo_home"] - df["elo_away"]
    return df


# ---------------------------------------------------------------------------
# Forma recente
# ---------------------------------------------------------------------------

def _points(ftr: str, side: str) -> float:
    if ftr == side:
        return 3.0
    if ftr == "D":
        return 1.0
    return 0.0


def _form_stats(team_games: pd.DataFrame, n: int = 5) -> dict:
    """Calcola statistiche medie sulle ultime n partite di una squadra."""
    recent = team_games.tail(n)
    if len(recent) == 0:
        return {
            "form_pts": 1.0, "form_gf": 1.2, "form_ga": 1.2,
            "form_shots": 10.0, "form_sot": 4.0, "form_wins": 0.33,
        }
    pts = recent["pts"].mean()
    return {
        "form_pts":   pts,
        "form_gf":    recent["gf"].mean(),
        "form_ga":    recent["ga"].mean(),
        "form_shots": recent["shots"].mean() if "shots" in recent.columns else 10.0,
        "form_sot":   recent["sot"].mean() if "sot" in recent.columns else 4.0,
        "form_wins":  (recent["pts"] == 3).mean(),
    }


def build_team_game_log(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Costruisce un log cronologico per ogni squadra (home + away)."""
    logs: dict[str, list] = {}

    for _, row in df.iterrows():
        h, a = row["HomeTeam"], row["AwayTeam"]
        hg, ag = row["FTHG"], row["FTAG"]
        ftr = row["FTR"]

        for team, gf, ga, side in [(h, hg, ag, "H"), (a, ag, hg, "A")]:
            pts = _points(ftr, side)
            entry = {
                "date": row["Date"],
                "pts": pts,
                "gf": gf,
                "ga": ga,
                "shots": row.get("HS" if side == "H" else "AS", np.nan),
                "sot":   row.get("HST" if side == "H" else "AST", np.nan),
            }
            logs.setdefault(team, []).append(entry)

    return {t: pd.DataFrame(v) for t, v in logs.items()}


# ---------------------------------------------------------------------------
# Poisson attack/defence
# ---------------------------------------------------------------------------

def compute_poisson_strengths(df: pd.DataFrame) -> dict[str, dict]:
    """
    Dixon-Coles semplificato: stima forza attacco/difesa home & away.
    Restituisce dict {team: {att_h, def_h, att_a, def_a}}.
    """
    avg_home_goals = df["FTHG"].mean()
    avg_away_goals = df["FTAG"].mean()

    teams = set(df["HomeTeam"].tolist() + df["AwayTeam"].tolist())
    strengths: dict[str, dict] = {t: {"att_h": 1.0, "def_h": 1.0, "att_a": 1.0, "def_a": 1.0} for t in teams}

    for team in teams:
        home_matches = df[df["HomeTeam"] == team]
        away_matches = df[df["AwayTeam"] == team]

        if len(home_matches) > 0:
            strengths[team]["att_h"] = (home_matches["FTHG"].mean() / avg_home_goals) if avg_home_goals > 0 else 1.0
            strengths[team]["def_h"] = (home_matches["FTAG"].mean() / avg_away_goals) if avg_away_goals > 0 else 1.0

        if len(away_matches) > 0:
            strengths[team]["att_a"] = (away_matches["FTAG"].mean() / avg_away_goals) if avg_away_goals > 0 else 1.0
            strengths[team]["def_a"] = (away_matches["FTHG"].mean() / avg_home_goals) if avg_home_goals > 0 else 1.0

    return strengths


def poisson_probabilities(
    home: str,
    away: str,
    strengths: dict,
    avg_home: float,
    avg_away: float,
    max_goals: int = 8,
) -> dict:
    """
    Calcola probabilità 1X2 e over/under usando distribuzione di Poisson.
    """
    hs = strengths.get(home, {"att_h": 1.0, "def_h": 1.0})
    as_ = strengths.get(away, {"att_a": 1.0, "def_a": 1.0})

    lambda_h = avg_home * hs.get("att_h", 1.0) * as_.get("def_a", 1.0)
    lambda_a = avg_away * as_.get("att_a", 1.0) * hs.get("def_h", 1.0)

    lambda_h = max(0.3, lambda_h)
    lambda_a = max(0.3, lambda_a)

    # Matrice score
    score_matrix = np.outer(
        [poisson.pmf(i, lambda_h) for i in range(max_goals + 1)],
        [poisson.pmf(j, lambda_a) for j in range(max_goals + 1)],
    )

    p_home = float(np.sum(np.tril(score_matrix, -1)))
    p_draw = float(np.sum(np.diag(score_matrix)))
    p_away = float(np.sum(np.triu(score_matrix, 1)))

    # Over/Under 2.5
    p_over25 = 0.0
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            if i + j > 2:
                p_over25 += score_matrix[i, j]

    # BTTS (both teams to score)
    p_btts = 1 - poisson.cdf(0, lambda_h) * 1 - poisson.cdf(0, lambda_a)
    p_btts = float((1 - poisson.pmf(0, lambda_h)) * (1 - poisson.pmf(0, lambda_a)))

    return {
        "p_home": p_home,
        "p_draw": p_draw,
        "p_away": p_away,
        "p_over25": float(p_over25),
        "p_btts": p_btts,
        "lambda_home": lambda_h,
        "lambda_away": lambda_a,
    }


# ---------------------------------------------------------------------------
# Head-to-head
# ---------------------------------------------------------------------------

def h2h_stats(df: pd.DataFrame, home: str, away: str, n: int = 10) -> dict:
    """Statistiche testa a testa tra due squadre."""
    mask = (
        ((df["HomeTeam"] == home) & (df["AwayTeam"] == away)) |
        ((df["HomeTeam"] == away) & (df["AwayTeam"] == home))
    )
    h2h = df[mask].tail(n)

    if len(h2h) == 0:
        return {"h2h_home_win_rate": 0.33, "h2h_draw_rate": 0.28, "h2h_away_win_rate": 0.39, "h2h_avg_goals": 2.5}

    direct = h2h[(h2h["HomeTeam"] == home) & (h2h["AwayTeam"] == away)]
    n_direct = len(direct)
    home_wins = (direct["FTR"] == "H").sum() if n_direct > 0 else 0
    draws = (direct["FTR"] == "D").sum() if n_direct > 0 else 0
    away_wins = (direct["FTR"] == "A").sum() if n_direct > 0 else 0
    total = max(n_direct, 1)

    avg_goals = (h2h["FTHG"] + h2h["FTAG"]).mean()

    return {
        "h2h_home_win_rate": home_wins / total,
        "h2h_draw_rate": draws / total,
        "h2h_away_win_rate": away_wins / total,
        "h2h_avg_goals": float(avg_goals),
    }


# ---------------------------------------------------------------------------
# Feature matrix builder
# ---------------------------------------------------------------------------

def build_feature_matrix(
    df: pd.DataFrame,
    form_window: int = 5,
) -> pd.DataFrame:
    """
    Costruisce la matrice di feature per il training del modello ML.
    Ogni riga = una partita con feature calcolate PRIMA della partita stessa.
    """
    df = df.copy().reset_index(drop=True)

    elo_df = build_elo_series(df)

    feature_rows = []
    target = []

    # Progressivo: per ogni partita usa solo dati storici precedenti
    for idx in range(len(df)):
        row = df.iloc[idx]
        history = df.iloc[:idx]

        home, away = row["HomeTeam"], row["AwayTeam"]

        # ELO pre-partita
        elo_h = elo_df.iloc[idx]["elo_home"]
        elo_a = elo_df.iloc[idx]["elo_away"]

        # Forma
        if len(history) > 0:
            log = build_team_game_log(history)
            h_form = _form_stats(log.get(home, pd.DataFrame()), form_window)
            a_form = _form_stats(log.get(away, pd.DataFrame()), form_window)
            h2h = h2h_stats(history, home, away)

            avg_h = history["FTHG"].mean() if len(history) > 0 else 1.35
            avg_a = history["FTAG"].mean() if len(history) > 0 else 1.10
            strengths = compute_poisson_strengths(history)
            pois = poisson_probabilities(home, away, strengths, avg_h, avg_a)
        else:
            h_form = _form_stats(pd.DataFrame())
            a_form = _form_stats(pd.DataFrame())
            h2h = h2h_stats(pd.DataFrame(columns=["HomeTeam", "AwayTeam", "FTR", "FTHG", "FTAG"]), home, away)
            pois = {"p_home": 0.45, "p_draw": 0.28, "p_away": 0.27, "p_over25": 0.52, "p_btts": 0.48,
                    "lambda_home": 1.35, "lambda_away": 1.10}

        feat = {
            "elo_home": elo_h,
            "elo_away": elo_a,
            "elo_diff": elo_h - elo_a,
            # Forma casa
            "h_form_pts": h_form["form_pts"],
            "h_form_gf": h_form["form_gf"],
            "h_form_ga": h_form["form_ga"],
            "h_form_wins": h_form["form_wins"],
            # Forma trasferta
            "a_form_pts": a_form["form_pts"],
            "a_form_gf": a_form["form_gf"],
            "a_form_ga": a_form["form_ga"],
            "a_form_wins": a_form["form_wins"],
            # Differenziali forma
            "form_pts_diff": h_form["form_pts"] - a_form["form_pts"],
            "form_gf_diff": h_form["form_gf"] - a_form["form_gf"],
            # H2H
            **h2h,
            # Poisson
            "pois_p_home": pois["p_home"],
            "pois_p_draw": pois["p_draw"],
            "pois_p_away": pois["p_away"],
            "pois_over25": pois["p_over25"],
            "pois_btts": pois["p_btts"],
            "lambda_home": pois["lambda_home"],
            "lambda_away": pois["lambda_away"],
        }
        feature_rows.append(feat)

        ftr = row["FTR"]
        target.append({"1X2": ftr, "over25": int((row["FTHG"] + row["FTAG"]) > 2)})

    feat_df = pd.DataFrame(feature_rows)
    target_df = pd.DataFrame(target)
    return feat_df, target_df


def build_prediction_features(
    home: str,
    away: str,
    history: pd.DataFrame,
    form_window: int = 5,
) -> pd.DataFrame:
    """Feature vector per una singola partita da predire."""
    elos = compute_elo_ratings(history)
    elo_h = elos.get(home, ELO_DEFAULT)
    elo_a = elos.get(away, ELO_DEFAULT)

    log = build_team_game_log(history)
    h_form = _form_stats(log.get(home, pd.DataFrame()), form_window)
    a_form = _form_stats(log.get(away, pd.DataFrame()), form_window)
    h2h = h2h_stats(history, home, away)

    avg_h = history["FTHG"].mean()
    avg_a = history["FTAG"].mean()
    strengths = compute_poisson_strengths(history)
    pois = poisson_probabilities(home, away, strengths, avg_h, avg_a)

    feat = {
        "elo_home": elo_h,
        "elo_away": elo_a,
        "elo_diff": elo_h - elo_a,
        "h_form_pts": h_form["form_pts"],
        "h_form_gf": h_form["form_gf"],
        "h_form_ga": h_form["form_ga"],
        "h_form_wins": h_form["form_wins"],
        "a_form_pts": a_form["form_pts"],
        "a_form_gf": a_form["form_gf"],
        "a_form_ga": a_form["form_ga"],
        "a_form_wins": a_form["form_wins"],
        "form_pts_diff": h_form["form_pts"] - a_form["form_pts"],
        "form_gf_diff": h_form["form_gf"] - a_form["form_gf"],
        **h2h,
        "pois_p_home": pois["p_home"],
        "pois_p_draw": pois["p_draw"],
        "pois_p_away": pois["p_away"],
        "pois_over25": pois["p_over25"],
        "pois_btts": pois["p_btts"],
        "lambda_home": pois["lambda_home"],
        "lambda_away": pois["lambda_away"],
    }
    return pd.DataFrame([feat])
