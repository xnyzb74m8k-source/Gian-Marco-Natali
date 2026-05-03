#!/usr/bin/env python3
"""
AI Betting Predictions - CLI principale.

Uso rapido:
    python main.py train
    python main.py predict --home "Juventus" --away "Inter"
    python main.py schedina --fixtures fixtures.json
    python main.py demo
"""

import json
import sys
from pathlib import Path

import typer
from rich.console import Console

from betting_ai.data.loader import load_sample_data, load_multi_season
from betting_ai.features.engineering import build_feature_matrix, build_prediction_features
from betting_ai.models.predictor import EnsemblePredictor
from betting_ai.schedina.generator import generate_schedina, estimate_odds_from_probs
from betting_ai.utils.display import (
    console, print_schedina, print_accuracy, print_feature_importance
)

app = typer.Typer(help="AI Betting Predictions - Analisi statistica partite calcistiche.")


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------

@app.command()
def train(
    league: str = typer.Option("sample", help="Liga (serie_a, premier, la_liga, ...) o 'sample'"),
    seasons: str = typer.Option("2021,2022,2023", help="Stagioni di inizio separate da virgola"),
    save: bool = typer.Option(True, help="Salva il modello su disco"),
):
    """Addestra il modello ensemble sul dataset storico."""
    console.print(f"[bold blue]Caricamento dati...[/bold blue] (league={league})")

    if league == "sample":
        df = load_sample_data()
        console.print(f"[green]Dati sintetici caricati: {len(df)} partite[/green]")
    else:
        season_list = [int(s.strip()) for s in seasons.split(",")]
        df = load_multi_season(league, season_list)
        console.print(f"[green]Dati reali caricati: {len(df)} partite[/green]")

    console.print("[bold]Costruzione feature matrix...[/bold]")
    feat_df, target_df = build_feature_matrix(df)

    # Split temporale: 80% train, 20% test
    split = int(len(feat_df) * 0.8)
    X_train, y_train = feat_df.iloc[:split], target_df.iloc[:split]
    X_test, y_test = feat_df.iloc[split:], target_df.iloc[split:]

    console.print(f"[bold]Addestramento ensemble ({len(X_train)} partite)...[/bold]")
    predictor = EnsemblePredictor()
    predictor.fit(X_train, y_train)

    report = predictor.accuracy_report(X_test, y_test)
    print_accuracy(report)

    if predictor.feature_importance_ is not None:
        print_feature_importance(predictor.feature_importance_)

    if save:
        path = predictor.save()
        console.print(f"\n[green]Modello salvato in: {path}[/green]")

    return predictor


# ---------------------------------------------------------------------------
# Predict singola partita
# ---------------------------------------------------------------------------

@app.command()
def predict(
    home: str = typer.Option(..., help="Squadra di casa"),
    away: str = typer.Option(..., help="Squadra ospite"),
    league: str = typer.Option("sample", help="Liga per il contesto storico"),
    seasons: str = typer.Option("2021,2022,2023"),
    odds_h: float = typer.Option(None, help="Quota vittoria casa (opzionale)"),
    odds_d: float = typer.Option(None, help="Quota pareggio (opzionale)"),
    odds_a: float = typer.Option(None, help="Quota vittoria ospite (opzionale)"),
):
    """Predice il risultato di una singola partita."""
    if league == "sample":
        df = load_sample_data()
    else:
        season_list = [int(s.strip()) for s in seasons.split(",")]
        df = load_multi_season(league, season_list)

    model_path = Path("models/ensemble.joblib")
    if model_path.exists():
        console.print("[dim]Caricamento modello salvato...[/dim]")
        predictor = EnsemblePredictor.load(model_path)
    else:
        console.print("[yellow]Modello non trovato, addestramento rapido...[/yellow]")
        feat_df, target_df = build_feature_matrix(df)
        predictor = EnsemblePredictor()
        predictor.fit(feat_df, target_df)

    feat_row = build_prediction_features(home, away, df)
    result = predictor.predict_match(feat_row)

    # Display
    from rich.table import Table
    from rich import box as rbox

    table = Table(title=f"[bold]{home} vs {away}[/bold]", box=rbox.ROUNDED)
    table.add_column("Esito", style="bold")
    table.add_column("Prob. Modello", justify="center")
    table.add_column("Quota Bookie", justify="center")
    table.add_column("Edge", justify="center")

    markets = [
        ("1 (Casa)",      result["p_home"], odds_h),
        ("X (Pareggio)",  result["p_draw"], odds_d),
        ("2 (Ospite)",    result["p_away"], odds_a),
        ("Over 2.5",      result["p_over25"], None),
        ("Goal/Goal",     result["p_btts"], None),
    ]

    for label, prob, odd in markets:
        odd_str = f"{odd:.2f}" if odd else "-"
        edge_str = f"{prob - 1/odd:+.1%}" if odd else "-"
        color = "green" if label.startswith({"H": "1", "D": "X", "A": "2"}.get(result["best_1x2"], "?")) else "white"
        table.add_row(label, f"{prob:.1%}", odd_str, edge_str)

    console.print(table)
    console.print(f"\nPredizione: [bold green]{result['best_1x2']}[/bold green]  "
                  f"Confidenza: [bold]{result['confidence']:.1%}[/bold]")


# ---------------------------------------------------------------------------
# Genera schedina da file JSON di fixture
# ---------------------------------------------------------------------------

@app.command()
def schedina(
    fixtures_file: Path = typer.Option(None, help="JSON con lista partite"),
    league: str = typer.Option("sample"),
    seasons: str = typer.Option("2021,2022,2023"),
    min_ev: float = typer.Option(0.05, help="EV minima per value bet"),
    min_confidence: float = typer.Option(0.40, help="Confidenza minima"),
    max_sel: int = typer.Option(8, help="Numero massimo selezioni"),
    bankroll: float = typer.Option(100.0, help="Bankroll in euro"),
    show_all: bool = typer.Option(False, help="Mostra anche non-value-bet"),
):
    """Genera una schedina con value bet da una lista di partite."""
    if league == "sample":
        df = load_sample_data()
    else:
        season_list = [int(s.strip()) for s in seasons.split(",")]
        df = load_multi_season(league, season_list)

    model_path = Path("models/ensemble.joblib")
    if model_path.exists():
        predictor = EnsemblePredictor.load(model_path)
    else:
        console.print("[yellow]Addestramento modello...[/yellow]")
        feat_df, target_df = build_feature_matrix(df)
        predictor = EnsemblePredictor()
        predictor.fit(feat_df, target_df)

    # Carica fixture
    if fixtures_file and fixtures_file.exists():
        with open(fixtures_file) as f:
            raw_fixtures = json.load(f)
    else:
        # Usa squadre dal dataset come demo
        teams = list(set(df["HomeTeam"].unique().tolist()))
        import random; random.seed(42)
        random.shuffle(teams)
        raw_fixtures = [
            {"home": teams[i], "away": teams[i + 1]}
            for i in range(0, min(10, len(teams) - 1), 2)
        ]
        console.print(f"[dim]Nessun file fixture fornito, uso {len(raw_fixtures)} partite di esempio.[/dim]")

    # Predici ogni partita
    predictions = []
    for fix in raw_fixtures:
        home, away = fix["home"], fix["away"]
        try:
            feat_row = build_prediction_features(home, away, df)
            res = predictor.predict_match(feat_row)

            # Stima quote se non fornite
            odds = fix.get("odds") or estimate_odds_from_probs(
                res["p_home"], res["p_draw"], res["p_away"],
                res["p_over25"], res["p_btts"],
                margin=0.08,
            )
            predictions.append({
                "home": home,
                "away": away,
                **res,
                "odds": odds,
            })
        except Exception as e:
            console.print(f"[red]Skip {home}-{away}: {e}[/red]")

    sch = generate_schedina(
        predictions,
        min_confidence=min_confidence,
        min_ev=min_ev,
        max_selections=max_sel,
        bankroll=bankroll,
    )
    print_schedina(sch, show_all=show_all)


# ---------------------------------------------------------------------------
# Demo completo
# ---------------------------------------------------------------------------

@app.command()
def demo(
    bankroll: float = typer.Option(100.0, help="Bankroll simulato in euro"),
):
    """
    Demo completo: genera dati sintetici, addestra il modello,
    predice 10 partite e mostra la schedina con value bet.
    """
    console.print("[bold blue]╔═══════════════════════════════════════╗[/bold blue]")
    console.print("[bold blue]║   AI BETTING PREDICTIONS - DEMO       ║[/bold blue]")
    console.print("[bold blue]╚═══════════════════════════════════════╝[/bold blue]\n")

    console.print("[1/4] Caricamento dataset sintetico Serie A...", style="bold")
    df = load_sample_data()
    console.print(f"      {len(df)} partite caricate.\n")

    console.print("[2/4] Feature engineering (ELO, forma, Poisson, H2H)...", style="bold")
    feat_df, target_df = build_feature_matrix(df)
    console.print(f"      {len(feat_df)} feature vectors ({feat_df.shape[1]} features).\n")

    console.print("[3/4] Addestramento ensemble (RF + GBM + LR)...", style="bold")
    split = int(len(feat_df) * 0.8)
    predictor = EnsemblePredictor()
    predictor.fit(feat_df.iloc[:split], target_df.iloc[:split])
    report = predictor.accuracy_report(feat_df.iloc[split:], target_df.iloc[split:])
    print_accuracy(report)
    if predictor.feature_importance_ is not None:
        print_feature_importance(predictor.feature_importance_)
    console.print()

    console.print("[4/4] Generazione schedina...", style="bold")
    teams = list(set(df["HomeTeam"].unique().tolist()))[:12]
    raw_fixtures = [{"home": teams[i], "away": teams[i + 1]} for i in range(0, 10, 2)]

    predictions = []
    for fix in raw_fixtures:
        home, away = fix["home"], fix["away"]
        feat_row = build_prediction_features(home, away, df)
        res = predictor.predict_match(feat_row)
        odds = estimate_odds_from_probs(
            res["p_home"], res["p_draw"], res["p_away"],
            res["p_over25"], res["p_btts"], margin=0.08,
        )
        predictions.append({"home": home, "away": away, **res, "odds": odds})

    sch = generate_schedina(predictions, min_ev=0.02, bankroll=bankroll)
    console.print()
    print_schedina(sch, show_all=True)


if __name__ == "__main__":
    app()
