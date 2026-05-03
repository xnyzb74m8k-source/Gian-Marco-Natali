"""Rendering Rich per output terminale."""

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich import box

console = Console()


def print_schedina(schedina, show_all: bool = False) -> None:
    bets = schedina.bets if show_all else schedina.value_bets
    summary = schedina.summary()

    title = Text("SCHEDINA AI - PREDIZIONI CALCIO", style="bold white on blue", justify="center")
    console.print(Panel(title, expand=False))

    if not bets:
        console.print("[yellow]Nessuna value bet trovata con i parametri attuali.[/yellow]")
        return

    table = Table(box=box.ROUNDED, show_header=True, header_style="bold cyan")
    for col in ["Partita", "Mercato", "Prob. Modello", "Quota", "Edge", "EV", "Confidenza", "Kelly %"]:
        table.add_column(col, justify="center" if col not in ("Partita", "Mercato") else "left")

    for bet in bets:
        d = bet.as_dict()
        ev_color = "green" if bet.ev and bet.ev > 0 else "red"
        table.add_row(
            d["Partita"],
            d["Mercato"],
            d["Prob. Modello"],
            d["Quota"],
            f"[{ev_color}]{d['Edge']}[/{ev_color}]",
            f"[{ev_color}]{d['EV']}[/{ev_color}]",
            d["Confidenza"],
            f"[bold]{d['Kelly %']}[/bold]",
        )

    console.print(table)
    console.print()

    panel_text = (
        f"[bold]Selezioni value bet:[/bold] {summary['value_bets']}/{summary['total_selections']}\n"
        f"[bold]Quota combinata:[/bold]      {summary['combined_odd']:.2f}\n"
        f"[bold]EV combinata:[/bold]         {summary['combined_ev']:+.3f}\n"
        f"[bold]Stake suggerito (Kelly):[/bold] €{summary['suggested_stake']:.2f} su €{summary['bankroll']:.0f} bankroll"
    )
    console.print(Panel(panel_text, title="[bold green]Riepilogo Schedina[/bold green]", expand=False))

    console.print(
        "\n[dim italic]DISCLAIMER: Queste sono stime statistiche, non garanzie di vincita. "
        "Gioca responsabilmente. Il gioco d'azzardo può causare dipendenza.[/dim italic]"
    )


def print_accuracy(report: dict) -> None:
    console.print(Panel("[bold]Accuratezza Modello sul Dataset Storico[/bold]", style="bold blue"))
    console.print(f"Accuratezza globale 1X2: [bold green]{report['accuracy']:.1%}[/bold green]")
    for cls, acc in report.get("per_class", {}).items():
        label = {"H": "Vittoria Casa", "D": "Pareggio", "A": "Vittoria Ospite"}.get(cls, cls)
        console.print(f"  {label}: {acc:.1%}")


def print_feature_importance(series) -> None:
    console.print("\n[bold cyan]Feature Importance (Top 10):[/bold cyan]")
    table = Table(box=box.SIMPLE)
    table.add_column("Feature", style="cyan")
    table.add_column("Importanza", justify="right")
    for feat, val in series.head(10).items():
        bar = "█" * int(val * 40)
        table.add_row(feat, f"{val:.4f} {bar}")
    console.print(table)
