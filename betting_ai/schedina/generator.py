"""
Generatore di schedine con filtro value bet.
Una schedina è una selezione di scommesse con edge positivo atteso (EV > 0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd


BetType = Literal["1X2", "OVER25", "UNDER25", "BTTS_YES", "BTTS_NO"]

MARKET_LABELS = {
    "H": "1 (Vittoria Casa)",
    "D": "X (Pareggio)",
    "A": "2 (Vittoria Ospite)",
    "OVER25": "Over 2.5",
    "UNDER25": "Under 2.5",
    "BTTS_YES": "Goal/Goal",
    "BTTS_NO": "No Goal/Goal",
}


@dataclass
class Bet:
    home: str
    away: str
    market: str
    label: str
    model_prob: float
    bookmaker_odd: float | None
    implied_prob: float | None       # 1 / quota
    edge: float | None               # edge = model_prob - implied_prob
    ev: float | None                 # expected value = model_prob * odd - 1
    confidence: float
    is_value: bool = False           # True se EV > soglia minima

    @property
    def recommended_stake_kelly(self) -> float:
        """Frazione Kelly (conservativa: half-Kelly)."""
        if self.bookmaker_odd is None or self.bookmaker_odd <= 1:
            return 0.0
        b = self.bookmaker_odd - 1
        p = self.model_prob
        q = 1 - p
        kelly = (b * p - q) / b
        return max(0.0, kelly * 0.5)   # half-Kelly

    def as_dict(self) -> dict:
        return {
            "Partita": f"{self.home} - {self.away}",
            "Mercato": self.label,
            "Prob. Modello": f"{self.model_prob:.1%}",
            "Quota": f"{self.bookmaker_odd:.2f}" if self.bookmaker_odd else "N/A",
            "Edge": f"{self.edge:+.1%}" if self.edge is not None else "N/A",
            "EV": f"{self.ev:+.3f}" if self.ev is not None else "N/A",
            "Confidenza": f"{self.confidence:.1%}",
            "Value Bet": "✓" if self.is_value else "✗",
            "Kelly %": f"{self.recommended_stake_kelly:.1%}",
        }


@dataclass
class Schedina:
    bets: list[Bet] = field(default_factory=list)
    bankroll: float = 100.0

    @property
    def value_bets(self) -> list[Bet]:
        return [b for b in self.bets if b.is_value]

    @property
    def combined_odd(self) -> float:
        vb = self.value_bets
        if not vb:
            return 1.0
        odd = 1.0
        for b in vb:
            odd *= (b.bookmaker_odd or 1.0)
        return round(odd, 2)

    @property
    def combined_ev(self) -> float:
        vb = self.value_bets
        if not vb:
            return 0.0
        # EV combinata (assume indipendenza)
        combined_prob = math.prod(b.model_prob for b in vb)
        return combined_prob * self.combined_odd - 1

    def kelly_stake(self, fractional: float = 0.25) -> float:
        """Stake suggerito sulla schedina multipla (Kelly frazionale)."""
        vb = self.value_bets
        if not vb or self.combined_odd <= 1:
            return 0.0
        combined_prob = math.prod(b.model_prob for b in vb)
        b_coeff = self.combined_odd - 1
        q = 1 - combined_prob
        kelly = (b_coeff * combined_prob - q) / b_coeff
        return max(0.0, self.bankroll * kelly * fractional)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([b.as_dict() for b in self.bets])

    def summary(self) -> dict:
        vb = self.value_bets
        return {
            "total_selections": len(self.bets),
            "value_bets": len(vb),
            "combined_odd": self.combined_odd,
            "combined_ev": round(self.combined_ev, 4),
            "suggested_stake": round(self.kelly_stake(), 2),
            "bankroll": self.bankroll,
        }


# ---------------------------------------------------------------------------
# Core generator
# ---------------------------------------------------------------------------

def _compute_bet(
    home: str,
    away: str,
    market_key: str,
    model_prob: float,
    bookmaker_odd: float | None,
    confidence: float,
    min_ev: float,
) -> Bet:
    label = MARKET_LABELS.get(market_key, market_key)

    if bookmaker_odd and bookmaker_odd > 1.0:
        implied = 1.0 / bookmaker_odd
        edge = model_prob - implied
        ev = model_prob * bookmaker_odd - 1
    else:
        implied = None
        edge = None
        ev = None

    is_value = (ev is not None and ev > min_ev) and (model_prob > 0.40)

    return Bet(
        home=home,
        away=away,
        market=market_key,
        label=label,
        model_prob=model_prob,
        bookmaker_odd=bookmaker_odd,
        implied_prob=implied,
        edge=edge,
        ev=ev,
        confidence=confidence,
        is_value=is_value,
    )


def generate_schedina(
    fixtures: list[dict],
    min_confidence: float = 0.40,
    min_ev: float = 0.05,
    max_selections: int = 8,
    bankroll: float = 100.0,
) -> Schedina:
    """
    Genera una schedina partendo da una lista di predizioni per partite future.

    Ogni elemento di `fixtures` deve avere:
        home, away, p_home, p_draw, p_away, p_over25, p_btts, confidence
        (opzionale) odds: dict con chiavi H, D, A, OVER25, UNDER25, BTTS_YES, BTTS_NO
    """
    schedina = Schedina(bankroll=bankroll)

    for fix in fixtures:
        home = fix["home"]
        away = fix["away"]
        conf = fix.get("confidence", 0.5)
        odds = fix.get("odds", {})

        markets = [
            ("H",        fix.get("p_home", 0.0),   odds.get("H")),
            ("D",        fix.get("p_draw", 0.0),    odds.get("D")),
            ("A",        fix.get("p_away", 0.0),    odds.get("A")),
            ("OVER25",   fix.get("p_over25", 0.0),  odds.get("OVER25")),
            ("UNDER25",  1 - fix.get("p_over25", 0.5), odds.get("UNDER25")),
            ("BTTS_YES", fix.get("p_btts", 0.0),    odds.get("BTTS_YES")),
            ("BTTS_NO",  1 - fix.get("p_btts", 0.5),  odds.get("BTTS_NO")),
        ]

        # Scegli il mercato con EV più alto per questa partita
        best_bet = None
        best_ev = -999

        for market_key, prob, odd in markets:
            if prob < min_confidence:
                continue
            bet = _compute_bet(home, away, market_key, prob, odd, conf, min_ev)
            ev = bet.ev if bet.ev is not None else (prob - 0.5)  # fallback senza quota
            if ev > best_ev:
                best_ev = ev
                best_bet = bet

        if best_bet and (best_bet.ev is None or best_bet.ev > -0.10):
            schedina.bets.append(best_bet)

    # Ordina per EV decrescente e tronca
    schedina.bets.sort(key=lambda b: (b.ev or 0), reverse=True)
    schedina.bets = schedina.bets[:max_selections]

    # Marca come value bet solo quelle con EV positivo
    for bet in schedina.bets:
        if bet.ev is not None and bet.ev > min_ev and bet.model_prob > 0.45:
            bet.is_value = True

    return schedina


def estimate_odds_from_probs(
    p_home: float, p_draw: float, p_away: float,
    p_over25: float, p_btts: float,
    margin: float = 0.08,
) -> dict:
    """
    Stima quote di mercato tipiche applicando un margine bookmaker.
    Utile quando non si hanno quote reali.
    """
    def fair_odd(p: float, margin: float) -> float:
        return round(1 / (p * (1 + margin)), 2) if p > 0 else 99.0

    return {
        "H": fair_odd(p_home, margin),
        "D": fair_odd(p_draw, margin),
        "A": fair_odd(p_away, margin),
        "OVER25": fair_odd(p_over25, margin),
        "UNDER25": fair_odd(1 - p_over25, margin),
        "BTTS_YES": fair_odd(p_btts, margin),
        "BTTS_NO": fair_odd(1 - p_btts, margin),
    }
