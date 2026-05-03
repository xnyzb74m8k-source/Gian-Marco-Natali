"""
Ensemble predictor: Random Forest + Gradient Boosting + Poisson puro.
Produce probabilità calibrate per 1X2, Over/Under 2.5, BTTS.
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

MODEL_DIR = Path(__file__).parent.parent.parent / "models"

FEATURE_COLS = [
    "elo_home", "elo_away", "elo_diff",
    "h_form_pts", "h_form_gf", "h_form_ga", "h_form_wins",
    "a_form_pts", "a_form_gf", "a_form_ga", "a_form_wins",
    "form_pts_diff", "form_gf_diff",
    "h2h_home_win_rate", "h2h_draw_rate", "h2h_away_win_rate", "h2h_avg_goals",
    "pois_p_home", "pois_p_draw", "pois_p_away",
    "pois_over25", "pois_btts",
    "lambda_home", "lambda_away",
]


class EnsemblePredictor:
    """
    Ensemble di modelli per la predizione di partite calcistiche.
    Combina RF, GBM, (XGBoost se disponibile) e regressione logistica
    con pesi ottimizzati tramite cross-validation.
    """

    def __init__(self) -> None:
        self.le = LabelEncoder()
        self._build_models()
        self.is_fitted = False
        self.weights_1x2: dict[str, float] = {}
        self.weights_ou: dict[str, float] = {}
        self.feature_importance_: pd.Series | None = None

    def _build_models(self) -> None:
        self.models_1x2: dict[str, object] = {
            "rf": CalibratedClassifierCV(
                RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=4, random_state=42),
                cv=3, method="isotonic",
            ),
            "gbm": CalibratedClassifierCV(
                GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42),
                cv=3, method="isotonic",
            ),
            "lr": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, max_iter=500, random_state=42)),
            ]),
        }
        if HAS_XGB:
            self.models_1x2["xgb"] = CalibratedClassifierCV(
                XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
                               eval_metric="mlogloss", random_state=42),
                cv=3, method="isotonic",
            )

        self.models_ou: dict[str, object] = {
            "rf": CalibratedClassifierCV(
                RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=4, random_state=0),
                cv=3, method="isotonic",
            ),
            "gbm": CalibratedClassifierCV(
                GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=0),
                cv=3, method="isotonic",
            ),
            "lr": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, max_iter=300, random_state=0)),
            ]),
        }
        if HAS_XGB:
            self.models_ou["xgb"] = CalibratedClassifierCV(
                XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.05,
                               eval_metric="logloss", random_state=0),
                cv=3, method="isotonic",
            )

    def _safe_features(self, X: pd.DataFrame) -> pd.DataFrame:
        cols = [c for c in FEATURE_COLS if c in X.columns]
        return X[cols].fillna(0)

    def fit(self, feat_df: pd.DataFrame, target_df: pd.DataFrame) -> "EnsemblePredictor":
        X = self._safe_features(feat_df)
        y_1x2 = self.le.fit_transform(target_df["1X2"])
        y_ou = target_df["over25"].values

        # Cross-val scores per pesare i modelli
        for name, model in self.models_1x2.items():
            model.fit(X, y_1x2)
            scores = cross_val_score(model, X, y_1x2, cv=3, scoring="accuracy")
            self.weights_1x2[name] = float(scores.mean())

        for name, model in self.models_ou.items():
            model.fit(X, y_ou)
            scores = cross_val_score(model, X, y_ou, cv=3, scoring="roc_auc")
            self.weights_ou[name] = float(scores.mean())

        # Feature importance dal RF
        rf_1x2 = self.models_1x2["rf"]
        if hasattr(rf_1x2, "estimator"):
            base = rf_1x2.estimator
        elif hasattr(rf_1x2, "named_steps"):
            base = rf_1x2.named_steps.get("clf")
        else:
            base = rf_1x2
        if hasattr(base, "feature_importances_"):
            feat_names = [c for c in FEATURE_COLS if c in feat_df.columns]
            self.feature_importance_ = pd.Series(
                base.feature_importances_[:len(feat_names)], index=feat_names
            ).sort_values(ascending=False)

        self.is_fitted = True
        self.classes_ = self.le.classes_
        return self

    def _weighted_proba(
        self,
        models: dict,
        weights: dict,
        X: pd.DataFrame,
        n_classes: int,
    ) -> np.ndarray:
        total_weight = sum(weights.values()) or 1.0
        proba = np.zeros((len(X), n_classes))
        for name, model in models.items():
            w = weights.get(name, 1.0) / total_weight
            p = model.predict_proba(X)
            if p.shape[1] == n_classes:
                proba += w * p
        return proba

    def predict_match(self, feat_row: pd.DataFrame) -> dict:
        """
        Predice una singola partita.
        Ritorna probabilità per ogni esito + label più probabile.
        """
        assert self.is_fitted, "Il modello non è stato addestrato."
        X = self._safe_features(feat_row)

        # 1X2
        p_1x2 = self._weighted_proba(self.models_1x2, self.weights_1x2, X, n_classes=3)[0]
        classes = list(self.classes_)

        probs_1x2 = {c: float(p_1x2[i]) for i, c in enumerate(classes)}
        best_1x2 = max(probs_1x2, key=probs_1x2.get)

        # Over/Under
        p_ou = self._weighted_proba(self.models_ou, self.weights_ou, X, n_classes=2)[0]
        p_over = float(p_ou[1]) if p_ou.shape[0] > 1 else float(p_ou[0])

        # BTTS da Poisson direttamente
        p_btts = float(feat_row["pois_btts"].iloc[0]) if "pois_btts" in feat_row.columns else 0.5

        # Confidence = entropia inversa normalizzata
        entropy = -sum(p * np.log(p + 1e-9) for p in p_1x2)
        max_entropy = np.log(3)
        confidence = float(1 - entropy / max_entropy)

        return {
            "p_home": probs_1x2.get("H", 0.0),
            "p_draw": probs_1x2.get("D", 0.0),
            "p_away": probs_1x2.get("A", 0.0),
            "best_1x2": best_1x2,
            "p_over25": p_over,
            "p_under25": 1 - p_over,
            "p_btts": p_btts,
            "confidence": confidence,
        }

    def save(self, path: Path | None = None) -> Path:
        path = path or MODEL_DIR / "ensemble.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, path: Path | None = None) -> "EnsemblePredictor":
        path = path or MODEL_DIR / "ensemble.joblib"
        return joblib.load(path)

    def accuracy_report(self, feat_df: pd.DataFrame, target_df: pd.DataFrame) -> dict:
        """Valutazione sul dataset di test."""
        X = self._safe_features(feat_df)
        y_true = target_df["1X2"].values

        p_1x2 = self._weighted_proba(self.models_1x2, self.weights_1x2, X, n_classes=3)
        pred_idx = np.argmax(p_1x2, axis=1)
        y_pred = self.classes_[pred_idx]

        accuracy = float((y_pred == y_true).mean())

        # Per classe
        per_class = {}
        for c in self.classes_:
            mask = y_true == c
            if mask.sum() > 0:
                per_class[c] = float((y_pred[mask] == c).mean())

        return {"accuracy": accuracy, "per_class": per_class}
