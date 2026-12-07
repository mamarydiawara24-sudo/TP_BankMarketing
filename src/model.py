"""
Classe BankModel : construction, entraînement, prédiction et évaluation
d'un modèle de classification (Pipeline prétraitement + classificateur).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.dataset import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RANDOM_STATE


@dataclass(frozen=True)
class ModelSpec:
    """Description d'un algorithme et de son hyperparamètre configurable."""
    name: str          # nom affiché
    param: str         # nom de l'hyperparamètre scikit-learn
    label: str         # libellé affiché dans l'interface
    default: float
    help: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "Logistic Regression": ModelSpec(
        "Logistic Regression", "C", "Régularisation C", 1.0,
        "Inverse de la force de régularisation : petit C = modèle plus simple.",
    ),
    "Decision Tree": ModelSpec(
        "Decision Tree", "max_depth", "Profondeur maximale (max_depth)", 5,
        "Limiter la profondeur évite que l'arbre apprenne le bruit (surapprentissage).",
    ),
    "Random Forest": ModelSpec(
        "Random Forest", "n_estimators", "Nombre d'arbres (n_estimators)", 100,
        "Plus d'arbres = prédiction plus stable, mais entraînement plus long.",
    ),
}


def build_preprocessor() -> ColumnTransformer:
    """Prétraitement : normalisation des numériques, one-hot des catégorielles.
    handle_unknown='ignore' : une modalité jamais vue à l'entraînement ne fait pas planter la prédiction."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


class BankModel:
    """Un modèle de classification = Pipeline(prétraitement -> classificateur).

    Attributs privés :
        _name, _value  : algorithme et valeur de son hyperparamètre
        _balanced      : pondération des classes (class_weight='balanced')
        _pipeline      : objet sklearn Pipeline
        _train_time    : durée d'entraînement (s)
    """

    def __init__(self, name: str, value: float | None = None, balanced: bool = False) -> None:
        if name not in MODEL_SPECS:
            raise ValueError(f"Modèle inconnu : {name}")
        self._name = name
        self._spec = MODEL_SPECS[name]
        self._value = self._spec.default if value is None else value
        self._balanced = balanced
        self._pipeline = Pipeline([
            ("preprocessing", build_preprocessor()),
            ("classifier", self._build_classifier()),
        ])
        self._train_time: float | None = None
        self._metrics: dict | None = None
        self._cm: np.ndarray | None = None
        self._cv: dict | None = None

    def _build_classifier(self):
        cw = "balanced" if self._balanced else None
        if self._name == "Logistic Regression":
            return LogisticRegression(C=float(self._value), max_iter=1000, class_weight=cw)
        if self._name == "Decision Tree":
            return DecisionTreeClassifier(max_depth=int(self._value), random_state=RANDOM_STATE, class_weight=cw)
        return RandomForestClassifier(
            n_estimators=int(self._value), random_state=RANDOM_STATE, n_jobs=-1, class_weight=cw
        )

    # ------------------------------------------------------------------ #
    # Propriétés (lecture seule)
    # ------------------------------------------------------------------ #
    @property
    def name(self) -> str:
        return self._name

    @property
    def spec(self) -> ModelSpec:
        return self._spec

    @property
    def value(self):
        return self._value

    @property
    def balanced(self) -> bool:
        return self._balanced

    @property
    def train_time(self) -> float | None:
        return self._train_time

    @property
    def metrics(self) -> dict | None:
        return self._metrics

    @property
    def confusion(self) -> np.ndarray | None:
        return self._cm

    @property
    def cv(self) -> dict | None:
        return self._cv

    @property
    def is_trained(self) -> bool:
        return self._train_time is not None

    def describe_params(self) -> str:
        txt = f"{self._spec.param} = {self._value}"
        return txt + (" · classes pondérées" if self._balanced else "")

    # ------------------------------------------------------------------ #
    # Entraînement / prédiction / évaluation
    # ------------------------------------------------------------------ #
    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> "BankModel":
        """Ajuste le pipeline complet. Le scaler et l'encodeur ne voient QUE X_train."""
        start = time.perf_counter()
        self._pipeline.fit(X_train, y_train)
        self._train_time = time.perf_counter() - start
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._pipeline.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Probabilité de souscription (classe 1)."""
        return self._pipeline.predict_proba(X)[:, 1]

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
        """Calcule les métriques sur l'ensemble de test."""
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)
        self._metrics = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1-score": f1_score(y_test, y_pred, zero_division=0),
            "ROC AUC": roc_auc_score(y_test, y_proba),
        }
        self._cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        return self._metrics

    def cross_validate(self, X_train: pd.DataFrame, y_train: pd.Series, folds: int = 5) -> dict:
        """Validation croisée stratifiée (F1) sur l'ensemble d'entraînement uniquement."""
        fresh = BankModel(self._name, self._value, self._balanced)._pipeline
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
        scores = cross_val_score(fresh, X_train, y_train, cv=skf, scoring="f1", n_jobs=-1)
        self._cv = {"mean": float(scores.mean()), "std": float(scores.std()), "scores": scores.tolist()}
        return self._cv
