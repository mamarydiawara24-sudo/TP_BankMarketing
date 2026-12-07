"""
Classe BankDataset : chargement, exploration et préparation du jeu de données
Bank Marketing (UCI, fichier bank-full.csv).

Bonus POO : toute la logique « données » est encapsulée ici, l'interface
Streamlit (app.py) ne fait qu'appeler ces méthodes.
"""

from __future__ import annotations

from typing import IO, Union

import pandas as pd
from sklearn.model_selection import train_test_split

# Variables retenues pour le TP (section 3 de la fiche)
NUMERIC_FEATURES = ["age", "balance"]
CATEGORICAL_FEATURES = ["job", "marital", "education", "housing", "loan"]
FEATURES = ["age", "job", "marital", "education", "balance", "housing", "loan"]
TARGET = "y"

# Paramètres de séparation imposés par la fiche de TP
TEST_SIZE = 0.2
RANDOM_STATE = 42


class BankDataset:
    """Encapsule le jeu de données Bank Marketing.

    Attributs privés :
        _source : chemin du fichier CSV ou fichier téléversé
        _df     : DataFrame complet (17 colonnes)
    """

    def __init__(self, source: Union[str, IO], sep: str = ";") -> None:
        self._source = source
        self._sep = sep  # le séparateur de bank-full.csv est le point-virgule
        self._df: pd.DataFrame | None = None

    # ------------------------------------------------------------------ #
    # Chargement
    # ------------------------------------------------------------------ #
    def load(self) -> pd.DataFrame:
        """Charge le CSV (une seule fois) et renvoie le DataFrame complet."""
        if self._df is None:
            self._df = pd.read_csv(self._source, sep=self._sep)
            self._check_columns()
        return self._df

    def _check_columns(self) -> None:
        """Vérifie que les colonnes nécessaires au TP sont présentes."""
        missing = [c for c in FEATURES + [TARGET] if c not in self._df.columns]
        if missing:
            raise ValueError(
                "Colonnes manquantes dans le fichier : " + ", ".join(missing)
                + ". Vérifiez qu'il s'agit bien de bank-full.csv (séparateur « ; »)."
            )

    @property
    def df(self) -> pd.DataFrame:
        return self.load()

    @property
    def selected(self) -> pd.DataFrame:
        """Les 8 variables retenues (7 explicatives + la cible)."""
        return self.df[FEATURES + [TARGET]]

    # ------------------------------------------------------------------ #
    # Exploration
    # ------------------------------------------------------------------ #
    @property
    def n_rows(self) -> int:
        return self.df.shape[0]

    @property
    def n_cols(self) -> int:
        return self.df.shape[1]

    def describe(self) -> pd.DataFrame:
        """Statistiques descriptives des variables numériques retenues."""
        return self.selected[NUMERIC_FEATURES].describe().T

    def describe_categorical(self) -> pd.DataFrame:
        """Résumé des variables catégorielles (modalités, mode, fréquence)."""
        return self.selected[CATEGORICAL_FEATURES + [TARGET]].astype("object").describe().T

    def missing_values(self) -> pd.DataFrame:
        """Valeurs manquantes (NaN) par variable retenue."""
        out = self.selected.isnull().sum().to_frame("Valeurs manquantes")
        out["%"] = (out["Valeurs manquantes"] / self.n_rows * 100).round(2)
        return out

    def unknown_values(self) -> pd.DataFrame:
        """Modalité « unknown » : pas un NaN, mais une information absente
        codée comme une catégorie. On la garde comme une catégorie à part entière."""
        rows = []
        for col in CATEGORICAL_FEATURES:
            n = int((self.df[col] == "unknown").sum())
            rows.append({"Variable": col, "« unknown »": n, "%": round(n / self.n_rows * 100, 2)})
        return pd.DataFrame(rows).set_index("Variable")

    def subscription_rate(self, df: pd.DataFrame | None = None) -> float:
        """Pourcentage de clients ayant souscrit (y = yes)."""
        data = self.df if df is None else df
        if len(data) == 0:
            return 0.0
        return float((data[TARGET] == "yes").mean() * 100)

    def filter_age(self, age_min: int, age_max: int) -> pd.DataFrame:
        """Filtre les clients dont l'âge est compris entre age_min et age_max."""
        return self.df[self.df["age"].between(age_min, age_max)]

    def variable_types(self) -> pd.DataFrame:
        """Type de chaque variable retenue (numérique / catégorielle / cible)."""
        rows = []
        for col in FEATURES + [TARGET]:
            if col == TARGET:
                kind = "Cible (binaire)"
            elif col in NUMERIC_FEATURES:
                kind = "Numérique"
            else:
                kind = "Catégorielle"
            rows.append({
                "Variable": col,
                "Type": kind,
                "dtype pandas": str(self.df[col].dtype),
                "Modalités / valeurs distinctes": int(self.df[col].nunique()),
            })
        return pd.DataFrame(rows).set_index("Variable")

    def rate_by(self, column: str, df: pd.DataFrame | None = None) -> pd.DataFrame:
        """Taux de souscription par modalité d'une variable catégorielle.
        On transforme temporairement yes/no en 1/0 puis on fait la moyenne.
        df : sous-ensemble facultatif (ex. clients filtrés par âge)."""
        data = self.df if df is None else df
        tmp = data[[column]].copy()
        tmp["souscrit"] = (data[TARGET] == "yes").astype(int)
        out = (
            tmp.groupby(column)["souscrit"]
            .agg(taux="mean", effectif="size")
            .reset_index()
            .sort_values("taux", ascending=False)
        )
        out["taux"] = out["taux"] * 100
        return out

    def categories(self, column: str) -> list[str]:
        """Liste triée des modalités d'une variable catégorielle."""
        return sorted(self.df[column].dropna().unique().tolist())

    # ------------------------------------------------------------------ #
    # Préparation (Exercice 4)
    # ------------------------------------------------------------------ #
    def prepare(self):
        """Sélectionne X / y, encode la cible en 0/1 et sépare train / test.

        Le prétraitement (OneHotEncoder + StandardScaler) n'est PAS appliqué ici :
        il est intégré au Pipeline de BankModel pour être ajusté uniquement sur
        les données d'entraînement (pas de fuite de données).
        """
        X = self.df[FEATURES].copy()
        y = (self.df[TARGET] == "yes").astype(int)  # yes -> 1, no -> 0
        return train_test_split(
            X, y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,  # conserve la proportion 88 % / 12 % dans les deux ensembles
        )
