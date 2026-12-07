"""
Classe DataVisualizer : tous les graphiques Plotly de l'application.
Chaque méthode renvoie une figure ; l'affichage se fait avec st.plotly_chart().
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.theme import COLORS, FONT_FAMILY, MODEL_COLORS, TARGET_COLORS

# Traductions affichées dans les graphiques (les données restent en anglais)
JOB_FR = {
    "admin.": "Administratif", "blue-collar": "Ouvrier", "entrepreneur": "Entrepreneur",
    "housemaid": "Employé(e) de maison", "management": "Cadre / Manager", "retired": "Retraité",
    "self-employed": "Indépendant", "services": "Services", "student": "Étudiant",
    "technician": "Technicien", "unemployed": "Sans emploi", "unknown": "Inconnu",
}
TARGET_FR = {"yes": "Oui", "no": "Non"}


class DataVisualizer:
    """Fabrique de graphiques pour le jeu de données Bank Marketing.

    Attribut privé :
        _df : DataFrame à visualiser (peut être filtré)
    """

    def __init__(self, df: pd.DataFrame | None = None, height: int = 380) -> None:
        self._df = df
        self._height = height

    # ------------------------------------------------------------------ #
    # Style commun à toutes les figures
    # ------------------------------------------------------------------ #
    def _style(self, fig: go.Figure, title: str | None = None, height: int | None = None) -> go.Figure:
        fig.update_layout(
            title=dict(text=title, font=dict(size=16, color=COLORS["foreground"]), x=0, xanchor="left") if title else None,
            font=dict(family=FONT_FAMILY, size=13, color=COLORS["foreground"]),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=height or self._height,
            margin=dict(l=8, r=8, t=48 if title else 16, b=8),
            legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5, title=None),
            hoverlabel=dict(font_family=FONT_FAMILY, bgcolor="white"),
        )
        fig.update_xaxes(gridcolor=COLORS["muted"], zerolinecolor=COLORS["border"], linecolor=COLORS["border"])
        fig.update_yaxes(gridcolor=COLORS["muted"], zerolinecolor=COLORS["border"], linecolor=COLORS["border"])
        return fig

    def _with_fr_target(self) -> pd.DataFrame:
        df = self._df.copy()
        df["Souscription"] = df["y"].map(TARGET_FR)
        return df

    # ------------------------------------------------------------------ #
    # Exercice 3 : les quatre graphiques demandés
    # ------------------------------------------------------------------ #
    def pie(self) -> go.Figure:
        """1. Distribution des souscriptions (camembert en anneau)."""
        counts = self._with_fr_target()["Souscription"].value_counts().reset_index()
        counts.columns = ["Souscription", "Clients"]
        fig = px.pie(
            counts, names="Souscription", values="Clients", hole=0.55,
            color="Souscription", color_discrete_map=TARGET_COLORS,
        )
        fig.update_traces(
            textinfo="percent+label", textfont_size=14, sort=False,
            hovertemplate="%{label} : %{value:,} clients (%{percent})<extra></extra>",
            marker=dict(line=dict(color="white", width=2)),
        )
        fig = self._style(fig, "Distribution des souscriptions")
        fig.update_layout(showlegend=False)
        return fig

    def histogram(self, nbins: int = 40) -> go.Figure:
        """2. Distribution de l'âge des clients (empilée par souscription)."""
        df = self._with_fr_target()
        fig = px.histogram(
            df, x="age", nbins=nbins, color="Souscription",
            color_discrete_map=TARGET_COLORS, category_orders={"Souscription": ["Non", "Oui"]},
            labels={"age": "Âge (années)", "count": "Clients"},
        )
        fig.update_traces(marker_line_color="white", marker_line_width=0.5,
                          hovertemplate="Âge %{x} : %{y:,} clients<extra></extra>")
        fig = self._style(fig, "Distribution de l'âge des clients")
        fig.update_layout(bargap=0.05, yaxis_title="Nombre de clients",
                          legend=dict(y=-0.3), margin=dict(b=24))
        return fig

    def bar_rate(self, rates: pd.DataFrame, column: str = "job") -> go.Figure:
        """3. Taux de souscription par profession (barres horizontales triées)."""
        data = rates.copy()
        data["Profession"] = data[column].map(JOB_FR).fillna(data[column])
        data = data.sort_values("taux")
        mean_rate = (self._df["y"] == "yes").mean() * 100
        colors = [COLORS["primary"] if t >= mean_rate else COLORS["secondary"] for t in data["taux"]]
        fig = go.Figure(go.Bar(
            x=data["taux"], y=data["Profession"], orientation="h",
            marker_color=colors,
            text=[f"{t:.1f} %" for t in data["taux"]], textposition="outside",
            customdata=data["effectif"],
            hovertemplate="%{y} : %{x:.1f} % de souscription<br>%{customdata:,} clients<extra></extra>",
        ))
        fig.add_vline(x=mean_rate, line_dash="dash", line_color=COLORS["foreground"],
                      annotation_text=f"Moyenne {mean_rate:.1f} %", annotation_position="top")
        fig = self._style(fig, "Taux de souscription par profession", height=440)
        fig.update_layout(xaxis_title="Taux de souscription (%)", yaxis_title=None,
                          xaxis_range=[0, data["taux"].max() * 1.18])
        return fig

    def boxplot(self, clip: bool = True) -> go.Figure:
        """4. Distribution du solde bancaire selon la souscription.
        clip=True : l'axe est limité aux 1er–99e centiles pour rester lisible
        (les valeurs extrêmes existent toujours, elles sont juste hors cadre)."""
        df = self._with_fr_target()
        fig = px.box(
            df, x="Souscription", y="balance", color="Souscription",
            color_discrete_map=TARGET_COLORS, category_orders={"Souscription": ["Non", "Oui"]},
            labels={"balance": "Solde bancaire annuel moyen (€)"}, points="outliers",
        )
        # Moustaches = 1,5 × IQR (convention de Tukey) ; au-delà, valeurs extrêmes en points discrets.
        fig.update_traces(marker=dict(size=3, opacity=0.25), boxmean=True)
        fig = self._style(fig, "Solde bancaire selon la souscription")
        fig.update_layout(showlegend=False, xaxis_title=None)
        if clip:
            lo, hi = np.percentile(df["balance"], [1, 99])
            fig.update_yaxes(range=[lo, hi])
        return fig

    # ------------------------------------------------------------------ #
    # Graphiques d'évaluation et de prédiction
    # ------------------------------------------------------------------ #
    def confusion_matrix(self, cm: np.ndarray, title: str) -> go.Figure:
        """Matrice de confusion avec effectifs et pourcentages par ligne."""
        labels = ["Non (0)", "Oui (1)"]
        pct = cm / cm.sum(axis=1, keepdims=True) * 100
        text = [[f"{cm[i, j]:,}<br>({pct[i, j]:.1f} %)".replace(",", " ") for j in range(2)] for i in range(2)]
        fig = px.imshow(
            cm, x=labels, y=labels, color_continuous_scale=[[0, "#F5F3FF"], [1, COLORS["primary"]]],
            labels=dict(x="Classe prédite", y="Classe réelle", color="Clients"), aspect="auto",
        )
        fig.update_traces(text=text, texttemplate="%{text}", textfont_size=15,
                          hovertemplate="Réel %{y} · Prédit %{x} : %{z:,}<extra></extra>")
        fig = self._style(fig, title, height=360)
        fig.update_layout(coloraxis_showscale=False)
        return fig

    def model_comparison(self, results: pd.DataFrame) -> go.Figure:
        """Comparaison des modèles : barres groupées par métrique."""
        long = results.reset_index().melt(id_vars="Modèle", var_name="Métrique", value_name="Score")
        fig = px.bar(
            long, x="Métrique", y="Score", color="Modèle", barmode="group",
            color_discrete_map=MODEL_COLORS, text_auto=".2f",
        )
        fig.update_traces(textposition="outside", cliponaxis=False,
                          hovertemplate="%{fullData.name}<br>%{x} : %{y:.3f}<extra></extra>")
        fig = self._style(fig, "Comparaison des modèles sur l'ensemble de test", height=420)
        fig.update_layout(yaxis_range=[0, 1.08], xaxis_title=None, yaxis_title="Score")
        return fig

    def probability_gauge(self, proba: float, threshold: float = 0.5) -> go.Figure:
        """Jauge de la probabilité de souscription."""
        color = COLORS["primary"] if proba >= threshold else COLORS["accent"]
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=proba * 100,
            number=dict(suffix=" %", font=dict(size=40, color=COLORS["foreground"])),
            gauge=dict(
                axis=dict(range=[0, 100], ticksuffix=" %"),
                bar=dict(color=color, thickness=0.75),
                bgcolor=COLORS["muted"], borderwidth=0,
                threshold=dict(line=dict(color=COLORS["foreground"], width=3), value=threshold * 100),
            ),
        ))
        fig = self._style(fig, height=250)
        fig.update_layout(margin=dict(l=48, r=48, t=28, b=8))
        return fig
