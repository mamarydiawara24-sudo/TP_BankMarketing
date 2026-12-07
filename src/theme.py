"""
Design system de l'application (généré avec le skill ui-ux-pro-max :
style « AI-Native UI », palette violet IA + cyan, typographie Fira Sans / Fira Code).
Toutes les couleurs passent par ces jetons : aucune valeur codée en dur ailleurs.
"""

COLORS = {
    "primary": "#7C3AED",        # violet : actions principales, « Oui »
    "primary_dark": "#5B21B6",
    "secondary": "#A78BFA",
    "accent": "#0891B2",         # cyan : « Non », éléments secondaires
    "background": "#FAF5FF",
    "card": "#FFFFFF",
    "foreground": "#1E1B4B",
    "muted": "#ECEEF9",
    "muted_fg": "#475569",
    "border": "#DDD6FE",
    "success": "#059669",
    "warning": "#D97706",
    "destructive": "#DC2626",
}

# Couleurs sémantiques de la variable cible
TARGET_COLORS = {"Oui": COLORS["primary"], "Non": COLORS["accent"]}

# Une couleur fixe par modèle (identique sur tous les graphiques)
MODEL_COLORS = {
    "Logistic Regression": COLORS["accent"],
    "Decision Tree": COLORS["warning"],
    "Random Forest": COLORS["primary"],
}

FONT_FAMILY = "Fira Sans, -apple-system, Segoe UI, Roboto, sans-serif"
MONO_FAMILY = "Fira Code, ui-monospace, Consolas, monospace"
