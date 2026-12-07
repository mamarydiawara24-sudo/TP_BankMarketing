"""
TP Streamlit & Machine Learning — Analyse et prédiction des souscriptions bancaires
Jeu de données : Bank Marketing (UCI) — bank-full.csv

Auteur  : Mamary DIAWARA — L3 Intelligence Artificielle, UIE
Lancer  : streamlit run app.py

Organisation (bonus POO) :
    src/dataset.py     -> BankDataset     : load(), describe(), prepare()
    src/visualizer.py  -> DataVisualizer  : histogram(), pie(), boxplot(), ...
    src/model.py       -> BankModel       : train(), predict(), evaluate()
    src/ui.py          -> composants d'interface (CSS, cartes, encadrés)
    app.py             -> navigation et pages (ce fichier)
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pandas as pd
import streamlit as st

from src.dataset import (
    CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, RANDOM_STATE, TEST_SIZE, BankDataset,
)
from src.model import MODEL_SPECS, BankModel
from src.theme import COLORS
from src.ui import answer, card, fmt_int, hero, icon, inject_css, pipeline
from src.visualizer import JOB_FR, DataVisualizer

DATA_PATH = Path(__file__).parent / "data" / "bank-full.csv"
AUTHOR = "Mamary DIAWARA"

# --------------------------------------------------------------------------- #
# Configuration générale de la page
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Bank Marketing - Machine Learning",
    page_icon=":material/account_balance:",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()

# Libellés français des modalités (les données restent en anglais)
MARITAL_FR = {"married": "Marié(e)", "single": "Célibataire", "divorced": "Divorcé(e) / Veuf(ve)"}
EDUCATION_FR = {"primary": "Primaire", "secondary": "Secondaire", "tertiary": "Supérieur", "unknown": "Inconnu"}
YESNO_FR = {"no": "Non", "yes": "Oui"}


# --------------------------------------------------------------------------- #
# Données et état de session
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Chargement du jeu de données…")
def get_dataset(content: bytes | None) -> BankDataset:
    """Charge le jeu de données une seule fois (mis en cache).
    content = octets d'un fichier téléversé, ou None pour data/bank-full.csv."""
    source = io.BytesIO(content) if content is not None else DATA_PATH
    dataset = BankDataset(source)
    dataset.load()
    return dataset


@st.cache_resource(show_spinner=False)
def get_split(_dataset: BankDataset, key: str):
    """Séparation train/test calculée une seule fois par jeu de données
    -> les trois modèles sont comparés sur EXACTEMENT la même partition."""
    return _dataset.prepare()


def init_state() -> None:
    st.session_state.setdefault("upload", None)       # octets du CSV téléversé
    st.session_state.setdefault("upload_name", None)
    st.session_state.setdefault("models", {})         # nom -> BankModel entraîné
    st.session_state.setdefault("data_key", None)


def current_data():
    """Renvoie (dataset, clé) en tenant compte d'un éventuel fichier téléversé."""
    content = st.session_state.upload
    key = hashlib.md5(content).hexdigest() if content else "default"
    if st.session_state.data_key != key:  # nouveau jeu de données -> on oublie les anciens modèles
        st.session_state.models = {}
        st.session_state.data_key = key
    return get_dataset(content), key


def train_model(name: str, value, balanced: bool, X_train, y_train, X_test, y_test) -> BankModel:
    model = BankModel(name, value, balanced).train(X_train, y_train)
    model.evaluate(X_test, y_test)
    st.session_state.models[name] = model  # st.session_state : conservé entre les pages
    return model


def train_all_default(X_train, y_train, X_test, y_test) -> None:
    progress = st.progress(0.0, text="Entraînement des trois modèles…")
    for i, name in enumerate(MODEL_SPECS):
        progress.progress(i / 3, text=f"Entraînement : {name}…")
        train_model(name, MODEL_SPECS[name].default, False, X_train, y_train, X_test, y_test)
    progress.progress(1.0, text="Les trois modèles sont entraînés.")


def results_table() -> pd.DataFrame:
    rows = {name: m.metrics for name, m in st.session_state.models.items() if m.metrics}
    df = pd.DataFrame(rows).T
    df.index.name = "Modèle"
    order = [m for m in MODEL_SPECS if m in df.index]
    return df.loc[order]


init_state()
try:
    dataset, data_key = current_data()
except Exception as exc:  # fichier invalide téléversé
    st.session_state.upload = None
    st.error(f"Impossible de lire le fichier : {exc}")
    dataset, data_key = current_data()

df = dataset.df
X_train, X_test, y_train, y_test = get_split(dataset, data_key)
viz = DataVisualizer(df)


# --------------------------------------------------------------------------- #
# Menu latéral
# --------------------------------------------------------------------------- #
PAGES = {
    "Accueil": ":material/home:",
    "Données": ":material/table_view:",
    "Visualisation": ":material/bar_chart:",
    "Apprentissage": ":material/model_training:",
    "Évaluation": ":material/fact_check:",
    "Prédiction": ":material/online_prediction:",
}

with st.sidebar:
    st.markdown(
        f"""<div class="side-brand"><div class="logo">{icon('landmark', 22, '#FFFFFF')}</div>
<div><div class="t">Bank Marketing</div><div class="s">Machine Learning Dashboard</div></div></div>""",
        unsafe_allow_html=True,
    )
    st.markdown("**Menu principal**")
    page = st.sidebar.radio(
        "Menu principal",
        list(PAGES),
        format_func=lambda p: f"{PAGES[p]}  {p}",
        label_visibility="collapsed",
    )
    st.divider()
    status = "".join(
        f'<div><span class="dot {"on" if n in st.session_state.models else "off"}"></span>{n}</div>'
        for n in MODEL_SPECS
    )
    source = st.session_state.upload_name or "data/bank-full.csv"
    st.markdown(
        f'<div class="side-status"><b>Modèles entraînés</b>{status}'
        f'<div style="margin-top:12px"><b>Source</b><br><span class="mono" style="font-size:0.8rem">{source}</span></div></div>',
        unsafe_allow_html=True,
    )
    st.divider()
    st.caption(f"TP Streamlit & ML · {AUTHOR}\n\nL3 IA · Université Internationale Privée d'Excellence")


# =========================================================================== #
# PAGE : ACCUEIL (Exercice 1)
# =========================================================================== #
if page == "Accueil":
    st.title(":material/account_balance: Bank Marketing - Machine Learning")
    hero(
        "Machine Learning Dashboard",
        "Bienvenue dans l'application",
        "Analyser les campagnes de marketing d'une banque portugaise, comparer trois modèles de "
        "classification et prédire si un client va souscrire un dépôt à terme.",
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clients", fmt_int(dataset.n_rows))
    c2.metric("Variables retenues", len(FEATURES) + 1, help="7 variables explicatives + la cible y")
    c3.metric("Taux de souscription", f"{dataset.subscription_rate():.1f} %")
    c4.metric("Modèles entraînés", f"{len(st.session_state.models)} / 3")

    st.header("Démarche suivie")
    steps = [
        ("01 · Données", "database", "Explorer", "Charger bank-full.csv, statistiques, valeurs manquantes, filtre sur l'âge."),
        ("02 · Visualisation", "chart", "Comprendre", "Quatre graphiques interactifs Plotly pour repérer les profils qui souscrivent."),
        ("03 · Apprentissage", "brain", "Entraîner", "Pipeline prétraitement + modèle : régression logistique, arbre, forêt aléatoire."),
        ("04 · Évaluation", "target", "Comparer", "Accuracy, précision, rappel, F1, matrice de confusion sur la même partition."),
        ("05 · Prédiction", "user", "Décider", "Formulaire client : classe prédite et probabilité de souscription."),
        ("Bonus · POO", "sparkles", "Structurer", "Classes BankDataset, DataVisualizer et BankModel avec encapsulation."),
    ]
    for row in (steps[:3], steps[3:]):
        cols = st.columns(3)
        for col, (s, ic, t, txt) in zip(cols, row):
            col.markdown(card(s, ic, t, txt), unsafe_allow_html=True)
        st.write("")

    st.header("Variables utilisées")
    st.markdown("La variable cible **y** indique si le client a souscrit (*yes*) ou non (*no*) à un dépôt bancaire à terme.")
    st.dataframe(
        pd.DataFrame({
            "Variable": ["age", "job", "marital", "education", "balance", "housing", "loan", "y"],
            "Description": ["Âge du client", "Profession", "Situation matrimoniale", "Niveau d'études",
                            "Solde bancaire moyen (€)", "Crédit immobilier", "Prêt personnel", "Souscription bancaire"],
            "Type": ["Numérique", "Catégorielle", "Catégorielle", "Catégorielle", "Numérique",
                     "Catégorielle", "Catégorielle", "Cible"],
        }),
        hide_index=True, width="stretch",
    )
    st.info("Utilisez le menu à gauche pour parcourir les pages dans l'ordre : Données → Visualisation → "
            "Apprentissage → Évaluation → Prédiction.", icon=":material/info:")


# =========================================================================== #
# PAGE : DONNÉES (Exercice 2)
# =========================================================================== #
elif page == "Données":
    st.title(":material/table_view: Données")
    st.write("Chargement et exploration du jeu de données Bank Marketing.")

    with st.expander("Charger un autre fichier CSV (facultatif)", icon=":material/upload_file:"):
        st.write("Par défaut, l'application lit `data/bank-full.csv`. Vous pouvez téléverser une autre "
                 "version du fichier (séparateur « ; »).")
        uploaded = st.file_uploader("Fichier bank-full.csv", type=["csv"])
        cu1, cu2 = st.columns(2)
        if uploaded is not None and cu1.button("Utiliser ce fichier", type="primary"):
            st.session_state.upload = uploaded.getvalue()
            st.session_state.upload_name = uploaded.name
            st.rerun()
        if st.session_state.upload is not None and cu2.button("Revenir au fichier par défaut"):
            st.session_state.upload = None
            st.session_state.upload_name = None
            st.rerun()

    # 3. Nombre de lignes et de colonnes + 5. valeurs manquantes
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Lignes (clients)", fmt_int(dataset.n_rows))
    m2.metric("Colonnes", dataset.n_cols)
    m3.metric("Valeurs manquantes", int(df.isnull().sum().sum()))
    m4.metric("Ont souscrit", f"{dataset.subscription_rate():.2f} %")

    # 2. Dix premières observations
    st.header("Aperçu : les dix premières observations")
    st.dataframe(df.head(10), width="stretch")

    # 4. Statistiques descriptives
    st.header("Statistiques descriptives")
    t1, t2 = st.tabs(["Variables numériques", "Variables catégorielles"])
    with t1:
        st.dataframe(dataset.describe().style.format(precision=2, thousands=" ", decimal=","), width="stretch")
    with t2:
        st.dataframe(dataset.describe_categorical(), width="stretch")

    # 5. Valeurs manquantes
    st.header("Valeurs manquantes")
    v1, v2 = st.columns(2)
    with v1:
        st.markdown("**Valeurs manquantes (NaN)** — `df.isnull().sum()`")
        st.dataframe(dataset.missing_values(), width="stretch")
    with v2:
        st.markdown("**Modalité « unknown »** — information absente codée comme une catégorie")
        st.dataframe(dataset.unknown_values(), width="stretch")
    st.caption("Aucun NaN : le fichier est complet. La modalité « unknown » est conservée comme une catégorie à "
               "part entière (le OneHotEncoder lui crée sa propre colonne).")

    # 6. Filtre sur l'âge
    st.header("Filtrer les clients par âge")
    a_min, a_max = int(df["age"].min()), int(df["age"].max())
    age_range = st.slider("Tranche d'âge", a_min, a_max, (25, 60), help="Glissez les deux curseurs.")
    filtered = dataset.filter_age(*age_range)
    f1, f2, f3 = st.columns(3)
    f1.metric("Clients dans la tranche", fmt_int(len(filtered)), f"{len(filtered) / dataset.n_rows * 100:.1f} % du total",
              delta_color="off")
    f2.metric("Âge moyen", f"{filtered['age'].mean():.1f} ans" if len(filtered) else "—")
    f3.metric("Taux de souscription", f"{dataset.subscription_rate(filtered):.1f} %",
              f"{dataset.subscription_rate(filtered) - dataset.subscription_rate():+.1f} pt vs global")
    st.dataframe(filtered[FEATURES + ["y"]], width="stretch", height=300)

    # Questions
    st.header("Réponses aux questions")
    types = dataset.variable_types()
    st.dataframe(types, width="stretch")
    n_yes = int((df["y"] == "yes").sum())
    answer("Combien de clients sont présents dans le jeu de données ?",
           f"Le jeu de données contient <b>{fmt_int(dataset.n_rows)} clients</b> (lignes) décrits par "
           f"{dataset.n_cols} colonnes, dont 8 sont retenues pour ce TP.")
    answer("Quelles sont les variables numériques et catégorielles ?",
           f"<b>Numériques :</b> {', '.join(NUMERIC_FEATURES)}. "
           f"<b>Catégorielles :</b> {', '.join(CATEGORICAL_FEATURES)}. "
           "<b>Cible :</b> y (binaire yes / no).")
    answer("Quel est le pourcentage de clients ayant souscrit ?",
           f"<b>{dataset.subscription_rate():.2f} %</b> des clients ont souscrit ({fmt_int(n_yes)} sur "
           f"{fmt_int(dataset.n_rows)}). Les classes sont donc fortement déséquilibrées : environ 1 client sur 9.")


# =========================================================================== #
# PAGE : VISUALISATION (Exercice 3)
# =========================================================================== #
elif page == "Visualisation":
    st.title(":material/bar_chart: Visualisation")
    st.write("Quatre graphiques interactifs (survolez-les pour voir les valeurs exactes).")

    a_min, a_max = int(df["age"].min()), int(df["age"].max())
    with st.container(border=True):
        cf1, cf2 = st.columns([3, 1])
        age_range = cf1.slider("Filtrer les graphiques par âge", a_min, a_max, (a_min, a_max))
        clip = cf2.toggle("Masquer les soldes extrêmes", value=True,
                          help="Limite l'axe du boxplot aux 1er–99e centiles pour rendre les boîtes lisibles.")
    sub = dataset.filter_age(*age_range)
    v = DataVisualizer(sub)
    rates = dataset.rate_by("job", sub)  # taux de souscription par profession (groupby + yes/no -> 1/0)

    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(v.pie(), width="stretch")
    with g2:
        st.plotly_chart(v.histogram(), width="stretch")
    g3, g4 = st.columns(2)
    with g3:
        st.plotly_chart(v.bar_rate(rates), width="stretch")
    with g4:
        st.plotly_chart(v.boxplot(clip=clip), width="stretch")
        med = sub.groupby("y")["balance"].median()
        mean = sub.groupby("y")["balance"].mean()
        st.dataframe(
            pd.DataFrame({"Médiane (€)": med, "Moyenne (€)": mean}).rename(index={"no": "Non", "yes": "Oui"})
            .style.format(precision=0, thousands=" "),
            width="stretch",
        )

    st.header("Réponses aux questions")
    share_no = (sub["y"] == "no").mean() * 100 if len(sub) else 0
    top = rates.head(3)
    top_txt = ", ".join(f"<b>{JOB_FR.get(j, j)}</b> ({t:.1f} %)" for j, t in zip(top["job"], top["taux"]))
    low = rates.tail(1).iloc[0] if len(rates) else None
    answer("Quelle est la classe majoritaire ?",
           f"La classe majoritaire est <b>« no » (non-souscription)</b> avec {share_no:.1f} % des clients. "
           "Un modèle qui répondrait toujours « non » aurait déjà cette accuracy : c'est la référence à battre.")
    answer("Quelles professions présentent les taux de souscription les plus élevés ?",
           f"{top_txt}. Ce sont des clients disponibles ou disposant d'épargne. "
           + (f"À l'opposé, la profession <b>{JOB_FR.get(low['job'], low['job'])}</b> a le taux le plus bas "
              f"({low['taux']:.1f} %)." if low is not None else ""))
    if len(sub) and {"yes", "no"} <= set(sub["y"]):
        answer("Existe-t-il une différence entre les soldes des souscripteurs et des non-souscripteurs ?",
               f"Oui. Le solde médian des souscripteurs (<b>{med['yes']:,.0f} €</b>) est nettement supérieur à celui des "
               f"non-souscripteurs (<b>{med['no']:,.0f} €</b>), la moyenne aussi ({mean['yes']:,.0f} € contre "
               f"{mean['no']:,.0f} €). Mais les boîtes se chevauchent beaucoup et il existe de nombreuses valeurs "
               "extrêmes : le solde aide à prédire, sans suffire à lui seul.".replace(",", " "))


# =========================================================================== #
# PAGE : APPRENTISSAGE (Exercices 4 et 5)
# =========================================================================== #
elif page == "Apprentissage":
    st.title(":material/model_training: Apprentissage")
    st.write("Prétraitement des données puis entraînement des modèles de classification.")

    # ----- Exercice 4 : prétraitement -----
    st.header("Prétraitement des données")
    pipeline(["7 variables explicatives X", "Cible y : yes→1, no→0", "Split 80/20 stratifié",
              "StandardScaler (age, balance)", "OneHotEncoder (5 catégorielles)", "Classificateur"])
    p1, p2, p3, p4 = st.columns(4)
    p1.metric(f"Entraînement ({(1 - TEST_SIZE) * 100:.0f} %)", fmt_int(len(X_train)))
    p2.metric(f"Test ({TEST_SIZE * 100:.0f} %)", fmt_int(len(X_test)))
    p3.metric("Souscripteurs (train)", f"{y_train.mean() * 100:.2f} %")
    p4.metric("Souscripteurs (test)", f"{y_test.mean() * 100:.2f} %")
    with st.expander("Voir le code du prétraitement", icon=":material/code:"):
        st.code(
            f"""X = df{FEATURES}
y = (df["y"] == "yes").astype(int)          # yes -> 1, no -> 0

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size={TEST_SIZE}, random_state={RANDOM_STATE}, stratify=y)

preprocessing = ColumnTransformer([
    ("num", StandardScaler(), {NUMERIC_FEATURES}),
    ("cat", OneHotEncoder(handle_unknown="ignore"), {CATEGORICAL_FEATURES}),
])
model = Pipeline([("preprocessing", preprocessing), ("classifier", clf)])
model.fit(X_train, y_train)   # le prétraitement est ajusté UNIQUEMENT sur le train""",
            language="python",
        )
    answer("Pourquoi faut-il séparer les données d'entraînement et les données de test ?",
           "Pour mesurer la capacité du modèle à <b>généraliser</b> à des clients qu'il n'a jamais vus. Évalué sur ses "
           "propres données d'entraînement, un modèle peut simplement les avoir mémorisées (surapprentissage) et "
           "afficher un score trompeur. C'est aussi pour cela que le scaler et l'encodeur sont ajustés uniquement "
           "sur le train (dans le Pipeline) : sinon des informations du test « fuiraient » dans l'apprentissage. "
           "Le paramètre <code>stratify=y</code> garde la même proportion de souscripteurs (≈ 11,7 %) dans les deux ensembles.")

    # ----- Exercice 5 : configuration et entraînement -----
    st.header("Configuration de l'apprentissage")
    with st.container(border=True):
        col_a, col_b = st.columns([1, 1])
        with col_a:
            algo = st.selectbox("Algorithme", list(MODEL_SPECS), index=2)
            spec = MODEL_SPECS[algo]
        with col_b:
            if algo == "Logistic Regression":
                value = st.select_slider(spec.label, options=[0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0],
                                         value=1.0, help=spec.help)
            elif algo == "Decision Tree":
                value = st.slider(spec.label, 1, 30, 5, help=spec.help)
            else:
                value = st.slider(spec.label, 10, 300, 100, step=10, help=spec.help)
        balanced = st.checkbox(
            "Pondérer les classes (class_weight = \"balanced\")",
            value=False,
            help="Donne plus de poids aux souscripteurs (classe minoritaire) : le rappel augmente, "
                 "la précision et l'accuracy baissent. Désactivé par défaut pour respecter la fiche.",
        )
        b1, b2 = st.columns(2)
        go_one = b1.button(f"Entraîner {algo}", type="primary", width="stretch", icon=":material/play_arrow:")
        go_all = b2.button("Entraîner les 3 modèles (paramètres par défaut)", width="stretch",
                           icon=":material/done_all:")

    if go_one:
        with st.spinner(f"Entraînement de {algo} en cours…"):
            model = train_model(algo, value, balanced, X_train, y_train, X_test, y_test)
        st.session_state.flash = (f"{algo} entraîné en {model.train_time:.2f} s ({model.describe_params()}). "
                                  f"F1-score sur le test : {model.metrics['F1-score']:.3f}")
        st.rerun()  # relance pour mettre à jour le menu latéral (statut des modèles)
    if go_all:
        train_all_default(X_train, y_train, X_test, y_test)
        st.session_state.flash = "Les trois modèles sont entraînés. Rendez-vous sur la page Évaluation."
        st.rerun()
    if st.session_state.get("flash"):
        st.success(st.session_state.pop("flash"), icon=":material/check_circle:")

    if st.session_state.models:
        st.header("Modèles en mémoire")
        st.dataframe(
            pd.DataFrame([
                {"Modèle": n, "Hyperparamètre": m.describe_params(), "Durée (s)": round(m.train_time, 2),
                 "Accuracy": m.metrics["Accuracy"], "F1-score": m.metrics["F1-score"]}
                for n, m in st.session_state.models.items()
            ]).style.format({"Durée (s)": "{:.2f}", "Accuracy": "{:.3f}", "F1-score": "{:.3f}"}),
            hide_index=True, width="stretch",
        )
        st.caption("Les modèles sont conservés dans st.session_state : ils restent disponibles en changeant de page.")


# =========================================================================== #
# PAGE : ÉVALUATION (Exercice 6)
# =========================================================================== #
elif page == "Évaluation":
    st.title(":material/fact_check: Évaluation")
    st.write("Performances des modèles sur l'ensemble de test (même partition pour les trois).")

    if not st.session_state.models:
        st.warning("Aucun modèle n'est encore entraîné.", icon=":material/warning:")
        if st.button("Entraîner les 3 modèles maintenant", type="primary", icon=":material/done_all:"):
            train_all_default(X_train, y_train, X_test, y_test)
            st.rerun()
        st.stop()

    results = results_table()
    baseline = 1 - y_test.mean()  # accuracy d'un modèle qui répond toujours « non »
    missing = [m for m in MODEL_SPECS if m not in results.index]
    if missing:
        st.info(f"Modèle(s) non entraîné(s) : {', '.join(missing)}. Entraînez-les pour une comparaison complète.",
                icon=":material/info:")
        if st.button("Compléter avec les paramètres par défaut", icon=":material/add:"):
            for name in missing:
                with st.spinner(f"Entraînement de {name}…"):
                    train_model(name, MODEL_SPECS[name].default, False, X_train, y_train, X_test, y_test)
            st.rerun()

    st.header("Tableau des résultats")
    best = results.idxmax()
    st.dataframe(
        results.style.format("{:.3f}").highlight_max(axis=0, color="#EDE9FE"),
        width="stretch",
    )
    st.caption("Case surlignée = meilleur score de la colonne. ROC AUC est ajouté en complément (indépendant du seuil).")

    st.plotly_chart(viz.model_comparison(results.drop(columns=["ROC AUC"])), width="stretch")

    st.header("Matrice de confusion")
    sel = st.segmented_control("Modèle", list(results.index), default=best["F1-score"]) or best["F1-score"]
    m = st.session_state.models[sel]
    cm = m.confusion
    cc1, cc2 = st.columns([3, 2])
    with cc1:
        st.plotly_chart(viz.confusion_matrix(cm, f"{sel} · {m.describe_params()}"), width="stretch")
    with cc2:
        tn, fp, fn, tp = cm.ravel()
        st.metric("Vrais positifs (souscripteurs trouvés)", fmt_int(tp))
        st.metric("Faux négatifs (souscripteurs manqués)", fmt_int(fn))
        st.metric("Faux positifs (appels inutiles)", fmt_int(fp))
        st.caption(f"Sur {fmt_int(tp + fn)} souscripteurs réels du test, le modèle en retrouve {tp / (tp + fn) * 100:.1f} %.")

    with st.expander("Validation croisée (complément, 5 plis sur le train)", icon=":material/repeat:"):
        st.write("Score F1 moyen sur 5 découpages stratifiés de l'ensemble d'entraînement : plus robuste qu'un seul split.")
        if st.button("Lancer la validation croisée", icon=":material/play_arrow:"):
            with st.spinner("Validation croisée en cours (la forêt aléatoire peut prendre une minute)…"):
                for mdl in st.session_state.models.values():
                    mdl.cross_validate(X_train, y_train)
        cv_rows = [{"Modèle": n, "F1 moyen": md.cv["mean"], "Écart-type": md.cv["std"]}
                   for n, md in st.session_state.models.items() if md.cv]
        if cv_rows:
            st.dataframe(pd.DataFrame(cv_rows).style.format({"F1 moyen": "{:.3f}", "Écart-type": "{:.3f}"}),
                         hide_index=True, width="stretch")

    st.header("Réponses aux questions")
    acc_best = results.loc[best["Accuracy"], "Accuracy"]
    answer("Quel modèle possède la meilleure Accuracy ?",
           f"<b>{best['Accuracy']}</b> avec une accuracy de {acc_best:.3f}. À comparer à la référence naïve "
           f"« toujours non » : {baseline:.3f}. "
           + ("Le gain est quasi nul : ce modèle prédit presque toujours « non »."
              if acc_best - baseline < 0.01 else "Le modèle fait mieux que cette référence."))
    answer("Quel modèle possède le meilleur F1-score ?",
           f"<b>{best['F1-score']}</b> avec un F1-score de {results.loc[best['F1-score'], 'F1-score']:.3f}.")
    answer("Pourquoi l'Accuracy seule est-elle insuffisante ?",
           f"Les classes sont déséquilibrées : {baseline * 100:.1f} % des clients du test n'ont pas souscrit. Un modèle "
           f"qui prédit toujours « non » obtient donc déjà {baseline:.3f} d'accuracy… sans trouver un seul souscripteur. "
           "Or, pour la banque, l'enjeu est justement de repérer les souscripteurs : il faut regarder le "
           "<b>rappel</b> (souscripteurs retrouvés), la <b>précision</b> (appels utiles) et le <b>F1-score</b> qui les combine.")
    chosen = best["F1-score"]
    r = results.loc[chosen]
    answer("Quel modèle retenez-vous ? Justifier.",
           f"Je retiens <b>{chosen}</b> : c'est le meilleur compromis précision / rappel (F1 = {r['F1-score']:.3f}, "
           f"rappel = {r['Recall']:.3f}, ROC AUC = {r['ROC AUC']:.3f}). Une accuracy élevée avec un rappel proche de 0 "
           "serait inutile pour une campagne marketing. Avec seulement 7 variables socio-démographiques, les scores "
           "restent modestes : il faudrait ajouter les variables de contact (mois, nombre d'appels, résultat de la "
           "campagne précédente) pour aller plus loin.")


# =========================================================================== #
# PAGE : PRÉDICTION (Exercice 7)
# =========================================================================== #
elif page == "Prédiction":
    st.title(":material/online_prediction: Prédiction bancaire")
    st.write("Renseignez les caractéristiques d'un nouveau client pour estimer sa probabilité de souscription.")

    if not st.session_state.models:
        st.warning("Aucun modèle n'est encore entraîné.", icon=":material/warning:")
        if st.button("Entraîner les 3 modèles maintenant", type="primary", icon=":material/done_all:"):
            train_all_default(X_train, y_train, X_test, y_test)
            st.rerun()
        st.stop()

    names = list(st.session_state.models)
    best_name = max(names, key=lambda n: st.session_state.models[n].metrics["F1-score"])
    model_name = st.selectbox("Modèle utilisé", names, index=names.index(best_name),
                              help="Par défaut : le modèle avec le meilleur F1-score.")
    model = st.session_state.models[model_name]

    jobs = dataset.categories("job")
    col_form, col_res = st.columns([3, 2], gap="large")
    with col_form:
        with st.form("prediction_form", border=True):
            f1, f2 = st.columns(2)
            age = f1.number_input("Âge (ans)", min_value=18, max_value=100, value=35, step=1)
            job = f2.selectbox("Profession", jobs, index=jobs.index("technician") if "technician" in jobs else 0,
                               format_func=lambda j: JOB_FR.get(j, j))
            marital = f1.selectbox("Situation matrimoniale", list(MARITAL_FR), format_func=MARITAL_FR.get)
            education = f2.selectbox("Niveau d'études", list(EDUCATION_FR), index=2, format_func=EDUCATION_FR.get)
            balance = f1.number_input("Solde bancaire annuel moyen (€)", value=2500, step=100)
            housing = f2.selectbox("Crédit immobilier", list(YESNO_FR), format_func=YESNO_FR.get)
            loan = f1.selectbox("Prêt personnel", list(YESNO_FR), format_func=YESNO_FR.get)
            submitted = st.form_submit_button("Prédire la souscription", type="primary", width="stretch",
                                              icon=":material/online_prediction:")

    with col_res:
        if submitted:
            # Même colonnes (et même ordre) que les données d'entraînement
            client = pd.DataFrame([{
                "age": age, "job": job, "marital": marital, "education": education,
                "balance": balance, "housing": housing, "loan": loan,
            }])[FEATURES]
            pred = int(model.predict(client)[0])
            proba = float(model.predict_proba(client)[0])
            kind, word = ("yes", "Oui") if pred == 1 else ("no", "Non")
            msg = ("Client à cibler en priorité lors de la campagne." if pred == 1
                   else "Probabilité inférieure au seuil de 50 % : client peu susceptible de souscrire.")
            st.markdown(
                f'<div class="result {kind}"><div class="label">Souscription prédite</div>'
                f'<div class="value">{word}</div><p>{msg}</p></div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(viz.probability_gauge(proba), width="stretch")
            st.caption(f"Probabilité estimée de souscription : {proba * 100:.1f} % · modèle : {model_name} "
                       f"({model.describe_params()}) · seuil de décision : 50 %.")
        else:
            st.markdown(
                f'<div class="card"><div style="color:{COLORS["primary"]}">{icon("user", 26)}</div>'
                "<h4>En attente d'un profil</h4><p>Remplissez le formulaire puis cliquez sur "
                "« Prédire la souscription » pour afficher la classe prédite et la probabilité estimée.</p></div>",
                unsafe_allow_html=True,
            )

    # Test sur trois profils différents (demandé par la fiche)
    st.header("Test sur trois profils types")
    profiles = pd.DataFrame([
        {"Profil": "Étudiante, 23 ans", "age": 23, "job": "student", "marital": "single", "education": "tertiary",
         "balance": 1200, "housing": "no", "loan": "no"},
        {"Profil": "Retraité, 67 ans", "age": 67, "job": "retired", "marital": "married", "education": "secondary",
         "balance": 6000, "housing": "no", "loan": "no"},
        {"Profil": "Ouvrier, 38 ans", "age": 38, "job": "blue-collar", "marital": "married", "education": "primary",
         "balance": 150, "housing": "yes", "loan": "yes"},
        {"Profil": "Technicien, 35 ans", "age": 35, "job": "technician", "marital": "married", "education": "tertiary",
         "balance": 2500, "housing": "no", "loan": "no"},
    ])
    out = profiles.copy()
    out["Probabilité"] = model.predict_proba(profiles[FEATURES])
    out["Prédiction"] = ["Oui" if p == 1 else "Non" for p in model.predict(profiles[FEATURES])]
    out["job"] = out["job"].map(JOB_FR)
    out["marital"] = out["marital"].map(MARITAL_FR)
    out["education"] = out["education"].map(EDUCATION_FR)
    out["housing"] = out["housing"].map(YESNO_FR)
    out["loan"] = out["loan"].map(YESNO_FR)
    st.dataframe(
        out.style.format({"Probabilité": "{:.1%}", "balance": lambda b: f"{b:,} €".replace(",", " ")}),
        hide_index=True, width="stretch",
        column_config={"age": "Âge", "job": "Profession", "marital": "Situation", "education": "Études",
                       "balance": "Solde", "housing": "Crédit immo.", "loan": "Prêt perso."},
    )
    st.caption(f"Résultats calculés automatiquement avec le modèle « {model_name} ». Les profils d'étudiant et de "
               "retraité sans crédit ont des probabilités plus élevées, cohérent avec la page Visualisation.")
