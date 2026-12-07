# TP Streamlit & Machine Learning — Bank Marketing

**Analyse et prédiction des souscriptions bancaires**
Mamary DIAWARA · L3 Intelligence Artificielle · Université Internationale Privée d'Excellence
Enseignant : Solemane COULIBALY

Application web Streamlit qui explore le jeu de données *Bank Marketing* (UCI, `bank-full.csv`), produit des visualisations interactives, entraîne trois modèles de classification et prédit si un nouveau client va souscrire un dépôt à terme.

---

## 1. Structure du projet

```
TP_BankMarketing/
├── app.py                  # Application Streamlit : menu latéral + 6 pages
├── data/
│   └── bank-full.csv       # Jeu de données (45 211 lignes, séparateur « ; »)
├── src/                    # Bonus POO
│   ├── dataset.py          # classe BankDataset    : load(), describe(), prepare()
│   ├── visualizer.py       # classe DataVisualizer : histogram(), pie(), boxplot()…
│   ├── model.py            # classe BankModel      : train(), predict(), evaluate()
│   ├── ui.py               # composants d'interface (CSS, cartes, encadrés)
│   └── theme.py            # couleurs et polices de l'interface
├── .streamlit/config.toml  # thème de l'application
├── rapport/                # rapport du TP + captures d'écran
├── requirements.txt
└── README.md
```

## 2. Installation et exécution

Prérequis : Python 3.10 ou plus récent.

```bash
pip install -r requirements.txt
streamlit run app.py
```

L'application s'ouvre dans le navigateur sur <http://localhost:8501>.

Avec un environnement conda, l'activer d'abord (`conda activate <nom_env>`), puis lancer les deux commandes ci-dessus depuis le dossier `TP_BankMarketing`.

## 3. Utilisation

| Page | Contenu |
|---|---|
| **Accueil** | Présentation, indicateurs clés, démarche, variables utilisées |
| **Données** | 10 premières lignes, dimensions, statistiques, valeurs manquantes, filtre sur l'âge, réponses aux questions |
| **Visualisation** | Les 4 graphiques Plotly (camembert, histogramme, barres, boxplot) + interprétation |
| **Apprentissage** | Prétraitement (Pipeline) + choix du modèle et de son hyperparamètre + bouton d'entraînement |
| **Évaluation** | Tableau Accuracy / Precision / Recall / F1, comparaison graphique, matrice de confusion, validation croisée |
| **Prédiction** | Formulaire client → classe prédite + probabilité, test sur plusieurs profils |

Ordre conseillé : **Apprentissage** (bouton « Entraîner les 3 modèles ») → **Évaluation** → **Prédiction**.
Les modèles entraînés sont conservés dans `st.session_state` pendant la navigation.

## 4. Choix techniques

- **Pipeline scikit-learn** (`ColumnTransformer` + classificateur) : `StandardScaler` sur `age` et `balance`, `OneHotEncoder(handle_unknown="ignore")` sur les 5 variables catégorielles. Le prétraitement est ajusté **uniquement sur le train** → aucune fuite de données.
- **Séparation** : `test_size=0.2`, `random_state=42`, `stratify=y` ; elle est calculée une seule fois (`st.cache_resource`) → les trois modèles sont comparés sur **exactement la même partition**.
- **Déséquilibre des classes** (11,7 % de « yes ») : l'accuracy seule est trompeuse ; l'application affiche aussi précision, rappel, F1, ROC AUC et propose l'option `class_weight="balanced"`.
- **Cache** : le CSV est lu une seule fois (`st.cache_resource`), l'interface reste fluide.
- **Interface** : design system généré avec le skill *ui-ux-pro-max* (style « AI-Native UI », violet `#7C3AED` / cyan `#0891B2`, polices Fira Sans / Fira Code), icônes Material/Lucide (pas d'emoji), contrastes ≥ 4,5:1, cibles ≥ 44 px, `prefers-reduced-motion` respecté.

## 5. Jeu de données

Moro, S., Cortez, P. & Rita, P. (2014). *A data-driven approach to predict the success of bank telemarketing.* Decision Support Systems.
Source : <https://archive.ics.uci.edu/dataset/222/bank+marketing> — fichier `bank-full.csv`.

## 6. Dépannage

| Problème | Solution |
|---|---|
| `streamlit: command not found` | Activer son environnement Python, ou lancer `python -m streamlit run app.py` |
| `ModuleNotFoundError: No module named 'src'` | Lancer la commande **depuis le dossier** `TP_BankMarketing` |
| Port 8501 déjà utilisé | `streamlit run app.py --server.port 8502` |
| Polices différentes hors connexion | Normal : Fira Sans est chargée depuis Google Fonts, sinon la police système est utilisée |
