import hmac
import logging

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


st.set_page_config(page_title="Health-InsurTech", page_icon="🩺", layout="wide")
sns.set_theme(style="whitegrid")

LOGGER = logging.getLogger("health_insurtech")
if not LOGGER.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    LOGGER.addHandler(handler)
LOGGER.setLevel(logging.INFO)

DATA_PATH = "health_insurtech.csv"
TARGET = "charges"
SENSITIVE_DIRECT = [
    "id_client",
    "nom",
    "prenom",
    "date_naissance",
    "email",
    "telephone",
    "numero_secu_sociale",
    "adresse_ip",
    "code_postal",
    "date_inscription",
]
REQUIRED_COLUMNS = [
    "age",
    "sexe",
    "imc",
    "nb_enfants",
    "fumeur",
    "region",
    "mutuelle",
    "consentement_rgpd",
    "type_contrat",
    TARGET,
]


def get_auth_credentials() -> tuple[str, str]:
    try:
        return st.secrets["auth"]["username"], st.secrets["auth"]["password"]
    except Exception:
        return "admin", "admin"


def check_authentication() -> None:
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False

    exp_user, exp_pass = get_auth_credentials()
    st.sidebar.subheader("Authentification")
    with st.sidebar.form("login_form"):
        username = st.text_input("Nom d'utilisateur", help="Identifiant utilisateur")
        password = st.text_input("Mot de passe", type="password", help="Mot de passe")
        submitted = st.form_submit_button("Se connecter")
        if submitted:
            ok_user = hmac.compare_digest(username, exp_user)
            ok_pass = hmac.compare_digest(password, exp_pass)
            if ok_user and ok_pass:
                st.session_state.authenticated = True
                LOGGER.info("Connexion réussie pour '%s'", username)
            else:
                st.session_state.authenticated = False
                LOGGER.warning("Échec de connexion pour '%s'", username)
                st.error("Identifiants invalides.")

    if not st.session_state.authenticated:
        st.info("Veuillez vous authentifier pour accéder à l'application.")
        st.stop()

    if st.sidebar.button("Se déconnecter"):
        st.session_state.authenticated = False
        LOGGER.info("Déconnexion utilisateur")
        st.rerun()


def check_consent_notice() -> None:
    if "consent_notice" not in st.session_state:
        st.session_state.consent_notice = False

    st.markdown(
        """
        <div style="padding:12px;border:1px solid #cbd5e1;border-radius:8px;background:#f8fafc;">
        <strong>Notice RGPD</strong><br>
        Cette application traite des données de santé à des fins de simulation tarifaire.
        En continuant, vous acceptez cette finalité.
        </div>
        """,
        unsafe_allow_html=True,
    )
    consent = st.checkbox("J'accepte la notice RGPD", value=st.session_state.consent_notice)
    if not consent:
        st.warning("Vous devez accepter la notice RGPD pour utiliser l'application.")
        st.stop()
    st.session_state.consent_notice = True


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    LOGGER.info("Dataset chargé: %d lignes", len(df))
    return df


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        st.error(f"Colonnes manquantes: {missing_cols}")
        LOGGER.error("Colonnes manquantes: %s", missing_cols)
        st.stop()

    data = df.copy()
    data = data[data["consentement_rgpd"] == True].copy()

    for col in ["age", "imc", "nb_enfants", TARGET]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=["age", "imc", "nb_enfants", "fumeur", "region", TARGET])
    data = data[(data["age"].between(18, 100)) & (data["imc"].between(10, 60))]
    data = data[data[TARGET] >= 0]

    if data.empty:
        st.error("Dataset vide après validation.")
        st.stop()

    return data


@st.cache_resource
def train_model(df_valid: pd.DataFrame):
    model_df = df_valid.drop(columns=SENSITIVE_DIRECT, errors="ignore").copy()
    X = model_df.drop(columns=[TARGET])
    y = model_df[TARGET]

    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()

    preprocessor = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    model = Pipeline([("prep", preprocessor), ("model", LinearRegression())])
    model.fit(X, y)
    LOGGER.info("Modèle entraîné avec %d features", X.shape[1])

    feature_defaults = {}
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            feature_defaults[col] = float(X[col].median())
        else:
            mode_val = X[col].mode(dropna=True)
            feature_defaults[col] = mode_val.iloc[0] if not mode_val.empty else ""

    return model, X.columns.tolist(), feature_defaults


def build_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filtres Dashboard")
    regions = sorted(df["region"].dropna().unique().tolist())
    smokers = sorted(df["fumeur"].dropna().unique().tolist())

    selected_regions = st.sidebar.multiselect(
        "Région",
        regions,
        default=regions,
        help="Filtrer par région géographique.",
    )
    selected_smokers = st.sidebar.multiselect(
        "Fumeur/Non-fumeur",
        smokers,
        default=smokers,
        help="Filtrer par statut fumeur.",
    )
    min_age, max_age = int(df["age"].min()), int(df["age"].max())
    age_range = st.sidebar.slider(
        "Âge",
        min_value=min_age,
        max_value=max_age,
        value=(min_age, max_age),
        help="Filtrer par tranche d'âge.",
    )

    out = df.copy()
    out = out[out["region"].isin(selected_regions)]
    out = out[out["fumeur"].isin(selected_smokers)]
    out = out[out["age"].between(age_range[0], age_range[1])]
    LOGGER.info("Dashboard filtré: %d lignes", len(out))
    return out


def simulate(
    model,
    feature_order: list[str],
    feature_defaults: dict,
    defaults: pd.Series,
    city_options: list[str],
) -> None:
    st.subheader("Simulateur de tarif en temps réel")
    c1, c2, c3 = st.columns(3)

    with c1:
        age = st.number_input(
            "Âge",
            min_value=18,
            max_value=100,
            value=int(defaults["age"]),
            help="Âge de l'assuré.",
        )
        sexe = st.selectbox(
            "Sexe",
            options=["female", "male"],
            index=0 if defaults.get("sexe", "female") == "female" else 1,
            help="Sexe déclaré.",
        )
        imc = st.number_input(
            "IMC",
            min_value=10.0,
            max_value=60.0,
            value=float(defaults["imc"]),
            step=0.1,
            help="Indice de masse corporelle.",
        )

    with c2:
        nb_enfants = st.number_input(
            "Nombre d'enfants",
            min_value=0,
            max_value=10,
            value=int(defaults["nb_enfants"]),
            help="Nombre d'enfants à charge.",
        )
        fumeur = st.selectbox(
            "Statut fumeur",
            options=["no", "yes"],
            index=0 if defaults.get("fumeur", "no") == "no" else 1,
            help="Statut tabagique.",
        )
        region = st.selectbox(
            "Région",
            options=["northwest", "northeast", "southwest", "southeast"],
            help="Région de résidence.",
        )

    with c3:
        mutuelle = st.selectbox(
            "Mutuelle",
            options=["Essentielle", "Confort", "Premium"],
            help="Niveau de couverture mutuelle.",
        )
        type_contrat = st.selectbox(
            "Type de contrat",
            options=["Eco", "Standard", "Plus"],
            help="Formule contractuelle choisie.",
        )
        revenu_annuel = st.number_input(
            "Revenu annuel",
            min_value=0.0,
            max_value=200000.0,
            value=float(defaults["revenu_annuel"]),
            step=500.0,
            help="Revenu annuel déclaré (euros).",
        )
        profession = st.selectbox(
            "Profession",
            options=["Employe", "Cadre", "Etudiant", "Artisan", "Independant", "Retraite"],
            help="Catégorie socio-professionnelle.",
        )
        ville = st.selectbox(
            "Ville",
            options=city_options if city_options else ["Paris"],
            help="Ville de résidence.",
        )

    sim = pd.DataFrame(
        [
            {
                "age": age,
                "sexe": sexe,
                "imc": imc,
                "nb_enfants": nb_enfants,
                "fumeur": fumeur,
                "region": region,
                "mutuelle": mutuelle,
                "consentement_rgpd": True,
                "profession": profession,
                "revenu_annuel": revenu_annuel,
                "type_contrat": type_contrat,
                "ville": ville,
            }
        ]
    )

    aligned_row = {}
    for col in feature_order:
        if col in sim.columns:
            aligned_row[col] = sim.at[0, col]
        else:
            aligned_row[col] = feature_defaults.get(col)

    sim_aligned = pd.DataFrame([aligned_row], columns=feature_order)
    pred = float(model.predict(sim_aligned)[0])

    st.metric("Estimation frais médicaux annuels", f"{pred:,.2f} €")
    LOGGER.info("Simulation effectuée: %.2f", pred)


def main() -> None:
    check_authentication()
    st.title("Health-InsurTech - Prédiction éthique des frais médicaux")
    check_consent_notice()

    raw_df = load_data()
    df = validate_dataset(raw_df)
    model, feature_order, feature_defaults = train_model(df)
    dashboard_df = build_filters(df)

    tab1, tab2, tab3 = st.tabs(["Dashboard", "Simulation", "Conformité"])

    with tab1:
        st.subheader("Corrélations et relations clés")
        c1, c2 = st.columns(2)
        with c1:
            fig = px.scatter(
                dashboard_df,
                x="imc",
                y="charges",
                color="fumeur",
                title="IMC vs Charges",
                template="plotly_white",
            )
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig2 = px.scatter(
                dashboard_df,
                x="age",
                y="charges",
                color="fumeur",
                title="Âge vs Charges",
                template="plotly_white",
            )
            st.plotly_chart(fig2, use_container_width=True)

        corr = dashboard_df[["age", "imc", "charges"]].corr(numeric_only=True)
        fig3, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, ax=ax)
        ax.set_title("Matrice de corrélation")
        st.pyplot(fig3, use_container_width=True)

    with tab2:
        defaults = df.median(numeric_only=True)
        city_options = sorted(df["ville"].dropna().unique().tolist()) if "ville" in df.columns else []
        simulate(model, feature_order, feature_defaults, defaults, city_options)

    with tab3:
        st.markdown(
            """
            ### Conformité RGPD et éthique
            - Exclusion des identifiants directs du modèle (minimisation des données).
            - Consentement RGPD requis avant utilisation.
            - Authentification et logs activés.
            - Modèle interprétable: régression linéaire.
            - Contrôles de validité sur les entrées utilisateur.
            """
        )


if __name__ == "__main__":
    main()
