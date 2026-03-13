# Mini Projet - Health-InsurTech

Prédiction éthique des frais médicaux annuels avec modèle interprétable + application Streamlit sécurisée.

## Structure

- `health_insurtech.csv` : dataset (1338 lignes, 23 colonnes, target `charges`)
- `notebook.ipynb` : analyse RGPD, modélisation interprétable, biais et mitigation
- `app.py` : dashboard + simulateur temps réel + consentement + authentification + logs
- `requirements.txt` : dépendances
- `.streamlit/config.toml` : thème + paramètres serveur
- `.streamlit/secrets.example.toml` : exemple de secrets

## Lancer en local

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .streamlit/secrets.example.toml .streamlit/secrets.toml
streamlit run app.py
```

## Secrets

Mettre vos identifiants dans `.streamlit/secrets.toml`:

```toml
[auth]
username = "admin"
password = "admin"
```

Ne pas versionner ce fichier.

## Déploiement Streamlit Cloud

1. Push sur GitHub.
2. Aller sur https://share.streamlit.io/.
3. New App -> sélectionner repo, branche, `app.py`.
4. Ajouter les secrets (même bloc `[auth]`) dans les paramètres de l’app.
5. Vérifier l’URL HTTPS publique.

## Éléments de conformité implémentés

- Consentement RGPD avant accès fonctionnel.
- Minimisation des données (PII excluses du modèle).
- Authentification basique.
- Validation des entrées et du dataset.
- Logs applicatifs (chargement, connexions, simulations).
