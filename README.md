# Système de recommandation d'articles — MVP

[![CI](https://github.com/LuckyFox31/oc_10/actions/workflows/ci.yml/badge.svg)](https://github.com/LuckyFox31/oc_10/actions/workflows/ci.yml)
[![Deploy Azure Function](https://github.com/LuckyFox31/oc_10/actions/workflows/deploy-function.yml/badge.svg)](https://github.com/LuckyFox31/oc_10/actions/workflows/deploy-function.yml)

Système de recommandation d'articles déployé sur **Azure Functions**, avec une interface **Streamlit** de démo et un pipeline ML reproductible.

User story livrée :
> *« En tant qu'utilisateur, je reçois une sélection de 5 articles. »*

---

## 🔄 CI/CD

Le projet utilise **GitHub Actions** pour automatiser le cycle de vie :

| Workflow                                                       | Déclencheur                                         | Rôle                                              |
|----------------------------------------------------------------|-----------------------------------------------------|---------------------------------------------------|
| [`ci.yml`](.github/workflows/ci.yml)                           | Push / PR sur `main`                                | Lint + validation syntaxe + check des dépendances |
| [`deploy-function.yml`](.github/workflows/deploy-function.yml) | Push sur `main` modifiant `scripts/azure_function/` | Déploiement automatique de la Function sur Azure  |

Voir la section [Configuration CI/CD](#-configuration-cicd) pour la mise en place du secret Azure.

---

## 📑 Documentation

- [📐 Architecture actuelle (MVP)](docs/architecture-actuelle.md)
- [🎯 Architecture cible (passage à l'échelle)](docs/architecture-cible.md)

---

## 🏗️ Structure du projet

```
prod/
├── docs/                        # Documentation + schémas
│   ├── architecture-actuelle.md
│   ├── architecture-cible.md
│   ├── schema_mvp.png
│   └── schema_cible.png
│
├── notebook.ipynb               # Notebook de R&D (EDA, entraînement, comparaison 6 modèles)
│
├── scripts/
│   ├── azure_function/          # Code de l'Azure Function (déployable)
│   │   ├── function_app.py      # Endpoint HTTP /api/recommend
│   │   ├── host.json
│   │   ├── requirements.txt     # numpy + scipy (léger)
│   │   ├── environment.yml      # Env conda pour dev local
│   │   └── artifacts/           # Modèle sérialisé (gitignored, généré par le notebook)
│   │
│   ├── streamlit/               # Application de démo
│   │   ├── app.py
│   │   └── requirements.txt
│   │
│   └── data/                    # Données brutes (gitignored)
│
└── README.md
```

---

## 🚀 Démarrage rapide

### Prérequis
- Python 3.11
- Conda
- [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli)
- [Azure Functions Core Tools v4](https://learn.microsoft.com/azure/azure-functions/functions-run-local)
- Un compte Azure (tier gratuit suffit)

### 1. Cloner le repo

```bash
git clone git@github.com:LuckyFox31/oc_10.git
cd oc_10
```

### 2. Récupérer les données

Le dataset Globo.com est trop volumineux pour Git. Téléchargez-le depuis Kaggle :

[News Portal User Interactions by Globo.com](https://www.kaggle.com/datasets/gspmoreira/news-portal-user-interactions-by-globocom)

Puis place les fichiers dans `scripts/data/` :

```
scripts/data/
├── articles_embeddings.pickle
├── articles_metadata.csv
└── clicks/
    └── *.csv
```

---

## 🧪 Entraîner le modèle

Le notebook `notebook.ipynb` contient le pipeline complet :
1. Chargement + nettoyage des données
2. Pondération métier (implicite → explicite)
3. Split temporel leave-last-out
4. PCA des embeddings
5. Comparaison de 6 modèles (Random, Popularity, Content-Based, ALS, Surprise, LightFM)
6. Entraînement du modèle final (ALS)
7. Sérialisation des artefacts dans `scripts/azure_function/artifacts/`

```bash
# Créer l'environnement
conda env create -f scripts/azure_function/environment.yml
conda activate oc_10_azfn

# Lancer le notebook
jupyter notebook notebook.ipynb
```

**Résultat** : 6 fichiers générés dans `scripts/azure_function/artifacts/`.

---

## ☁️ Déploiement sur Azure

### 1. Créer les ressources

```bash
# Connexion
az login

# Variables
LOCATION="francecentral"
RAND=$RANDOM
RG="rg-recsys-mvp-${RAND}"
STORAGE="strecsys${RAND}"
FUNCAPP="func-recsys-${RAND}"
CONTAINER="artifacts"

# Resource Group + Storage Account + Container
az group create --name "$RG" --location "$LOCATION"

az storage account create \
  --name "$STORAGE" \
  --resource-group "$RG" \
  --location "$LOCATION" \
  --sku Standard_LRS \
  --kind StorageV2

CONN_STR=$(az storage account show-connection-string \
  --name "$STORAGE" --resource-group "$RG" \
  --query connectionString -o tsv)

az storage container create \
  --name "$CONTAINER" \
  --connection-string "$CONN_STR" \
  --auth-mode key
```

### 2. Uploader les artefacts du modèle

```bash
for f in scripts/azure_function/artifacts/*; do
  az storage blob upload \
    --container-name "$CONTAINER" \
    --file "$f" \
    --name "$(basename $f)" \
    --connection-string "$CONN_STR" \
    --overwrite
done
```

### 3. Créer la Function App et déployer le code

```bash
az functionapp create \
  --resource-group "$RG" \
  --consumption-plan-location "$LOCATION" \
  --runtime python \
  --runtime-version 3.11 \
  --functions-version 4 \
  --name "$FUNCAPP" \
  --os-type Linux \
  --storage-account "$STORAGE"

az functionapp config appsettings set \
  --name "$FUNCAPP" \
  --resource-group "$RG" \
  --settings ARTIFACTS_CONTAINER="$CONTAINER"

cd scripts/azure_function
func azure functionapp publish "$FUNCAPP" --python
cd ../..
```

### 4. Tester l'endpoint

```bash
FN_URL="https://${FUNCAPP}.azurewebsites.net/api"

# Health check
curl "$FN_URL/health"

# Reco d'un user connu
curl "$FN_URL/recommend?user_id=0&top_k=5"

# Reco d'un user inconnu → fallback Popularity
curl "$FN_URL/recommend?user_id=999999&top_k=5"
```

---

## 🎨 Lancer l'application Streamlit

```bash
cd scripts/streamlit
pip install -r requirements.txt

# Pointer vers la Function Azure déployée
export RECSYS_API_URL="https://${FUNCAPP}.azurewebsites.net/api/recommend"

streamlit run app.py
```

Ouvre http://localhost:8501.

L'interface permet :
- Sélectionner un `user_id` connu ou en saisir un inconnu
- Voir les 5 articles recommandés
- Visualiser des indicateurs de qualité (similarité sémantique, catégories familières)

---

## 🧹 Nettoyage des ressources Azure

Une fois la démo terminée :

```bash
az group delete --name "$RG" --yes --no-wait
```

---

## 📊 Le modèle en chiffres

Évaluation sur les 322 897 utilisateurs réels :

| Modèle           |       HR@5 |   Latence | Verdict                  |
|------------------|-----------:|----------:|--------------------------|
| Random           |    0,002 % |     19 µs | Borne basse              |
| Popularity       |     3,42 % |     17 µs | Fallback cold-start      |
| Content-Based    |     0,68 % |    6,7 ms | Trop peu précis          |
| **Implicit ALS** | **8,67 %** | **18 µs** | **🏆 Retenu**            |
| Surprise SVD     |     0,06 % |    1,3 ms | Mal adapté à l'implicite |
| LightFM          |     3,43 % |    5,7 ms | Sous-performe ici        |

---

## 💰 Coûts

| Ressource                          | Coût mensuel                      |
|------------------------------------|-----------------------------------|
| Azure Functions (Consumption Plan) | 0 € (tier gratuit, < 1M req/mois) |
| Azure Blob Storage (~200 Mo)       | < 0,01 €                          |
| Application Insights               | 0 € (< 5 Go/mois)                 |
| **Total MVP**                      | **~0 €/mois**                     |

---

## 🛠️ Stack technique

| Couche     | Technologie                         |
|------------|-------------------------------------|
| API        | Azure Functions (Python 3.11)       |
| Stockage   | Azure Blob Storage                  |
| Monitoring | Application Insights                |
| UI         | Streamlit                           |
| ML         | Implicit ALS + scikit-learn + scipy |
| Données    | Pandas + NumPy                      |

---

## 🔐 Configuration CI/CD

Pour activer le déploiement automatique sur Azure via GitHub Actions, configure le secret `AZURE_CREDENTIALS` dans GitHub.

### 1. Créer un Service Principal Azure

```bash
# Récupèrer le subscription ID
SUBSCRIPTION_ID=$(az account show --query id -o tsv)
RG="rg-recsys-mvp-8777"   # à adapter au resource group

# Crée le Service Principal avec accès au resource group
az ad sp create-for-rbac \
  --name "github-actions-oc10" \
  --role contributor \
  --scopes /subscriptions/$SUBSCRIPTION_ID/resourceGroups/$RG \
  --sdk-auth
```

Cette commande affiche un JSON du type :

```json
{
  "clientId": "...",
  "clientSecret": "...",
  "subscriptionId": "...",
  "tenantId": "...",
  ...
}
```

### 2. Ajouter le JSON dans GitHub

1. Aller sur le repo : **Settings → Secrets and variables → Actions**
2. Cliquer sur **New repository secret**
3. Nom : `AZURE_CREDENTIALS`
4. Valeur : coller le JSON complet
5. Sauvegarder

### 3. Tester

Pousser un changement dans `scripts/azure_function/` et regarder l'onglet **Actions** sur GitHub. Le déploiement se lance automatiquement.
