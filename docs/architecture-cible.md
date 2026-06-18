# Architecture cible

## Pourquoi changer ?

Le MVP fonctionne, mais il a 6 limites bloquantes pour la production. La cible doit répondre à **4 exigences clés** :

1. **Intégrer en continu les nouveaux utilisateurs** sans attendre des semaines
2. **Exposer les nouveaux articles** dès leur publication
3. **Tenir la charge** quand on passera de 322k à plusieurs millions d'utilisateurs
4. **Garder les coûts maîtrisés** (moins de 100 €/mois pour 100k users actifs)

---

## Schéma de l'architecture cible

![Architecture cible](schema_cible.png)

L'architecture se découpe en **4 couches** :

- 🟢 **Ingestion temps réel** : capture les clics et les publications d'articles
- 🟡 **Entraînement batch quotidien** : recalcule le modèle chaque nuit
- 🔵 **Serving temps réel** : renvoie les recommandations en moins de 50 ms
- 🔴 **Observabilité** : monitoring technique et business

---

## Comment ça marche

### Couche 1 : Ingestion temps réel

**Deux flux en parallèle** :

- **Les clics utilisateurs** partent dans Event Hub, puis sont stockés dans le Data Lake (Parquet).
- **Quand un journaliste publie un article**, un webhook déclenche une Azure Function qui calcule l'embedding de l'article et l'ajoute au fichier `embeddings_pca.npy`.

### Couche 2 : Entraînement batch (toutes les nuits)

Chaque nuit à minuit, Azure Data Factory déclenche un cluster Databricks éphémère :

1. Lit les clics du jour depuis le Data Lake
2. Recalcule la pondération métier
3. Réentraîne le modèle ALS
4. Calcule le top-50 articles par utilisateur
5. Met en cache les top-50 articles par utilisateur dans CosmosDB
6. Log la version du modèle dans MLflow
7. Détruit le cluster

### Couche 3 : Serving temps réel

Quand un utilisateur ouvre l'application :

1. L'Azure Function fait une requête CosmosDB pour récupérer ses top-50 ALS pré-calculés
2. Elle prend les 4 premiers et y ajoute 1 article via Content-Based calculé à la volée (mix 4+1)
3. Elle filtre les articles déjà vus
4. Elle renvoie le top-5 en JSON

### Couche 4 : Observabilité

- **Application Insights** : latence + erreurs côté serving
- **Azure Monitor** : santé des jobs Databricks
- **MLflow Registry** : versions du modèle (audit + rollback)
- **Power BI** : tableau de bord business (CTR, coverage, HR@5 en prod)

---

## Le mix 4 ALS + 1 Content-Based

C'est le **coeur de la stratégie** pour gérer les nouveautés.

| Source                      | Quoi                                   | Mise à jour                |
|-----------------------------|----------------------------------------|----------------------------|
| **4 articles ALS**          | Recos collaboratives pré-calculées     | 1× par nuit                |
| **1 article Content-Based** | Article frais et thématiquement proche | À la volée, à chaque appel |

### Pourquoi 4+1 et pas 5+0 ?
- ALS est figé pendant 24h : les nouveaux articles ne peuvent pas y entrer
- Le Content-Based réagit immédiatement (dès que l'embedding existe)
- Le mix 4+1 garantit qu'un article publié à 14h peut être recommandé à 14h05

---

## Réponse aux exigences

| Exigence                    | Solution                                                                                |
|-----------------------------|-----------------------------------------------------------------------------------------|
| **Nouveaux utilisateurs**   | Stratégie 3 niveaux : Popularity (0 clic) → Content-Based (1-4 clics) → ALS (≥ 5 clics) |
| **Nouveaux articles**       | Vectorisation à la publication + 1 reco Content-Based par appel                         |
| **Performance à l'échelle** | Pré-calcul des top-50 dans CosmosDB                                                     |
| **Coûts maîtrisés**         | Databricks éphémère + serverless + tier gratuit Functions                               |

---

## Coûts estimés (pour 100 000 utilisateurs actifs / jour)

| Ressource                                 |       Coût mensuel |
|-------------------------------------------|-------------------:|
| Event Hub                                 |              ~10 € |
| Data Lake Gen2                            |               ~2 € |
| Databricks (cluster éphémère 30 min/jour) |              ~50 € |
| CosmosDB serverless                       |              ~15 € |
| Azure Functions                           | 0 € (tier gratuit) |
| Blob Storage                              |              < 1 € |
| Application Insights + Power BI           |              ~10 € |
| **Total**                                 |     **~90 €/mois** |

---

## Risques principaux

| Risque                                | Mitigation                                            |
|---------------------------------------|-------------------------------------------------------|
| Coût Databricks qui explose           | Auto-scaling + destruction du cluster + alerte budget |
| Dérive du modèle                      | Re-training quotidien + monitoring HR@5 prod          |
| RGPD sur les données comportementales | Anonymisation + droit à l'oubli                       |
| Bug dans le job batch                 | Rollback automatique via MLflow Registry              |

