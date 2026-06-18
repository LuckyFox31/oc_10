# Architecture actuelle (MVP)

## Description fonctionnelle

L'application répond à une user story unique :

> **« En tant qu'utilisateur, je reçois une sélection de cinq articles. »**

L'utilisateur ouvre l'application, choisit son `user_id`, et reçoit instantanément cinq articles recommandés.

---

## Le système de recommandation

### Données utilisées
- **2,9 millions de clics** entre 322 897 utilisateurs et 364 047 articles
- **Embeddings de contenu** déjà fournis (250 dimensions, réduits à 40 par PCA)
- **Pas de notes explicites** : on déduit l'intérêt à partir des clics

### Pondération des clics
On calcule un score d'intérêt par interaction utilisateur/article :

```
score = (1 / taille_session moyenne) × nombre_de_lectures
```

Plus la session est courte, plus le clic compte. Plus l'article est relu, plus son score augmente. Le score est ensuite normalisé entre 0 et 1.

### Modèle retenu : **Implicit ALS**
On a comparé six approches :

| Modèle           |       HR@5 | Verdict                  |
|------------------|-----------:|--------------------------|
| Random           |    0,002 % | Borne basse              |
| Popularity       |     3,42 % | Fallback cold-start      |
| Content-Based    |     0,68 % | Trop peu précis          |
| **Implicit ALS** | **8,67 %** | **🏆 Retenu**            |
| Surprise SVD     |     0,06 % | Mal adapté à l'implicite |
| LightFM          |     3,43 % | Sous-performe ici        |

ALS est **2,5× meilleur** que Popularity et **5 600× meilleur** que le hasard.

### Stratégie
- **Si l'utilisateur est connu** → recommandation via ALS
- **Si l'utilisateur est nouveau** → fallback sur les articles les plus populaires

---

## Architecture technique

![Architecture MVP](schema_mvp.png)

### Composants
1. **Application Streamlit (local)** : interface de démo. L'utilisateur choisit un `user_id` et voit les recommandations.
2. **Azure Functions Python** : reçoit la requête HTTP, charge le modèle, calcule le top-5, renvoie un JSON.
3. **Azure Blob Storage** : stocke les artefacts du modèle entraîné (6 fichiers, ~190 Mo).
4. **Application Insights** : monitoring de la latence et des erreurs.
5. **Serveur ML (offline)** : entraîne le modèle manuellement et envoie les artefacts vers le Blob.

### Comment ça marche
1. L'utilisateur ouvre Streamlit et choisit un `user_id`.
2. Streamlit appelle `GET /api/recommend?user_id=X` sur l'Azure Function.
3. Au premier appel, la Function charge les 6 fichiers du modèle depuis Blob Storage (via Blob Input Binding).
4. La Function calcule le top-5 :
   - Utilisateur connu → ALS
   - Inconnu → Popularity
5. Elle renvoie un JSON avec les 5 articles.
6. Streamlit affiche les recommandations et des indicateurs qualité.

### Choix techniques
- **Solution serverless (Azure Functions)** : pas d'infra à gérer, paiement à la requête, gratuit en tier free.
- **Blob Input Binding** : Azure charge automatiquement les fichiers, pas besoin de SDK manuel.
- **Modèle en `.npy`** : on a pas besoin de la librairie `implicit` côté serving, juste de `numpy` et `scipy` → package léger.

---

## Limites du MVP

| Limite                                        | Impact                                                    |
|-----------------------------------------------|-----------------------------------------------------------|
| Modèle figé                                   | Pas de re-training auto, les recos vieillissent           |
| Nouveaux articles invisibles                  | Aucun moyen de les exposer avant le prochain entraînement |
| Nouveaux utilisateurs → Popularity uniquement | Pas de personnalisation immédiate                         |
| Pas de versioning du modèle                   | Pas de rollback possible si une release est mauvaise      |
| Pas d'A/B testing                             | Impossible de comparer des variantes en production        |

Ces limites justifient le passage à l'**architecture cible** (cf. document `architecture-cible.md`).
