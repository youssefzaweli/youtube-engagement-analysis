# Qu'est-ce qui rend une vidéo YouTube engageante ?

Analyse de **6 238 vidéos YouTube en tendance (États-Unis, 2017-2018)** pour comprendre quels choix faits *avant la publication* (titre, catégorie, description, heure) sont associés à un fort engagement, puis un modèle de Machine Learning qui prédit si une vidéo aura un engagement élevé.

Je suis élève ingénieur en Data Science et monteur vidéo freelance pour des créateurs YouTube. Ce projet relie mes deux activités : vérifier avec des données les intuitions qu'on a quand on monte et qu'on titre une vidéo.

> **Engagement** = (likes + commentaires) / vues. Médiane du jeu de données : **2,8 %**.

---

## Résultats clés

**1. La catégorie compte énormément.** Les tutoriels (*Howto & Style*, 4,3 %), la musique et l'éducation engagent environ **3 fois plus** que le sport, l'auto ou l'actualité (1,2 à 1,5 %).

![Engagement par catégorie](reports/figures/engagement_par_categorie.png)

**2. Les titres courts et expressifs engagent plus.**
- Titres de moins de 20 caractères : 4,0 % d'engagement médian, contre 1,8 % pour les titres de 80 à 99 caractères.
- Un `?`, un `!` ou un emoji dans le titre sont associés à un engagement plus élevé. Un chiffre ou le mot « Official » (clips officiels, bandes-annonces) à un engagement plus faible.

![Style du titre](reports/figures/style_du_titre.png)

**3. Les titres très en MAJUSCULES ont presque 2 fois plus d'engagement** (5,0 % contre 2,6 %).

![Majuscules](reports/figures/majuscules.png)

**4. Les vidéos publiées en fin de journée (16 h – 23 h UTC) engagent plus** que celles publiées le matin UTC.

⚠️ **Corrélation ≠ causalité.** Ces vidéos sont toutes déjà en tendance, et un style de titre est souvent lié à un type de chaîne (vlogueurs, gaming…). Ces résultats décrivent ce qui va *ensemble*, pas ce qui *cause* l'engagement. Pour le prouver, il faudrait un test A/B sur les titres.

---

## Le modèle

**Question :** avec uniquement ce que le créateur contrôle avant de publier, peut-on prédire si une vidéo sera dans le **quart supérieur** de l'engagement (≥ 4,59 %) ?

| Modèle | ROC AUC | PR AUC |
|---|---|---|
| Baseline (hasard) | 0,500 | 0,276 |
| Régression logistique | 0,757 | 0,492 |
| **Gradient Boosting** | **0,771** | **0,540** |

Choix méthodologiques :
- **Pas de fuite de données :** les vues, likes et commentaires ne sont **jamais** utilisés comme variables d'entrée, puisque ce sont des résultats.
- **Découpage train/test par chaîne** (`GroupShuffleSplit`) : le modèle est testé sur des chaînes qu'il n'a jamais vues. Sinon, il pourrait reconnaître la chaîne au lieu d'apprendre ce qui fonctionne.
- **Une ligne par vidéo :** une vidéo reste souvent plusieurs jours en tendance. On garde sa dernière apparition pour ne pas la compter plusieurs fois.
- **Interprétation** par *permutation importance* sur le jeu de test.

![Importance des variables](reports/figures/importance_variables.png)

---

## Structure

```
├── data/                 # données (non versionnées, voir ci-dessous)
├── reports/
│   ├── figures/          # graphiques générés
│   ├── metrics.json      # scores des modèles
│   └── feature_importance.csv
└── src/
    ├── prepare.py        # chargement, nettoyage, une ligne par vidéo
    ├── features.py       # variables tirées du titre, de la description, de l'heure
    ├── train.py          # modèles + évaluation + importance des variables
    └── figures.py        # graphiques du README
```

## Lancer le projet

```bash
pip install -r requirements.txt
# 1. Télécharger les données (voir data/README.md), puis :
python src/prepare.py     # aperçu des données nettoyées
python src/train.py       # entraîne et évalue les modèles
python src/figures.py     # régénère les graphiques
```

## Données

[Trending YouTube Video Statistics](https://www.kaggle.com/datasets/datasnaek/youtube-new) (Mitchell J., Kaggle, licence CC0) : fichiers `USvideos.csv` et `US_category_id.json`.

## Pistes d'amélioration

- Analyser le **texte des titres** (TF-IDF, embeddings) au lieu de simples indicateurs.
- Ajouter des données plus récentes via l'**API YouTube Data v3**.
- Analyser les **miniatures** (couleurs, visages, texte) avec un modèle de vision.
- Déployer le modèle derrière une **API FastAPI** avec suivi MLflow (MLOps).

---

**Youssef Zawali** · Élève ingénieur en Data Science @ ESPRIT · [LinkedIn](https://www.linkedin.com/in/youssef-zawali-1a5136299/) · [Portfolio vidéo](https://youssef-zawali-portfolio.vercel.app/)

*Projet réalisé avec l'aide d'un assistant IA pour le code ; analyse, choix et interprétation relus et compris par moi.*
