# Données

Les fichiers de données ne sont pas inclus dans le dépôt (60 Mo).

Placez dans ce dossier :
- `USvideos.csv`
- `US_category_id.json`

**Option 1 – Kaggle** (compte gratuit) :
https://www.kaggle.com/datasets/datasnaek/youtube-new

```bash
kaggle datasets download -d datasnaek/youtube-new -f USvideos.csv -p data/
kaggle datasets download -d datasnaek/youtube-new -f US_category_id.json -p data/
```

**Option 2 – miroir GitHub :**

```bash
git clone --depth 1 https://github.com/zeke/youtube_data_analysis.git /tmp/yt
cp /tmp/yt/data/USvideos.csv /tmp/yt/data/US_category_id.json data/
```

Source : Mitchell J., *Trending YouTube Video Statistics*, Kaggle (licence CC0).
