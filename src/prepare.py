"""Chargement et nettoyage du jeu de données YouTube Trending (US).

Une vidéo peut apparaître plusieurs jours de suite dans les tendances.
On garde une seule ligne par vidéo : son dernier jour en tendance
(statistiques les plus à jour), plus le nombre de jours passés en tendance.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_categories(path: Path = DATA_DIR / "US_category_id.json") -> dict[int, str]:
    with open(path, encoding="utf-8") as f:
        items = json.load(f)["items"]
    return {int(it["id"]): it["snippet"]["title"] for it in items}


def load_raw(path: Path = DATA_DIR / "USvideos.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    # trending_date est au format "17.14.11" = année.jour.mois
    df["trending_date"] = pd.to_datetime(df["trending_date"], format="%y.%d.%m")
    df["publish_time"] = pd.to_datetime(df["publish_time"], utc=True).dt.tz_localize(None)
    return df


def build_video_table(df: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par vidéo, sans les vidéos supprimées ou aux stats masquées."""
    df = df[~(df["comments_disabled"] | df["ratings_disabled"] | df["video_error_or_removed"])]
    df = df.sort_values("trending_date")

    days = df.groupby("video_id")["trending_date"].agg(
        first_trending="min", days_trending="nunique"
    )
    last = df.groupby("video_id").tail(1).set_index("video_id")
    videos = last.join(days)

    cats = load_categories()
    videos["category"] = videos["category_id"].map(cats).fillna("Autre")

    videos["days_to_trend"] = (
        videos["first_trending"].dt.normalize() - videos["publish_time"].dt.normalize()
    ).dt.days

    videos["engagement_rate"] = (videos["likes"] + videos["comment_count"]) / videos["views"]
    videos["like_ratio"] = videos["likes"] / (videos["likes"] + videos["dislikes"]).replace(0, np.nan)
    return videos.reset_index()


def load_videos() -> pd.DataFrame:
    return build_video_table(load_raw())


if __name__ == "__main__":
    v = load_videos()
    print(f"{len(v)} vidéos uniques, {v['channel_title'].nunique()} chaînes")
    print(v[["views", "engagement_rate", "days_trending", "days_to_trend"]].describe().round(4))
