"""Variables construites à partir de ce qu'un créateur contrôle avant de publier :
le titre, les tags, la description, la catégorie et l'heure de publication.

On n'utilise PAS les vues, likes ou commentaires comme variables d'entrée :
ce sont des résultats, pas des choix du créateur (sinon le modèle "triche").
"""
import re

import numpy as np
import pandas as pd

EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF☀-➿]")


def _caps_ratio(title: str) -> float:
    letters = [c for c in title if c.isalpha()]
    return sum(c.isupper() for c in letters) / len(letters) if letters else 0.0


def _n_tags(tags: str) -> int:
    if not isinstance(tags, str) or tags == "[none]":
        return 0
    return len([t for t in tags.split("|") if t.strip()])


def add_features(videos: pd.DataFrame) -> pd.DataFrame:
    v = videos.copy()
    title = v["title"].fillna("")
    desc = v["description"].fillna("")

    v["title_len"] = title.str.len()
    v["title_words"] = title.str.split().str.len()
    v["title_caps_ratio"] = title.map(_caps_ratio)
    v["title_has_question"] = title.str.contains(r"\?").astype(int)
    v["title_has_exclamation"] = title.str.contains("!").astype(int)
    v["title_has_number"] = title.str.contains(r"\d").astype(int)
    v["title_has_brackets"] = title.str.contains(r"[\(\[]").astype(int)
    v["title_has_emoji"] = title.map(lambda t: int(bool(EMOJI_RE.search(t))))
    v["title_has_official"] = title.str.contains(r"official", case=False).astype(int)

    v["n_tags"] = v["tags"].map(_n_tags)
    v["desc_len"] = desc.str.len()
    v["desc_n_links"] = desc.str.count(r"https?://")

    v["publish_hour"] = v["publish_time"].dt.hour  # heure UTC
    v["publish_weekday"] = v["publish_time"].dt.dayofweek  # 0 = lundi
    v["is_weekend"] = (v["publish_weekday"] >= 5).astype(int)
    return v


NUMERIC_FEATURES = [
    "title_len", "title_words", "title_caps_ratio", "title_has_question",
    "title_has_exclamation", "title_has_number", "title_has_brackets",
    "title_has_emoji", "title_has_official", "n_tags", "desc_len",
    "desc_n_links", "publish_hour", "publish_weekday", "is_weekend",
]
CATEGORICAL_FEATURES = ["category"]
