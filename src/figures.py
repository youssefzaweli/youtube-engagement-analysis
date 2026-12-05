"""Génère les graphiques du README dans reports/figures/."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import load_videos  # noqa: E402
from features import add_features  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.titlecolor": TEXT,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
})


def pct(x, _=None):
    return f"{x:.1%}"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def by_category(v):
    d = (v.groupby("category").agg(n=("video_id", "size"), eng=("engagement_rate", "median"))
         .query("n >= 50").sort_values("eng"))
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(d.index, d["eng"], color=BLUE, height=0.6)
    for y, val in enumerate(d["eng"]):
        ax.text(val + 0.0007, y, pct(val), va="center", fontsize=9, color=TEXT_2)
    ax.xaxis.set_major_formatter(pct)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Taux d'engagement médian par catégorie")
    ax.set_xlabel("(likes + commentaires) / vues   ·   catégories avec ≥ 50 vidéos")
    save(fig, "engagement_par_categorie.png")


def title_signals(v):
    signals = {
        "Point d'interrogation": "title_has_question",
        "Point d'exclamation": "title_has_exclamation",
        "Emoji": "title_has_emoji",
        "Parenthèses / crochets": "title_has_brackets",
        "Chiffre": "title_has_number",
        "Mot « Official »": "title_has_official",
    }
    rows = [(f"{label} (n={int(v[c].sum())})", v.loc[v[c] == 1, "engagement_rate"].median(),
             v.loc[v[c] == 0, "engagement_rate"].median()) for label, c in signals.items()]
    d = pd.DataFrame(rows, columns=["signal", "avec", "sans"]).set_index("signal")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    y = range(len(d))
    ax.barh([i + 0.18 for i in y], d["avec"], height=0.34, color=BLUE, label="Titre avec")
    ax.barh([i - 0.18 for i in y], d["sans"], height=0.34, color=ORANGE, label="Titre sans")
    ax.set_yticks(list(y), d.index)
    ax.xaxis.set_major_formatter(pct)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2)
    ax.set_title("Engagement médian selon le style du titre")
    ax.set_xlabel("(likes + commentaires) / vues   ·   n = vidéos avec ce signal")
    save(fig, "style_du_titre.png")


def caps(v):
    bins = pd.cut(v["title_caps_ratio"], [-0.01, 0.2, 0.5, 0.8, 1.0],
                  labels=["0–20 %", "20–50 %", "50–80 %", "80–100 %"])
    d = v.groupby(bins, observed=True)["engagement_rate"].agg(["median", "size"])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(d.index.astype(str), d["median"], color=BLUE, width=0.55)
    for x, (val, n) in enumerate(zip(d["median"], d["size"])):
        ax.text(x, val + 0.001, f"{pct(val)}\n({n} vidéos)", ha="center", fontsize=9, color=TEXT_2)
    ax.yaxis.set_major_formatter(pct)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_ylim(0, d["median"].max() * 1.3)
    ax.set_title("Les titres très en MAJUSCULES ont un engagement plus élevé")
    ax.set_xlabel("Part de lettres majuscules dans le titre")
    save(fig, "majuscules.png")


def importance():
    imp = pd.read_csv(ROOT / "reports" / "feature_importance.csv", index_col=0)["auc_drop"]
    labels = {
        "category": "Catégorie", "title_len": "Longueur du titre",
        "desc_n_links": "Liens dans la description", "title_caps_ratio": "Majuscules dans le titre",
        "publish_hour": "Heure de publication", "desc_len": "Longueur de la description",
        "n_tags": "Nombre de tags", "title_has_official": "« Official » dans le titre",
    }
    d = imp[imp.index.isin(labels)].rename(index=labels).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(d.index, d.values, color=BLUE, height=0.6)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Ce que le modèle utilise le plus")
    ax.set_xlabel("Baisse de ROC AUC quand la variable est mélangée (permutation importance)")
    save(fig, "importance_variables.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    videos = add_features(load_videos())
    by_category(videos)
    title_signals(videos)
    caps(videos)
    importance()
    print("Graphiques enregistrés dans", FIG)
