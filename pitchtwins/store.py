"""Read the cached files; the apps go through this and compute nothing heavy."""
import unicodedata
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config, similarity
from .features import percentiles, zscore

RUN_FIRST = "Run these first:\n  python prepare_dataset.py\n  python extract_features.py"


def fold(text):
    """Lower case without accents, for name search."""
    text = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in text if not unicodedata.combining(c)).casefold().strip()


@dataclass
class Store:
    meta: pd.DataFrame       # one row per item, row number = item index
    counts: np.ndarray       # (n, 3, ny, nx) raw counts
    stats: pd.DataFrame      # raw per-90 values, stat columns only
    stats_z: np.ndarray
    stats_pct: pd.DataFrame  # percentiles 0-100, same columns as stats
    sims: dict               # image, touches, stats, hog -> (n, n)
    map_xy: np.ndarray       # (n, 2)

    def sim(self, method, w=0.5):
        if method == "hybrid":
            return similarity.hybrid(self.sims["image"], self.sims["stats"], w)
        return self.sims[method]

    def twins(self, idx, method="image", k=8, w=0.5):
        row = self.sim(method, w)[idx]
        best = similarity.top_k(row, k, exclude=idx)
        out = self.meta.iloc[best][["name", "team", "group"]].reset_index(drop=True)
        out.insert(0, "idx", best)
        out["score"] = row[best]
        return out

    def labels(self):
        """Unique display label per item."""
        return [f"{n} ({t})" for n, t in zip(self.meta["name"], self.meta["team"])]

    def find(self, name):
        """Item index from an item_id, "Name (Team)", a name, or a unique part of a name."""
        query, labels = fold(name), self.labels()
        names = [fold(n) for n in self.meta["name"]]
        full = [fold(n) for n in self.meta["full_name"]]
        for keys in (list(map(fold, self.meta["item_id"])), list(map(fold, labels))):
            if query in keys:
                return keys.index(query)
        hits = [i for i in range(len(names)) if query in (names[i], full[i])]
        # display names before full names: many full names hold a second surname
        # and whole words before parts: "Bale" is Gareth Bale, not Balenziaga
        for keys in (names, full):
            if not hits and query:
                hits = ([i for i, key in enumerate(keys) if f" {query} " in f" {key} "]
                        or [i for i, key in enumerate(keys) if query in key])
        if len(hits) == 1:
            return hits[0]
        if not hits:
            raise ValueError(f"No player matches {name!r}.")
        choices = "\n".join(f"  {labels[i]}  [{self.meta['item_id'].iat[i]}]" for i in hits)
        raise ValueError(f"{name!r} is ambiguous, choose one of:\n{choices}")


def load_store():
    paths = [config.METADATA_PATH] + [config.OUTPUT_DIR / f for f in
                                      ("features.npz", "stats.csv", "map_xy.npy")]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Cache is missing: {', '.join(missing)}\n{RUN_FIRST}")
    meta = pd.read_csv(config.METADATA_PATH)
    data = np.load(config.OUTPUT_DIR / "features.npz")
    table = pd.read_csv(config.OUTPUT_DIR / "stats.csv")
    ids = list(meta["item_id"])
    if list(data["item_ids"]) != ids or list(table["item_id"]) != ids:
        raise ValueError(f"The cache does not match metadata.csv.\n{RUN_FIRST}")
    stats = table.drop(columns=["item_id", "name", "team", "group"])
    z = zscore(stats)
    sims = {m: similarity.cosine_sim(data[m], data[m]) for m in ("image", "touches", "hog")}
    sims["stats"] = similarity.neg_euclidean(z, z)
    return Store(meta, data["counts"], stats, z, percentiles(stats), sims,
                 np.load(config.OUTPUT_DIR / "map_xy.npy"))
