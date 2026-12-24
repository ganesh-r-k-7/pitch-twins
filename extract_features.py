"""Build the features, evaluate every method and write the caches."""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.manifold import TSNE, trustworthiness

from pitchtwins import config, evaluate, similarity
from pitchtwins.features import (count_grids, hog_features, image_features,
                                 stats_table, zscore)

SEED = 42


def split_appearances(appearances):
    """Each player's matches, sorted by date, go alternately to half A and half B."""
    ordered = appearances.sort_values(["player_id", "match_date", "match_id"])
    half = ordered.groupby("player_id").cumcount() % 2
    return ordered[half == 0], ordered[half == 1]


def half_events(events, part):
    """The events of one half; join on match AND player, as team mates can differ."""
    keys = ["match_id", "player_id"]
    wanted = pd.MultiIndex.from_frame(part[keys])
    return events[pd.MultiIndex.from_frame(events[keys]).isin(wanted)]


def features_of(counts, stats):
    return {"image": image_features(counts), "touches": image_features(counts, channels=(0,)),
            "hog": hog_features(counts), "stats": np.asarray(stats, float)}


def similarities(query, target, scale_q, scale_t, split=False):
    """All methods as query x target matrices. A scale is (mean, std) for the stats."""
    zq, zt = zscore(query["stats"], *scale_q), zscore(target["stats"], *scale_t)
    sims = {m: similarity.cosine_sim(query[m], target[m]) for m in ("image", "touches", "hog")}
    sims["stats"] = similarity.neg_euclidean(zq, zt)
    sims["stats_cosine"] = similarity.cosine_sim(zq, zt)
    # in split-half the diagonal is the answer, so it is not excluded there
    sims["hybrid"] = similarity.hybrid(sims["image"], sims["stats"], 0.5, exclude_self=not split)
    return sims


def scale(stats):
    return np.mean(stats, axis=0), np.std(stats, axis=0)


def evaluate_all(full, a, b, groups):
    season = scale(full["stats"])
    same = similarities(full, full, season, season)
    halves = similarities(a, b, season, season, split=True)
    table = {}
    for m in same:
        top1, top10 = evaluate.split_half(halves[m])
        table[m] = {"position_agreement": evaluate.position_agreement(same[m], groups),
                    "top1": top1, "top10": top10}
    return table, same


def make_map(features):
    """2D projections of the image features; keep the more trustworthy one."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # UMAP warns that a seed disables threading
        import umap
        projections = {
            "umap": umap.UMAP(metric="cosine", random_state=SEED).fit_transform(features),
            "tsne": TSNE(metric="cosine", init="random", random_state=SEED,
                         perplexity=min(30, (len(features) - 1) / 3)).fit_transform(features),
        }
    k = min(10, (len(features) - 1) // 2)
    trust = {name: float(trustworthiness(features, xy, n_neighbors=k, metric="cosine"))
             for name, xy in projections.items()}
    best = max(trust, key=trust.get)
    return projections[best], best, trust


def main():
    inputs = (config.EVENTS_PATH, config.APPEARANCES_PATH, config.METADATA_PATH)
    if not all(p.is_file() for p in inputs):
        sys.exit("Tables are missing. Run: python prepare_dataset.py")
    events = pd.read_parquet(config.EVENTS_PATH)
    appearances = pd.read_parquet(config.APPEARANCES_PATH)
    meta = pd.read_csv(config.METADATA_PATH)
    ids = meta["player_id"].to_numpy()
    events = events[events["player_id"].isin(ids)]
    appearances = appearances[appearances["player_id"].isin(ids)]

    counts = count_grids(events, ids)
    stats = stats_table(events, appearances, ids)
    full = features_of(counts, stats)

    halves, half_data = [], {}
    for label, part in zip("ab", split_appearances(appearances)):
        part_events = half_events(events, part)
        part_counts = count_grids(part_events, ids)
        part_stats = stats_table(part_events, part, ids)
        halves.append(features_of(part_counts, part_stats))
        half_data[f"counts_{label}"] = part_counts
        half_data[f"stats_{label}"] = part_stats.to_numpy()
        half_data[f"minutes_{label}"] = part.groupby("player_id")["minutes"].sum() \
            .reindex(ids, fill_value=0).to_numpy()
    a, b = halves
    if not np.array_equal(half_data["counts_a"] + half_data["counts_b"], counts):
        raise RuntimeError("Half A + half B does not add up to the season.")

    out = config.OUTPUT_DIR
    (out / "results").mkdir(parents=True, exist_ok=True)
    item_ids = meta["item_id"].to_numpy(str)
    np.savez_compressed(out / "features.npz", item_ids=item_ids, counts=counts,
                        image=full["image"], touches=full["touches"], hog=full["hog"])
    np.savez_compressed(out / "split_half.npz", item_ids=item_ids,
                        stat_names=np.array(stats.columns, dtype=str), **half_data)
    np.save(out / "embeddings.npy", full["image"])
    pd.concat([meta[["item_id", "name", "team", "group"]], stats.reset_index(drop=True)], axis=1) \
        .to_csv(out / "stats.csv", index=False)
    map_xy, map_name, trust = make_map(full["image"])
    np.save(out / "map_xy.npy", map_xy)

    groups = meta["group"].to_numpy()
    table, same = evaluate_all(full, a, b, groups)
    overlap = evaluate.overlap_at_k(same["image"], same["stats"])

    # the two choices that could move the numbers, measured both ways
    with_pens = image_features(count_grids(events, ids, penalties=True))
    per_half = similarities(a, b, scale(a["stats"]), scale(b["stats"]), split=True)
    variants = {
        "image_with_penalties": {
            "position_agreement": evaluate.position_agreement(
                similarity.cosine_sim(with_pens, with_pens), groups),
        },
        "stats_zscore_per_half": dict(zip(("top1", "top10"), evaluate.split_half(per_half["stats"]))),
        "hybrid_zscore_per_half": dict(zip(("top1", "top10"),
                                           evaluate.split_half(per_half["hybrid"]))),
    }
    pen_halves = [image_features(count_grids(half_events(events, part), ids, penalties=True))
                  for part in split_appearances(appearances)]
    variants["image_with_penalties"].update(zip(
        ("top1", "top10"), evaluate.split_half(similarity.cosine_sim(*pen_halves))))

    chance_top1, chance_top10 = evaluate.chance_split_half(len(ids))
    result = {
        "players": len(ids),
        "methods": table,
        "chance": {"position_agreement": evaluate.chance_position(groups),
                   "top1": chance_top1, "top10": chance_top10},
        "overlap_at_10_image_vs_stats": {"mean": float(overlap.mean()),
                                         "players_with_none": int((overlap == 0).sum())},
        "variants": variants,
        "map": {"used": map_name, "trustworthiness": trust},
    }
    (out / "results" / "evaluation.json").write_text(json.dumps(result, indent=2))

    print(f"{'method':14}{'pos@10':>8}{'top1':>8}{'top10':>8}")
    for name, row in {**table, "chance": result["chance"]}.items():
        print(f"{name:14}" + "".join(f"{100 * row[c]:7.1f}%" for c in
                                     ("position_agreement", "top1", "top10")))
    print(f"overlap@10 image vs stats: {100 * overlap.mean():.1f}%, "
          f"{(overlap == 0).sum()} players share none")
    for name, row in variants.items():
        print(name, {k: f"{100 * v:.1f}%" for k, v in row.items()})
    print("map trustworthiness", {k: round(v, 3) for k, v in trust.items()}, "-> using", map_name)

    from pitchtwins import render  # last, so the caches exist even if drawing fails
    render.save_thumbnails(meta, counts)


if __name__ == "__main__":
    main()
