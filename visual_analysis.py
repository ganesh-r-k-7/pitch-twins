"""Run the seven experiments, save their results and draw the figures.

    python visual_analysis.py

Reads only the caches of prepare_dataset.py and extract_features.py.
"""
import json
import time
from itertools import combinations

import numpy as np
import pandas as pd

from extract_features import (features_of, half_events, scale, similarities,
                              split_appearances)
from pitchtwins import config, evaluate, render, similarity
from pitchtwins import experiments as ex
from pitchtwins.features import CHANNELS, count_grids, image_features, zscore
from pitchtwins.store import load_store

render.apply_theme()  # before any figure is made
from matplotlib.figure import Figure  # noqa: E402

FIGURES = config.HOME / "assets" / "figures"  # follows PITCHTWINS_HOME, so a test run cannot overwrite real figures
RESULTS = config.OUTPUT_DIR / "results"
LABELS = {
    "image": "Image, 3 channels", "touches": "Image, touches only", "stats": "Statistics (Euclidean)",
    "stats_cosine": "Statistics (cosine)", "hybrid": "Hybrid: 3-ch. image + stats",
    "hybrid_touches": "Hybrid: touches + stats", "hog": "HOG of heatmap",
}
STAT_NAMES = {
    "np_shots": "non-penalty shots", "np_xg": "non-penalty xG", "pass_completion": "pass completion",
}
MUTED, TEXT = config.THEME["muted"], config.THEME["text"]
GREY, HIGHLIGHT, SECOND = "#7f8c99", "#f2f5f8", "#56B4E9"
TITLES = {"position_agreement": "Same position group\namong 10 nearest",
          "top1": "Own other half\nranked first", "top10": "Own other half\nin top 10"}


def pct(x):
    return f"{100 * x:.1f}%"


def stat_name(column):
    return STAT_NAMES.get(column, column.replace("_", " "))


# ---------- shared data ----------

def load_data():
    store = load_store()
    halves = np.load(config.OUTPUT_DIR / "split_half.npz")
    cache = np.load(config.OUTPUT_DIR / "features.npz")
    d = {"store": store, "meta": store.meta, "counts": store.counts,
         "groups": store.meta["group"].to_numpy(),
         "a": halves["counts_a"], "b": halves["counts_b"],
         "full": {k: cache[k] for k in ("image", "touches", "hog")} | {"stats": store.stats.to_numpy()}}
    d["half_a"] = features_of(d["a"], halves["stats_a"])
    d["half_b"] = features_of(d["b"], halves["stats_b"])
    season = scale(d["full"]["stats"])
    d["same"] = similarities(d["full"], d["full"], season, season)
    d["split"] = similarities(d["half_a"], d["half_b"], season, season, split=True)
    d["same"]["hybrid_touches"] = similarity.hybrid(d["same"]["touches"], d["same"]["stats"])
    d["split"]["hybrid_touches"] = similarity.hybrid(d["split"]["touches"], d["split"]["stats"],
                                                     exclude_self=False)
    d["out"] = {m: ex.outcomes(d["same"][m], d["split"][m], d["groups"]) for m in d["same"]}
    return d


def check_against_extraction(d):
    """Stop if these matrices do not reproduce the numbers of extract_features.py."""
    saved = json.loads((RESULTS / "evaluation.json").read_text())["methods"]
    for method, row in saved.items():
        for metric, value in ex.summarise(d["out"][method]).items():
            if abs(value - row[metric]) > 1e-9:
                raise RuntimeError(f"{method} {metric}: {value} != {row[metric]}; "
                                   "rerun extract_features.py")


def test_images(d, counts, a, b, **kwargs):
    """Both tests for one way of building image features."""
    full, fa, fb = (image_features(c, **kwargs) for c in (counts, a, b))
    return ex.outcomes(similarity.cosine_sim(full, full), similarity.cosine_sim(fa, fb), d["groups"])


# ---------- the experiments ----------

def exp1_methods(d):
    methods = {m: ex.summarise(o) for m, o in d["out"].items()}
    n = len(d["groups"])
    top1, top10 = evaluate.chance_split_half(n)
    chance = {"position_agreement": evaluate.chance_position(d["groups"]), "top1": top1, "top10": top10}

    pairs = [("touches", "image"), ("touches", "stats"), ("image", "stats"), ("hybrid", "stats"),
             ("hybrid", "image"), ("hybrid_touches", "hybrid"), ("hybrid_touches", "touches")]
    boot = {f"{x}_minus_{y}": {m: ex.bootstrap_diff(d["out"][x][i], d["out"][y][i])
                              for i, m in enumerate(ex.METRICS)} for x, y in pairs}

    sweep = []
    for base in ("image", "touches"):
        for w in np.linspace(0, 1, 21):
            same = similarity.hybrid(d["same"][base], d["same"]["stats"], w)
            split = similarity.hybrid(d["split"][base], d["split"]["stats"], w, exclude_self=False)
            sweep.append({"image_part": base, "image_weight": round(float(w), 2),
                          **ex.summarise(ex.outcomes(same, split, d["groups"]))})

    held_out = {}
    for base in ("image", "touches"):
        table = np.array([ex.outcomes(
            similarity.hybrid(d["same"][base], d["same"]["stats"], w),
            similarity.hybrid(d["split"][base], d["split"]["stats"], w, exclude_self=False),
            d["groups"]) for w in np.linspace(0, 1, 21)])  # (weights, metrics, players)
        rng = np.random.default_rng(0)
        picks, scores = [], []
        for _ in range(200):
            choose, score = np.array_split(rng.permutation(n), 2)
            best = int(table[:, 1, choose].mean(axis=1).argmax())
            picks.append(best / 20)
            scores.append([table[best, 1, score].mean(), table[-1, 1, score].mean(),
                           table[0, 1, score].mean()])
        tuned, image_only, stats_only = np.mean(scores, axis=0)
        held_out[base] = {"median_weight": float(np.median(picks)), "tuned_top1": float(tuned),
                          "image_only_top1": float(image_only), "stats_only_top1": float(stats_only),
                          "share_of_splits_beating_both": float(np.mean(
                              [a > max(b, c) for a, b, c in scores]))}

    teams = d["meta"]["team"]
    team, seen_within = {}, {}
    for m, sim in d["same"].items():
        seen, chance_any = ex.same_team_share(sim, teams, d["groups"])
        seen_g, chance_g = ex.same_team_share(sim, teams, d["groups"], within_group=True)
        seen_within[m] = seen_g
        team[m] = {"same_team": float(seen.mean()), "chance": float(chance_any.mean()),
                   "same_team_within_group": float(seen_g.mean()),
                   "chance_within_group": float(chance_g.mean())}
    team_boot = {f"stats_minus_{m}_within_group": ex.bootstrap_diff(seen_within["stats"], seen_within[m])
                 for m in ("touches", "image")}

    overlap = {f"{x}_vs_{y}": float(evaluate.overlap_at_k(d["same"][x], d["same"][y]).mean())
               for x, y in combinations(("image", "touches", "stats", "hog"), 2)}
    return {"players": n, "methods": methods, "chance": chance, "bootstrap": boot,
            "bootstrap_note": "95% intervals resample players only (paired, gallery fixed); "
                              "they do not cover the choice of season or split.",
            "weight_sweep": sweep, "weight_chosen_on_other_players": held_out, "team_effect": team, "team_effect_bootstrap": team_boot, "mean_overlap_at_10": overlap}


def exp2_channels(d):
    ablation = []
    for k in (1, 2, 3):
        for combo in combinations(range(3), k):
            row = ex.summarise(test_images(d, d["counts"], d["a"], d["b"], channels=combo))
            ablation.append({"channels": " + ".join(CHANNELS[c] for c in combo), **row})

    groups = d["groups"]
    shots = d["counts"][:, 2].sum(axis=(1, 2))
    half_shots = [h[:, 2].sum(axis=(1, 2)) for h in (d["a"], d["b"])]
    one = {name: test_images(d, d["counts"], d["a"], d["b"], channels=(c,))
           for c, name in enumerate(CHANNELS)}

    # how stable is one player's map between their two halves?
    stability = {}
    for c, name in enumerate(CHANNELS):
        fa, fb = (image_features(h, channels=(c,)) for h in (d["a"], d["b"]))
        sim = similarity.cosine_sim(fa, fb)
        own = np.diag(sim)
        other = (sim.sum(axis=1) - own) / (len(own) - 1)
        stability[name] = {"own": own, "margin": own - other, "rank": ex.own_rank(sim)}

    quartile = np.argsort(np.argsort(shots, kind="stable")) * 4 // len(shots)
    by_quartile = []
    for q in range(4):
        keep = quartile == q
        by_quartile.append({
            "quartile": q + 1, "players": int(keep.sum()),
            "shots_min": int(shots[keep].min()), "shots_max": int(shots[keep].max()),
            "own_halves_similarity": float(stability["shots"]["own"][keep].mean()),
            "margin_over_others": float(stability["shots"]["margin"][keep].mean()),
            "shots_top10": float(one["shots"][2][keep].mean()),
            "touches_top10": float(one["touches"][2][keep].mean()),
            "shots_position": float(one["shots"][0][keep].mean()),
        })

    high = shots > np.median(shots)
    within = np.zeros(len(shots), bool)
    for g in config.GROUPS:
        within[groups == g] = shots[groups == g] > np.median(shots[groups == g])
    split_players = {}
    for label, mask in (("all_players", high), ("within_position_group", within)):
        split_players[label] = {side: ex.summarise(one["shots"][:, m])
                                for side, m in (("high_shot", mask), ("low_shot", ~mask))}

    # touches cut down to as many events as the same player has shots, in each half
    runs, fake = [], []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        full, a, b = (ex.subsample(c[:, 0], c[:, 2].sum(axis=(1, 2)), rng)[:, None]
                      for c in (d["counts"], d["a"], d["b"]))
        runs.append(test_images(d, full, a, b, channels=(0,)))
        swapped = [np.concatenate([c[:, :2], sparse], axis=1)
                   for c, sparse in zip((d["counts"], d["a"], d["b"]), (full, a, b))]
        fake.append(test_images(d, *swapped))
    fake = np.mean(fake, axis=0)
    sub = ex.summarise(np.mean(runs, axis=0))
    sub_vs_shots = {m: ex.bootstrap_diff(np.mean(runs, axis=0)[i], one["shots"][i])
                    for i, m in enumerate(ex.METRICS)}
    tp = test_images(d, d["counts"], d["a"], d["b"], channels=(0, 1))

    def against(x, y):
        return {m: ex.bootstrap_diff(x[i], y[i]) for i, m in enumerate(ex.METRICS)}

    control = {
        "three_channels_with_shots": ex.summarise(d["out"]["image"]),
        "three_channels_with_sparse_touches_instead": ex.summarise(fake),
        "touches_plus_passes": ex.summarise(tp),
        "sparse_touches_channel_minus_touches_plus_passes": against(fake, tp),
        "shot_channel_minus_sparse_touches_channel": against(d["out"]["image"], fake),
        "top10_change_from_adding_shots_by_shot_quartile": [
            float((d["out"]["image"][2] - tp[2])[quartile == q].mean()) for q in range(4)],
    }
    test = {"added_channel_control": control,
        "median_shots_per_player_season": float(np.median(shots)),
        "median_shots_per_half": float(np.median(np.concatenate(half_shots))),
        "median_touches_per_player_season": float(np.median(d["counts"][:, 0].sum(axis=(1, 2)))),
        "players_with_no_shot_in_a_half": int(((half_shots[0] == 0) | (half_shots[1] == 0)).sum()),
        "own_halves_similarity": {n: float(s["own"].mean()) for n, s in stability.items()},
        "margin_over_others": {n: float(s["margin"].mean()) for n, s in stability.items()},
        "corr_min_half_shots_vs_margin": ex.rank_corr(np.minimum(*half_shots),
                                                      stability["shots"]["margin"]),
        "by_shot_quartile": by_quartile, "shot_channel_high_vs_low": split_players,
        "shots_only": ex.summarise(one["shots"]), "touches_subsampled_to_shot_count": sub,
        "touches_full": ex.summarise(one["touches"]), "subsampled_touches_minus_shots": sub_vs_shots,
        "touches_plus_passes_minus_touches": {
            m: ex.bootstrap_diff(tp[i], one["touches"][i]) for i, m in enumerate(ex.METRICS)},
        "three_channels_minus_touches_plus_passes": {
            m: ex.bootstrap_diff(d["out"]["image"][i], tp[i]) for i, m in enumerate(ex.METRICS)},
    }
    return {"ablation": ablation, "shot_test": test}


def exp3_grid(d):
    events = pd.read_parquet(config.EVENTS_PATH)
    appearances = pd.read_parquet(config.APPEARANCES_PATH)
    ids = d["meta"]["player_id"].to_numpy()
    events = events[events["player_id"].isin(ids)]
    appearances = appearances[appearances["player_id"].isin(ids)]
    parts = [events] + [half_events(events, p) for p in split_appearances(appearances)]
    rows = []
    for nx, ny in ((12, 8), (24, 16), (48, 32)):
        full, a, b = (count_grids(p, ids, nx, ny) for p in parts)
        for sigma in (0, 1, 2):
            for name, channels in (("3 channels", (0, 1, 2)), ("touches only", (0,))):
                row = ex.summarise(test_images(d, full, a, b, sigma=sigma, channels=channels))
                rows.append({"features": name, "grid": f"{nx}x{ny}", "sigma_cells": sigma,
                             "sigma_pitch_units": sigma * config.PITCH_LENGTH / nx, **row})
    return rows


def exp4_mirroring(d):
    meta, groups = d["meta"], d["groups"]
    full, flip = ex.mirror_to_left(d["counts"])
    (a, flip_a), (b, flip_b) = ex.mirror_to_left(d["a"]), ex.mirror_to_left(d["b"])
    d["mirrored"] = (full, a, b, flip)
    sides = meta["position"].map(ex.side_of).to_numpy()

    table, sims = {}, {}
    for name, channels in (("touches", (0,)), ("image", (0, 1, 2))):
        before, after = d["same"][name], similarity.cosine_sim(*[image_features(full, channels=channels)] * 2)
        out = test_images(d, full, a, b, channels=channels)
        sims[name] = (before, after)
        # diagnostic only (the season decision leaks): same flip for both halves
        fixed = test_images(d, full, ex.mirror(d["a"], flip), ex.mirror(d["b"], flip), channels=channels)
        table[name] = {
            "before": ex.summarise(d["out"][name]) | {"same_side": ex.same_side_share(before, sides)},
            "after": ex.summarise(out) | {"same_side": ex.same_side_share(after, sides)},
            "after_minus_before": {m: ex.bootstrap_diff(out[i], d["out"][name][i])
                                   for i, m in enumerate(ex.METRICS)},
            "after_with_season_flip_for_both_halves": ex.summarise(fixed),
            "season_flip_minus_before": {m: ex.bootstrap_diff(fixed[i], d["out"][name][i])
                                         for i, m in enumerate(ex.METRICS)},
        }

    before, after = sims["touches"]
    old, new = evaluate.neighbours(before, 5), evaluate.neighbours(after, 5)

    def person(i):
        return {"idx": int(i), "name": meta["name"][i], "team": meta["team"][i],
                "position": meta["position"][i]}

    examples = []
    for name in ("Lionel Messi", "Neymar", "Cristiano Ronaldo", "Gareth Bale"):
        i = d["store"].find(name)
        examples.append({**person(i), "flipped": bool(flip[i]),
                         "before": [person(j) for j in old[i]], "after": [person(j) for j in new[i]],
                         "new_twins": [person(j) for j in new[i] if j not in old[i]]})

    # the strongest new pairs across sides: new in the top 5 and from the other wing
    cross = [(after[i, j], i, j) for i in range(len(meta)) for j in new[i]
             if j not in old[i] and sides[i] == "L" and sides[j] == "R" and groups[i] == groups[j]]
    used, pairs = set(), []
    for score, i, j in sorted(cross, reverse=True):
        if i not in used and j not in used and groups[i] not in {groups[p] for p, _, _ in pairs}:
            pairs.append((i, j, score))
            used |= {i, j}

    def opposite(neighbours):
        """Mean share of neighbours from the other side, over players who lean to one side."""
        other = {"L": "R", "R": "L"}
        return float(np.mean([(sides[neighbours[i]] == other[sides[i]]).mean()
                              for i in range(len(meta)) if sides[i]]))

    return {
        "players_flipped": int(flip.sum()),
        "players_whose_halves_flip_differently": int((flip_a != flip_b).sum()),
        "results": table, "opposite_side_share_of_top5": {"before": opposite(old), "after": opposite(new)},
        "examples": examples,
        "new_cross_side_pairs": [{"left": person(i), "right": person(j), "similarity": float(s),
                                  "similarity_before": float(before[i, j])}
                                 for i, j, s in pairs[:3]],
    }


def exp5_within_role(d):
    meta, groups = d["meta"], d["groups"]
    size = pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy()
    result = {"gallery": "only players of the query's position group",
              "chance": {"top1": float(np.mean(1 / size)),
                         "top10": float(np.mean(np.minimum(10, size) / size))},
              "variants": {}}
    mirrored = d["mirrored"]
    twins = {}
    for name, (full, a, b) in (("mirrored", mirrored[:3]), ("as_played", (d["counts"], d["a"], d["b"]))):
        ff, fa, fb = (ex.touch_vectors(c) for c in (full, a, b))
        means = {g: ff[groups == g].mean(axis=0) for g in config.GROUPS}
        season_mean = np.array([means[g] for g in groups])
        sets = {"raw": (fa, fb),
                "residual_half_means": (ex.remove_group_mean(fa, groups), ex.remove_group_mean(fb, groups)),
                "residual_season_means": (fa - season_mean, fb - season_mean)}
        ranks = {k: ex.own_rank(ex.within_group_sim(x, y, groups)) for k, (x, y) in sets.items()}
        result["variants"][name] = {k: {"top1": float((r <= 1).mean()), "top10": float((r <= 10).mean())}
                                    for k, r in ranks.items()}
        for metric, k in (("top1", 1), ("top10", 10)):
            result["variants"][name].setdefault("residual_minus_raw", {})[metric] = ex.bootstrap_diff(
                ranks["residual_half_means"] <= k, ranks["raw"] <= k)
        res = ex.remove_group_mean(ff, groups)
        twins[name] = (ex.within_group_sim(res, res, groups), ex.within_group_sim(ff, ff, groups))

    res_sim, raw_sim = twins["mirrored"]
    res_nb, raw_nb = evaluate.neighbours(res_sim, 5), evaluate.neighbours(raw_sim, 5)
    result["share_of_residual_top5_also_in_raw_top5"] = float(np.mean(
        [len(set(x) & set(y)) / 5 for x, y in zip(res_nb, raw_nb)]))
    result["examples"] = []
    for name in ("Lionel Messi", "Sergio Busquets", "Cristiano Ronaldo", "Antoine Griezmann"):
        i = d["store"].find(name)
        result["examples"].append({
            "name": meta["name"][i], "group": groups[i],
            "within_role_raw": [meta["name"][j] for j in raw_nb[i]],
            "within_role_after_removing_mean": [meta["name"][j] for j in res_nb[i]]})
    return result


def team_pass_share(meta):
    """Each team's share of all passes in its matches: a proxy for possession."""
    events = pd.read_parquet(config.EVENTS_PATH, columns=["match_id", "team_id", "type"])
    passes = events[events["type"] == "Pass"].groupby(["match_id", "team_id"]).size()
    share = (passes / passes.groupby("match_id").transform("sum")).groupby("team_id").mean()
    names = pd.read_parquet(config.APPEARANCES_PATH, columns=["team_id", "team"]).drop_duplicates()
    share.index = share.index.map(names.set_index("team_id")["team"])
    return meta["team"].map(share).to_numpy()


def exp6_disagreements(d):
    meta, groups, store = d["meta"], d["groups"], d["store"]
    z, stats = store.stats_z, store.stats
    overlap = evaluate.overlap_at_k(d["same"]["image"], d["same"]["stats"])
    image_nb, stats_nb = (evaluate.neighbours(d["same"][m], 10) for m in ("image", "stats"))
    zones = ex.zone_shares(d["counts"])

    none = np.flatnonzero(overlap == 0)
    messi = store.find("Lionel Messi")
    # well known players first if they qualify, then the most-played of other groups
    cases = [i for i in (messi, store.find("Cristiano Ronaldo"), store.find("Neymar"),
                         store.find("Luis Suárez")) if overlap[i] == 0]
    for i in sorted(none, key=lambda i: -meta["minutes"][i]):
        if len(cases) >= 4:
            break
        if groups[i] not in groups[cases]:
            cases.append(i)
    if messi not in cases:
        cases = [messi] + cases[:3]

    def explain(i):
        gaps = ex.stat_gaps(z, i, image_nb[i], stats_nb[i])
        top = np.argsort(-gaps)[:3]
        columns = [{"stat": c, "player": float(stats.iat[i, k]),
                    "image_twins_mean": float(stats.iloc[image_nb[i], k].mean()),
                    "stats_twins_mean": float(stats.iloc[stats_nb[i], k].mean()),
                    "player_z": float(z[i, k]), "image_twins_z": float(z[image_nb[i], k].mean()),
                    "share_of_extra_distance": float(gaps[k] / gaps[gaps > 0].sum())}
                   for k, c in ((k, stats.columns[k]) for k in top)]
        region = {}
        for label, nb in (("image_twins", image_nb), ("stats_twins", stats_nb)):
            diff = zones[i] - zones[nb[i]].mean(axis=0)
            k = int(np.argmax(np.abs(diff)))
            region[label] = {"zone": ex.ZONE_NAMES[k], "player_share": float(zones[i, k]),
                             "twins_mean_share": float(zones[nb[i], k].mean()),
                             "total_zone_difference": float(np.abs(diff).sum() / 2)}
        return {"idx": int(i), "name": meta["name"][i], "team": meta["team"][i],
                "position": meta["position"][i], "overlap_at_10": float(overlap[i]),
                "image_twins": [{"idx": int(j), "name": meta["name"][j], "group": groups[j]}
                                for j in image_nb[i][:5]],
                "stats_twins": [{"idx": int(j), "name": meta["name"][j], "group": groups[j]}
                                for j in stats_nb[i][:5]],
                "statistics_that_differ_most": columns, "regions": region}

    sides = meta["position"].map(ex.side_of).to_numpy()
    per90 = stats["touches"].to_numpy()
    why = {}
    for label, method, nb in (("image_twins", "image", image_nb), ("stats_twins", "stats", stats_nb)):
        why[label] = {
            "same_side_share": ex.same_side_share(d["same"][method], sides),
            "mean_gap_in_touches_per90": float(np.abs(per90[nb] - per90[:, None]).mean()),
            "mean_zone_difference": float((np.abs(zones[nb] - zones[:, None]).sum(axis=2) / 2).mean())}
    mirrored = image_features(d["mirrored"][0])
    mirrored_overlap = evaluate.overlap_at_k(similarity.cosine_sim(mirrored, mirrored), d["same"]["stats"])

    share = team_pass_share(meta)
    by_team = pd.DataFrame({"team": meta["team"], "overlap": overlap, "share": share}) \
        .groupby("team").mean()
    d["overlap"] = overlap
    return {
        "mean_overlap": float(overlap.mean()), "zero_overlap_players": int((overlap == 0).sum()),
        "touches_vs_stats_mean_overlap": float(
            evaluate.overlap_at_k(d["same"]["touches"], d["same"]["stats"]).mean()),
        "messi_overlap": float(overlap[messi]),
        "why_they_differ": why,
        "mirrored_image_vs_stats_mean_overlap": float(mirrored_overlap.mean()),
        "mirrored_minus_as_played_overlap": ex.bootstrap_diff(mirrored_overlap, overlap),
        "by_group": {g: {"players": int((groups == g).sum()),
                         "mean_overlap": float(overlap[groups == g].mean()),
                         "zero_share": float((overlap[groups == g] == 0).mean())} for g in config.GROUPS},
        "corr_with_minutes": ex.rank_corr(meta["minutes"], overlap),
        "corr_with_season_touches": ex.rank_corr(d["counts"][:, 0].sum(axis=(1, 2)), overlap),
        "corr_with_touches_per90": ex.rank_corr(stats["touches"], overlap),
        "team_level_corr_with_pass_share": ex.rank_corr(by_team["share"], by_team["overlap"]),
        "teams": len(by_team),
        "cases": [explain(i) for i in cases],
    }


def exp7_outliers(d):
    meta, store = d["meta"], d["store"]
    zones = ex.zone_shares(d["counts"])
    touches, shots = (d["counts"][:, c].sum(axis=(1, 2)) for c in (0, 2))
    position = meta["position"].to_numpy()
    listed = pd.read_parquet(config.POSITION_MINUTES_PATH).groupby(["player_id", "position"])["minutes"].sum()
    result = {}
    for name, dist in (("image", 1 - d["same"]["image"]), ("touches", 1 - d["same"]["touches"]),
                       ("stats", -d["same"]["stats"])):
        near = ex.knn_distance(dist)
        everyone = dist.sum(axis=1) / (len(dist) - 1)
        rows = []
        for i in np.argsort(-near)[:4]:
            minutes = listed.loc[meta["player_id"][i]]
            row = {"idx": int(i), "name": meta["name"][i], "team": meta["team"][i],
                   "position": position[i], "minutes": float(meta["minutes"][i]),
                   "share_of_minutes_in_listed_position": float(minutes[position[i]] / minutes.sum()),
                   "touches": int(touches[i]), "non_penalty_shots": int(shots[i]),
                   "mean_distance_10_nearest": float(near[i]),
                   "times_the_median": float(near[i] / np.median(near)),
                   "mean_distance_all": float(everyone[i])}
            z = store.stats_z[i]
            row["extreme_statistics"] = [
                {"stat": store.stats.columns[k], "value": float(store.stats.iat[i, k]),
                 "z": float(z[k]), "median": float(store.stats.iloc[:, k].median())}
                for k in np.argsort(-np.abs(z))[:3]]
            # compared with the same side and role: left and right backs are not alike
            peers = zones[position == position[i]].mean(axis=0)
            k = int(np.argmax(np.abs(zones[i] - peers)))
            row["most_unusual_zone"] = {"zone": ex.ZONE_NAMES[k], "player_share": float(zones[i, k]),
                                        "same_position_mean_share": float(peers[k])}
            rows.append(row)
        result[name] = rows
        result[f"{name}_shared_with_mean_distance_to_all_top4"] = len(
            set(np.argsort(-near)[:4]) & set(np.argsort(-everyone)[:4]))
    result["median_non_penalty_shots"] = float(np.median(shots))
    return result


# ---------- figures ----------

def new_figure(width, height):
    fig = Figure(figsize=(width, height), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.03, 1, 0.97))
    return fig


def save(fig, name, title):
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.text(0.99, 0.005, "Data: StatsBomb", ha="right", va="bottom", fontsize=9, color=MUTED)
    fig.savefig(FIGURES / name, dpi=170)


def hbars(ax, labels, values, colours, chance=None, limit=None, xlabel="", digits=0):
    y = np.arange(len(labels))
    ax.barh(y, 100 * np.asarray(values), color=colours, height=0.65)
    for i, v in enumerate(values):
        ax.text(100 * v + (limit or 100) / 100, i, f"{100 * v:.{digits}f}", va="center", fontsize=11, color=TEXT,
                bbox={"facecolor": config.THEME["panel"], "linewidth": 0, "pad": 0.5})
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", colors=TEXT, length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, limit or 100)
    ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)
    if chance is not None:
        ax.axvline(100 * chance, color=MUTED, linestyle="--", linewidth=1)


def fig_methods(r):
    order = ["hybrid_touches", "touches", "hybrid", "stats", "stats_cosine", "hog", "image"]
    fig = new_figure(7, 8.2)
    axes = fig.subplots(3, 1)
    for ax, metric in zip(axes, ex.METRICS):
        hbars(ax, [LABELS[m] for m in order], [r["methods"][m][metric] for m in order],
              [HIGHLIGHT if m == "touches" else GREY for m in order], chance=r["chance"][metric])
        ax.set_title(TITLES[metric].replace("\n", " ") + f"  (chance {pct(r['chance'][metric])})",
                     fontsize=12, loc="right")
    axes[0].set_xlabel("% of neighbours")
    axes[1].set_xlabel("% of players")
    axes[2].set_xlabel("% of players")
    better = r["methods"]["touches"]["top10"] > r["methods"]["image"]["top10"]
    save(fig, "fig1_methods.png", "Touches alone beat the three-channel image" if better
         else "Three channels beat touches alone")


def fig_team(r):
    order = ["stats", "stats_cosine", "hybrid_touches", "hybrid", "hog", "touches", "image"]
    fig = new_figure(7, 4.4)
    ax = fig.subplots()
    chance = r["team_effect"]["stats"]["chance_within_group"]
    hbars(ax, [LABELS[m] for m in order], [r["team_effect"][m]["same_team_within_group"] for m in order],
          [HIGHLIGHT if m == "stats" else GREY for m in order], chance=chance, limit=8, digits=1,
          xlabel=f"Team mates among neighbours (%)\nsame position group; dashed = chance, {pct(chance)}")
    ratio = r["team_effect"]["stats"]["same_team_within_group"] / chance
    save(fig, "fig_team_effect.png", f"Statistics pick team mates {ratio:.1f}x as often as chance")


def fig_weight(r):
    fig = new_figure(7, 4.4)
    ax = fig.subplots()
    for base, colour, style in (("touches", HIGHLIGHT, "-"), ("image", SECOND, "--")):
        rows = [x for x in r["weight_sweep"] if x["image_part"] == base]
        ax.plot([x["image_weight"] for x in rows], [100 * x["top1"] for x in rows], style,
                color=colour, linewidth=2.2, label=f"{LABELS[base]} + stats")
    ax.set_xlabel("Weight of the image part (0 = statistics only, 1 = image only)")
    ax.set_ylabel("Own other half ranked first (%)")
    ax.grid(True)
    ax.legend(loc="lower center")
    best = {b: max((x for x in r["weight_sweep"] if x["image_part"] == b), key=lambda x: x["top1"])
            for b in ("touches", "image")}
    held = r["weight_chosen_on_other_players"]
    mixed = all(x["share_of_splits_beating_both"] > 0.95 for x in held.values())
    save(fig, "fig_weight_sweep.png", "A mix beats either part, also on unseen players" if mixed
         else "Self-retrieval by hybrid weight")


def fig_channels(r):
    rows = sorted(r["ablation"], key=lambda x: -x["top10"])
    fig = new_figure(7, 7)
    axes = fig.subplots(2, 1)
    for ax, metric in zip(axes, ("position_agreement", "top10")):
        hbars(ax, [x["channels"] for x in rows], [x[metric] for x in rows],
              [HIGHLIGHT if x["channels"] == "touches" else GREY for x in rows])
        ax.set_title(TITLES[metric].replace("\n", " "), fontsize=12, loc="right")
    axes[0].set_xlabel("% of neighbours")
    axes[1].set_xlabel("% of players")
    best = rows[0]["channels"]
    save(fig, "fig2_channels.png", f"Highest top-10 self-retrieval: {best}" +
         (" alone" if "+" not in best else ""))


def fig_shots(r):
    t = r["shot_test"]
    fig = new_figure(7, 7.2)
    top, bottom = fig.subplots(2, 1)
    names = ["Touches, all events", "Touches cut to\nthe shot count", "Shot origins"]
    keys = ["touches_full", "touches_subsampled_to_shot_count", "shots_only"]
    hbars(top, names, [t[k]["top10"] for k in keys], [GREY, HIGHLIGHT, SECOND],
          xlabel="Own other half in top 10 (% of players)")
    top.set_title("Lower two bars: same event count per player and half", fontsize=12, loc="right")
    rows = t["by_shot_quartile"]
    x = np.arange(4)
    bottom.plot(x, [100 * q["shots_top10"] for q in rows], "o-", color=SECOND, linewidth=2.2,
                label="Shot origins")
    bottom.plot(x, [100 * q["touches_top10"] for q in rows], "s--", color=GREY, linewidth=2.2,
                label="Touches (all events)")
    bottom.set_xticks(x, [f"{q['shots_min']}-{q['shots_max']}" for q in rows])
    bottom.set_xlabel("Season shots per player (quarters of the 320)")
    bottom.set_ylabel("Own half in top 10 (%)")
    bottom.set_ylim(0, 100)
    bottom.grid(True, axis="y")
    bottom.legend(loc="center left")
    save(fig, "fig2b_shot_test.png", shot_verdict(t)["title"])


def shot_verdict(t):
    """Wording of the sparsity test, decided by the numbers."""
    ci = t["subsampled_touches_minus_shots"]
    if ci["top10"]["low"] > 0:
        return {"verdict": "partly supported: shots also identify worse than equally few touches",
                "title": "Few shots hurt, but shot locations also say less"}
    text = ("supported for self-retrieval: equally few touches retrieve the same player no better "
            "than shot origins do")
    if ci["position_agreement"]["low"] > 0:
        text += ("; but shot origins say less about position than the same number of touches, "
                 "so sparsity is not the whole story there")
    control = t["added_channel_control"]["shot_channel_minus_sparse_touches_channel"]["top10"]
    if control["high"] >= 0:
        text += ("; as a third channel, equally sparse touches hurt the image at least as much as shots do"
                 if control["low"] >= 0 else "; as a third channel, shots and equally sparse touches hurt alike")
    return {"verdict": text, "title": "Shot maps retrieve poorly; equally few touches do too"}


def fig_grid(rows):
    fig = new_figure(7, 7.4)
    axes = fig.subplots(2, 2)
    grids, sigmas = ["12x8", "24x16", "48x32"], [0, 1, 2]
    for row_axes, metric in zip(axes, ("top10", "position_agreement")):
        values = {(x["features"], x["grid"], x["sigma_cells"]): 100 * x[metric] for x in rows}
        low, high = min(values.values()), max(values.values())
        for ax, feature in zip(row_axes, ("3 channels", "touches only")):
            table = np.array([[values[feature, g, s] for g in grids] for s in sigmas])
            ax.imshow(table, cmap="magma", vmin=low - 10, vmax=high + 3, aspect="auto")
            for (i, j), v in np.ndenumerate(table):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=13,
                        color="black" if v > high - 0.25 * (high - low) else "white")
            ax.set_xticks(range(3), grids)
            ax.set_yticks(range(3), sigmas)
            ax.set_xlabel("Grid")
            ax.set_ylabel("Blur sigma (cells)")
            ax.set_title(f"{feature.capitalize()}\n" + ("own half in top 10 (%)" if metric == "top10"
                         else "same group in 10 nearest (%)"), fontsize=11)
    wins = sum(a["top10"] < b["top10"] for a, b in zip(rows[::2], rows[1::2]))
    total = len(rows) // 2
    save(fig, "fig3_grid_blur.png", f"Touches only wins on self-retrieval in {wins} of {total} settings")


def fig_mirror(r):
    fig = new_figure(7, 4.8)
    ax = fig.subplots()
    res = r["results"]["touches"]
    keys = ["same_side", "position_agreement", "top1", "top10"]
    labels = ["Same side\n(10 nearest)", "Same group\n(10 nearest)", "Own half\nfirst", "Own half\nin top 10"]
    x = np.arange(4)
    for off, state, colour, text in ((-0.2, "before", GREY, "As played"), (0.2, "after", HIGHLIGHT, "Mirrored")):
        vals = [100 * res[state][k] for k in keys]
        ax.bar(x + off, vals, 0.38, color=colour, label=text)
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + 1, f"{v:.0f}", ha="center", fontsize=11)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 112)
    ax.set_ylabel("%")
    ax.legend(ncols=2, loc="upper center")
    ax.spines[["top", "right"]].set_visible(False)
    drop = res["after_minus_before"]["top10"]["high"] < 0
    save(fig, "fig4_mirroring.png", "Mirroring (touches): sides mix" +
         (", self-retrieval drops" if drop else ", self-retrieval holds"))


def pitch(ax, counts, title, size=(288, 192)):
    ax.imshow(render.thumbnail(counts[0], size=size))
    ax.set_title(title, fontsize=10.5, color=TEXT, pad=3)
    ax.axis("off")


def short(name, limit=20):
    """Long names keep the surname: "C. Ronaldo"."""
    if len(name) > limit and " " in name:
        name = f"{name[0]}. {name.split(' ', 1)[1]}"
    return name if len(name) <= limit else name[:limit - 1] + "…"


def fig_mirror_twins(d, r):
    pairs = r["new_cross_side_pairs"]
    fig = new_figure(7, 2.1 * len(pairs) + 0.9)
    axes = np.atleast_2d(fig.subplots(len(pairs), 2))
    for row, pair in zip(axes, pairs):
        for ax, key in zip(row, ("left", "right")):
            p = pair[key]
            pitch(ax, d["counts"][p["idx"]], f"{short(p['name'], 24)}\n{p['position']}")
    save(fig, "fig_mirror_twins.png", "New twins from opposite sides (maps as played)")


def fig_within(r):
    fig = new_figure(7, 4.8)
    ax = fig.subplots()
    v = r["variants"]["mirrored"]
    x = np.arange(2)
    series = [("raw", GREY, "Raw map"), ("residual_half_means", HIGHLIGHT, "Group mean removed")]
    for off, (key, colour, label) in zip((-0.2, 0.2), series):
        vals = [100 * v[key]["top1"], 100 * v[key]["top10"]]
        ax.bar(x + off, vals, 0.38, color=colour, label=label)
        for xi, val in zip(x + off, vals):
            ax.text(xi, val + 1, f"{val:.0f}", ha="center")
    for xi, m in zip(x, ("top1", "top10")):
        ax.hlines(100 * r["chance"][m], xi - 0.42, xi + 0.42, color=MUTED, linestyle="--")
    ax.set_xticks(x, ["Own other half first", "Own other half in top 10"])
    ax.set_ylabel("% of players (mirrored maps, own group only)")
    ax.set_ylim(0, 112)
    ax.legend(loc="upper left", title="dashed line = chance")
    ax.spines[["top", "right"]].set_visible(False)
    signs = {}
    for m in ("top1", "top10"):
        ci = v["residual_minus_raw"][m]
        signs[m] = "up" if ci["low"] > 0 else "down" if ci["high"] < 0 else "unclear"
    title = "Role average removed: " + ", ".join(
        f"{label} {signs[m]}" for m, label in (("top1", "first place"), ("top10", "top 10")))
    save(fig, "fig5_within_role.png", title)


def fig_disagree(d, r):
    cases = r["cases"]
    fig = new_figure(7, 2.75 * len(cases) + 0.8)
    blocks = fig.subfigures(len(cases), 1, hspace=0.02)
    for block, case in zip(np.atleast_1d(blocks), cases):
        stat = case["statistics_that_differ_most"][0]
        block.suptitle(f"{case['name']}: {int(round(10 * case['overlap_at_10']))} of 10 shared. "
                       f"Image twins differ most in {stat_name(stat['stat'])}", fontsize=11.5)
        axes = block.subplots(2, 4)
        pitch(axes[0, 0], d["counts"][case["idx"]], short(case["name"]))
        axes[1, 0].axis("off")
        for row, (key, label) in enumerate((("image_twins", "Image\ntwins →"),
                                            ("stats_twins", "Statistics\ntwins →"))):
            for ax, twin in zip(axes[row, 1:], case[key]):
                pitch(ax, d["counts"][twin["idx"]], f"{short(twin['name'], 15)} ({twin['group']})")
            if row == 0:
                axes[1, 0].text(0.95, 0.5, "Top: image\ntwins\n\nBottom:\nstatistics\ntwins",
                                transform=axes[1, 0].transAxes, ha="right", va="center", fontsize=11,
                                color=MUTED)
    fig.text(0.99, 0.002, "Data: StatsBomb. Maps show touches only (image twins also use passes and shots); attack left to right.", ha="right",
             fontsize=9, color=MUTED)
    fig.savefig(FIGURES / "fig6_disagreements.png", dpi=170)


def fig_overlap_groups(r):
    fig = new_figure(7, 4.2)
    ax = fig.subplots()
    rows = sorted(r["by_group"].items(), key=lambda kv: -kv[1]["mean_overlap"])
    hbars(ax, [f"{g} (n={v['players']})" for g, v in rows], [v["mean_overlap"] for _, v in rows],
          [config.GROUP_COLOURS[g] for g, _ in rows], limit=40,
          xlabel="Neighbours shared by image and statistics, out of top 10 (%)")
    save(fig, "fig_overlap_by_group.png",
         f"Methods agree most for {rows[0][0]}, least for {rows[-1][0]}")


def fig_outliers(d, r):
    fig = new_figure(7, 10.2)
    axes = fig.subplots(4, 2)
    for col, (method, heading) in enumerate((("touches", "UNUSUAL TOUCH MAP"), ("stats", "UNUSUAL STATISTICS"))):
        for ax, row in zip(axes[:, col], r[method]):
            if method == "touches":
                z = row["most_unusual_zone"]
                why = (f"{z['zone']}: {100 * z['player_share']:.0f}% of touches\n"
                       f"(same position: {100 * z['same_position_mean_share']:.0f}%)")
            else:
                s = row["extreme_statistics"][0]
                digits = 2 if abs(s["value"]) < 2 else 1
                why = f"{stat_name(s['stat'])} per 90: {s['value']:.{digits}f}\n(median {s['median']:.{digits}f})"
            pitch(ax, d["counts"][row["idx"]], f"{short(row['name'], 26)}\n{why}")
        axes[0, col].set_title(f"{heading}\n" + axes[0, col].get_title(), fontsize=10.5)
    save(fig, "fig7_outliers.png", "Players with no close neighbour")


# ---------- captions, files ----------

def captions(res):
    e1, e2, e3, e4, e5, e6, e7 = (res[f"exp{i}"] for i in range(1, 8))
    m, t = e1["methods"], e2["shot_test"]
    diff = e1["bootstrap"]["touches_minus_image"]["top10"]
    grid = {(x["grid"], x["sigma_cells"]): x for x in e3 if x["features"] == "touches only"}
    w = e1["weight_chosen_on_other_players"]["touches"]
    mir = e4["results"]["touches"]
    v = e5["variants"]["mirrored"]
    case = e6["cases"][0]
    g = sorted(e6["by_group"].items(), key=lambda kv: kv[1]["mean_overlap"])
    top_img, top_st = e7["touches"][0], e7["stats"][0]
    few = e7["image"][:2]
    team = e1["team_effect"]
    st = top_st["extreme_statistics"][0]
    stat_part = (f"{st['value']:.2f} {stat_name(st['stat'])} per 90, median {st['median']:.2f}")
    if top_img["name"] == top_st["name"]:
        outlier_text = (f"{top_st['name']} is farthest from their 10 nearest neighbours both on touch maps "
                        f"and in statistics ({stat_part})")
    else:
        outlier_text = (f"{top_img['name']} is farthest from their 10 nearest touch-map neighbours and "
                        f"{top_st['name']} in statistics ({stat_part})")
    outlier_text += ("; the next three touch-map outliers, " + ", ".join(
        f"{x['name']} ({100 * x['share_of_minutes_in_listed_position']:.0f}%)" for x in e7["touches"][1:]) +
        ", played only that share of their minutes in their listed position")
    outlier_text += ("; the top two outliers of the three-channel image took " +
                     " and ".join(f"{x['non_penalty_shots']}" for x in few) +
                     f" non-penalty shots all season (median {e7['median_non_penalty_shots']:.0f}).")
    items = [
        ("fig1_methods.png", "Image, statistics and hybrid",
         f"The player's own other half is in the top 10 for {pct(m['touches']['top10'])} of players with the "
         f"touches image, {pct(m['stats']['top10'])} with statistics and {pct(m['image']['top10'])} with the "
         f"three-channel image (touches minus three channels: {100 * diff['diff']:.1f} points, 95% bootstrap "
         f"interval {100 * diff['low']:.1f} to {100 * diff['high']:.1f})."),
        ("fig_weight_sweep.png", "Hybrid weight",
         f"With the weight chosen on one random half of the players and scored on the other (200 splits), "
         f"touches plus statistics rank the own other half first for {pct(w['tuned_top1'])}, against "
         f"{pct(w['image_only_top1'])} for touches and {pct(w['stats_only_top1'])} for statistics alone."),
        ("fig2_channels.png", "Channel ablation",
         "Own-half top-10 retrieval is " + ", ".join(
             f"{pct(x['top10'])} for {x['channels']}" for x in e2["ablation"][:3]) +
         f", and {pct(e2['ablation'][-1]['top10'])} for all three together."),
        ("fig2b_shot_test.png", "Why shot maps are weak",
         f"The median player has {t['median_shots_per_player_season']:.0f} non-penalty shots; touches cut to "
         f"each player's shot count score {pct(t['touches_subsampled_to_shot_count']['top10'])} in the top 10 "
         f"against {pct(t['shots_only']['top10'])} for shot origins and {pct(t['touches_full']['top10'])} for "
         "all touches; on position agreement the equally few touches do better than shots "
         f"({pct(t['touches_subsampled_to_shot_count']['position_agreement'])} against "
         f"{pct(t['shots_only']['position_agreement'])}). In the three-channel image, a sparse touches "
         f"channel in place of shots gives "
         f"{pct(t['added_channel_control']['three_channels_with_sparse_touches_instead']['top10'])}, "
         f"against {pct(t['added_channel_control']['three_channels_with_shots']['top10'])} with shots and "
         f"{pct(t['added_channel_control']['touches_plus_passes']['top10'])} with no third channel."),
        ("fig3_grid_blur.png", "Grid and blur",
         "At the same blur in pitch units, grid size matters little for touches (top 10: " + " and ".join(
             f"{pct(grid[c, s1]['top10'])} against {pct(grid[d_, s2]['top10'])} at {u} units"
             for c, s1, d_, s2, u in (("24x16", 1, "48x32", 2, 5), ("12x8", 1, "24x16", 2, 10))) +
         "); sigma on the axis is in cells."),
        ("fig4_mirroring.png", "Left/right mirroring",
         f"Mirroring {e4['players_flipped']} right-leaning players changes the same-side share of neighbours "
         f"from {pct(mir['before']['same_side'])} to {pct(mir['after']['same_side'])} and top-10 self-retrieval "
         f"from {pct(mir['before']['top10'])} to {pct(mir['after']['top10'])} (touches image)."),
        ("fig_mirror_twins.png", "New cross-side twins",
         "Pairs from opposite sides that become top-5 twins only after mirroring include " +
         ", ".join(f"{p['left']['name']} with {p['right']['name']}" for p in e4["new_cross_side_pairs"]) + "."),
        ("fig5_within_role.png", "Within-role twins",
         f"Within the same position group on mirrored maps, removing the group average moves first place "
         f"from {pct(v['raw']['top1'])} to {pct(v['residual_half_means']['top1'])} and top 10 from "
         f"{pct(v['raw']['top10'])} to {pct(v['residual_half_means']['top10'])} (chance {pct(e5['chance']['top1'])} "
         f"and {pct(e5['chance']['top10'])}); on maps as played top 10 changes from "
         f"{pct(e5['variants']['as_played']['raw']['top10'])} to "
         f"{pct(e5['variants']['as_played']['residual_half_means']['top10'])}."),
        ("fig6_disagreements.png", "Where image and statistics disagree",
         f"{e6['zero_overlap_players']} of {e1['players']} players share none of their 10 nearest neighbours "
         f"between the three-channel image and statistics; the figure shows three of them and "
         f"{case['name']}, who shares {int(round(10 * case['overlap_at_10']))}."),
        ("fig_overlap_by_group.png", "Agreement by position",
         f"Mean neighbour overlap ranges from {pct(g[0][1]['mean_overlap'])} for {g[0][0]} to "
         f"{pct(g[-1][1]['mean_overlap'])} for {g[-1][0]}."),
        ("fig7_outliers.png", "Outliers", outlier_text),
        ("fig_team_effect.png", "Team style",
         f"Among players of the same position group, team mates make up "
         f"{pct(team['stats']['same_team_within_group'])} of statistical neighbours and "
         f"{pct(team['touches']['same_team_within_group'])} of touch-map neighbours "
         f"(chance {pct(team['stats']['chance_within_group'])})."),
    ]
    return [{"figure": f, "title": title, "caption": c} for f, title, c in items]


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                               default=lambda o: o.item()))


def main():
    start = time.time()
    FIGURES.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    d = load_data()
    check_against_extraction(d)
    res = {}
    for name, func in (("exp1", exp1_methods), ("exp2", exp2_channels), ("exp3", exp3_grid),
                       ("exp4", exp4_mirroring), ("exp5", exp5_within_role),
                       ("exp6", exp6_disagreements), ("exp7", exp7_outliers)):
        res[name] = func(d)
        print(f"{name} done at {time.time() - start:.1f} s")

    for name, value in res.items():
        dump(RESULTS / f"{name}.json", value)
    pd.DataFrame([{"method": m, **v} for m, v in res["exp1"]["methods"].items()]) \
        .to_csv(RESULTS / "exp1_methods.csv", index=False)
    pd.DataFrame(res["exp1"]["weight_sweep"]).to_csv(RESULTS / "exp1_weight_sweep.csv", index=False)
    pd.DataFrame(res["exp2"]["ablation"]).to_csv(RESULTS / "exp2_ablation.csv", index=False)
    pd.DataFrame(res["exp3"]).to_csv(RESULTS / "exp3_grid.csv", index=False)
    d["meta"][["item_id", "name", "team", "group"]].assign(overlap_at_10=d["overlap"]) \
        .to_csv(RESULTS / "exp6_overlap_per_player.csv", index=False)

    fig_methods(res["exp1"])
    fig_weight(res["exp1"])
    fig_team(res["exp1"])
    fig_channels(res["exp2"])
    fig_shots(res["exp2"])
    fig_grid(res["exp3"])
    fig_mirror(res["exp4"])
    fig_mirror_twins(d, res["exp4"])
    fig_within(res["exp5"])
    fig_disagree(d, res["exp6"])
    fig_overlap_groups(res["exp6"])
    fig_outliers(d, res["exp7"])

    findings = captions(res)
    dump(RESULTS / "findings.json", findings)
    dump(FIGURES / "captions.json", findings)
    # aggregates and the few named examples only; per-player tables stay in outputs/
    summary = {
        "exp1": {k: v for k, v in res["exp1"].items() if k != "weight_sweep"} | {
            "best_weight_by_top1": {base: max((x for x in res["exp1"]["weight_sweep"]
                                               if x["image_part"] == base), key=lambda x: x["top1"])
                                    for base in ("image", "touches")}},
        "exp2": res["exp2"] | {"verdict": shot_verdict(res["exp2"]["shot_test"])["verdict"]},
        "exp3": res["exp3"], "exp4": res["exp4"], "exp5": res["exp5"], "exp6": res["exp6"],
        "exp7": res["exp7"],
    }
    dump(config.HOME / "assets" / "results_summary.json", summary)
    print(f"Figures in {FIGURES}, results in {RESULTS} ({time.time() - start:.1f} s)")


if __name__ == "__main__":
    main()
