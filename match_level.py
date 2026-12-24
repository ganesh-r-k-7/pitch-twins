"""Build the match-level cache and ask: does a player draw the same picture every match?

    python match_level.py             cache in outputs/matches/, then the experiment
    python match_level.py --build     cache only

A match with more touches looks more like other maps simply because it is less
noisy. So every map in the experiment is cut down to the same number of randomly
chosen touches, and each player is also compared with a null: the same touches
dealt out to their matches at random.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr

from pitchtwins import config, matches, render
from pitchtwins.experiments import mirror_to_left, side_of, subsample

N_TOUCHES = 50      # every compared map keeps exactly this many touches
MIN_MATCHES = 10    # players with fewer such matches are not ranked
DRAWS = 10          # random subsamples averaged
BOOT = 2000
FILTER_STEPS = (0, 1, 5, 10, 20, 30, 50)


def assets_dir():
    """Follows PITCHTWINS_HOME, so that a fixture run cannot overwrite real figures."""
    return config.HOME / "assets"


def mean_pairwise(features):
    """Mean cosine over all pairs of unit rows: (|sum|^2 - n) / (n (n - 1))."""
    n = len(features)
    total = features.sum(axis=0, dtype=float)
    return (total @ total - n) / (n * (n - 1))


def deal_at_random(counts, n_touches, rng):
    """Null matches: pool the touches, deal them back in the same match sizes, subsample."""
    pool = counts.sum(axis=0).ravel()
    out = []
    for size in counts.sum(axis=(1, 2)):
        hand = rng.multivariate_hypergeometric(pool, size)
        pool = pool - hand
        out.append(rng.multivariate_hypergeometric(hand, n_touches))
    return np.array(out).reshape(counts.shape)


def equal_touch_features(counts, n_touches, rng):
    return matches.features_of(subsample(counts, np.full(len(counts), n_touches), rng))


def consistency(counts, players, n_touches=N_TOUCHES, draws=DRAWS, seed=0):
    """Per player: similarity between their matches, observed and under the null.

    counts (m, ny, nx) and players (m,) describe eligible matches only. Returns a
    table indexed by player and, per player, the draw-averaged pair matrix.
    """
    rng = np.random.default_rng(seed)
    ids = np.unique(players)
    rows = {p: np.flatnonzero(players == p) for p in ids}
    pairs = {p: 0 for p in ids}
    null = dict.fromkeys(ids, 0.0)
    for _ in range(draws):
        features = equal_touch_features(counts, n_touches, rng)
        for p in ids:
            f = features[rows[p]]
            pairs[p] = pairs[p] + f @ f.T / draws
            fake = matches.features_of(deal_at_random(counts[rows[p]].astype(np.int64), n_touches, rng))
            null[p] += mean_pairwise(fake) / draws
    table = pd.DataFrame({
        "matches": [len(rows[p]) for p in ids],
        "observed": [(pairs[p].sum() - np.trace(pairs[p])) / (len(rows[p]) * (len(rows[p]) - 1)) for p in ids],
        "null": [null[p] for p in ids],
    }, index=ids)
    table["excess"] = table["observed"] - table["null"]
    return table, pairs


def match_interval(pair_matrix, rng, n_boot=BOOT):
    """95% interval of the mean pairwise similarity, resampling the player's matches.

    A match drawn twice is never paired with itself, which would add cosines of 1.
    """
    m = len(pair_matrix)
    weights = rng.multinomial(m, np.full(m, 1 / m), size=n_boot).astype(float)
    off = pair_matrix * (1 - np.eye(m))
    total = ((weights @ off) * weights).sum(axis=1)
    count = weights.sum(axis=1) ** 2 - (weights**2).sum(axis=1)
    values = total[count > 0] / count[count > 0]
    return np.percentile(values, [2.5, 97.5])


def mean_interval(values, seed=0, n_boot=BOOT):
    """Mean with a 95% interval, resampling players."""
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    if not len(values):
        return None
    picks = np.random.default_rng(seed).integers(0, len(values), (n_boot, len(values)))
    low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
    return {"mean": float(values.mean()), "low": float(low), "high": float(high), "players": len(values)}


def correlation(x, y, seed=0, n_boot=BOOT):
    """Spearman correlation over players with a bootstrap interval."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        boot.append(spearmanr(x[i], y[i]).statistic)
    low, high = np.nanpercentile(boot, [2.5, 97.5])
    return {"rho": float(spearmanr(x, y).statistic), "low": float(low), "high": float(high), "players": len(x)}


def retrieve(features, players, match_ids, roles=None, chunk=500):
    """For each map, is the most similar map from another match by the same player?

    With `roles`, only maps of the query's role are candidates. Returns per query
    hit (top 1), hit10, chance (top 1 of a random candidate) and best index.
    Queries whose player has no candidate are NaN.
    """
    n = len(features)
    hit, hit10, chance = (np.full(n, np.nan) for _ in range(3))
    best = np.full(n, -1)
    for start in range(0, n, chunk):
        q = slice(start, start + chunk)
        scores = features[q] @ features.T
        allowed = match_ids[q, None] != match_ids[None, :]
        if roles is not None:
            allowed &= roles[q, None] == roles[None, :]
        scores[~allowed] = -np.inf
        own = allowed & (players[q, None] == players[None, :])
        k = min(10, n)
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        first = scores.argmax(axis=1)
        for i in range(len(first)):
            if own[i].any():
                j = start + i
                hit[j], hit10[j] = own[i, first[i]], own[i, top[i]].any()
                chance[j], best[j] = own[i].sum() / allowed[i].sum(), first[i]
    return hit, hit10, chance, best


def retrieval_summary(hit, hit10, chance, players):
    """Averages over queries; the interval resamples players, not single queries."""
    ok = ~np.isnan(hit)
    per = pd.DataFrame({"p": players[ok], "hit": hit[ok], "n": 1}).groupby("p").sum()
    picks = np.random.default_rng(0).integers(0, len(per), (BOOT, len(per)))
    boot = per["hit"].to_numpy()[picks].sum(axis=1) / per["n"].to_numpy()[picks].sum(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"queries": int(ok.sum()), "queries_without_candidate": int((~ok).sum()),
            "top1": float(hit[ok].mean()), "top1_low": float(low), "top1_high": float(high),
            "top10": float(hit10[ok].mean()), "chance_top1": float(chance[ok].mean())}


def season_roles(position_minutes):
    """The group each player spent most minutes in over the season."""
    total = position_minutes.groupby(["player_id", "group"])["minutes"].sum()
    return total.sort_values(kind="stable").reset_index("group").groupby(level=0)["group"].last()


def season_sides(position_minutes):
    """Season role plus side, e.g. "FB L": a left back should not be compared with right backs."""
    roles = season_roles(position_minutes)
    table = position_minutes[position_minutes["group"] == position_minutes["player_id"].map(roles)]
    total = table.assign(side=table["position"].map(side_of)).groupby(["player_id", "side"])["minutes"].sum()
    side = total.sort_values(kind="stable").reset_index("side").groupby(level=0)["side"].last()
    return (roles + " " + side).str.strip()


def sigma_sweep(counts, players, match_ids, n_touches, sigmas=(1.0, 1.5, 2.0, 3.0)):
    """Same-player retrieval (top 1, equal touches) for each blur width."""
    sub = subsample(counts, np.full(len(counts), n_touches), np.random.default_rng(0))
    return [{"sigma": s, "top1": float(np.nanmean(retrieve(matches.features_of(sub, s), players, match_ids)[0]))}
            for s in sigmas]


def peak_percentiles(counts):
    """Per-map maximum of sqrt(cell share) after blurring: what the colour scale has to cover."""
    heat = gaussian_filter(counts.astype(float), sigma=(0, config.SIGMA, config.SIGMA))
    peaks = np.sqrt((heat / heat.sum(axis=(1, 2), keepdims=True)).max(axis=(1, 2)))
    return {f"p{q}": float(np.percentile(peaks, q)) for q in (50, 95, 99)}


def same_role_similarity(features, players, match_ids, roles):
    """Per player: mean cosine with other players of the same season role (never the same match)."""
    out = {}
    for role in np.unique(roles):
        idx = np.flatnonzero(roles == role)
        sim = features[idx] @ features[idx].T
        ok = (players[idx, None] != players[None, idx]) & (match_ids[idx, None] != match_ids[None, idx])
        for p in np.unique(players[idx]):
            mine = players[idx] == p
            if ok[mine].any():
                out[p] = float(sim[mine][ok[mine]].mean())
    return pd.Series(out)


def usage(items, counts):
    """Per player, how their role on the pitch varies between these matches."""
    ys = (np.arange(counts.shape[1]) + 0.5) * config.PITCH_WIDTH / counts.shape[1]
    lean = counts.sum(axis=2) @ ys / counts.sum(axis=(1, 2))
    rows = {}
    for p, part in items.assign(lean=lean).groupby("player_id"):
        sides = part["position"].map(side_of)
        sides = sides[sides != ""]
        rows[p] = {
            "main_group_share": part["group"].value_counts(normalize=True).iloc[0],
            "other_side_share": 1 - sides.value_counts(normalize=True).iloc[0] if len(sides) else 0.0,
            "lean_spread": float(part["lean"].std()),
            "mean_touches": float(part["touches"].mean()),
            "positions": ", ".join(f"{k} {v}" for k, v in part["position"].value_counts().head(3).items()),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def pair_gap(pairs, items, rows, labels):
    """Within each player: similarity of match pairs with equal labels minus unequal ones."""
    gaps = []
    for p, matrix in pairs.items():
        values = items[labels].to_numpy()[rows[p]]
        known = values != ""
        upper = np.triu(np.outer(known, known), 1)
        same = upper & (values[:, None] == values[None, :])
        differ = upper & ~same
        if same.any() and differ.any():
            gaps.append(matrix[same].mean() - matrix[differ].mean())
    return mean_interval(gaps)


def analyse(ms, position_minutes, n_touches=N_TOUCHES, min_matches=MIN_MATCHES, draws=DRAWS):
    """Every number of the experiment: (summary dict, per-player table)."""
    rng = np.random.default_rng(1)
    roles = season_roles(position_minutes)
    all_items = ms.items.assign(role=ms.items["player_id"].map(roles))
    all_items["role_side"] = ms.items["player_id"].map(season_sides(position_minutes))
    keep = (all_items["touches"] >= n_touches).to_numpy()
    items = all_items[keep].reset_index(drop=True)
    counts = ms.counts[keep].astype(np.int64)
    players, match_ids, role = (items[c].to_numpy() for c in ("player_id", "match_id", "role"))
    role_side = items["role_side"].to_numpy()

    ranked = items["player_id"].value_counts()
    ranked = ranked[ranked >= min_matches].index
    use = np.isin(players, ranked)
    part = items[use].reset_index(drop=True)
    part["side"] = part["position"].map(side_of)
    table, pairs = consistency(counts[use], part["player_id"].to_numpy(), n_touches, draws)
    part_rows = {p: np.flatnonzero(part["player_id"].to_numpy() == p) for p in table.index}

    interval = {p: match_interval(pairs[p], rng) for p in table.index}
    table["low"] = [interval[p][0] - table.at[p, "null"] for p in table.index]
    table["high"] = [interval[p][1] - table.at[p, "null"] for p in table.index]
    table = table.join(usage(part, counts[use]))
    names = items.drop_duplicates("player_id").set_index("player_id")
    table = table.join(names[["name", "team", "role"]])
    features = equal_touch_features(counts, n_touches, np.random.default_rng(2))
    for column, labels in (("same_role_side", role_side), ("same_role", role)):
        table[column] = same_role_similarity(features, players, match_ids, labels).reindex(table.index)
    table["own_minus_role_side"] = table["observed"] - table["same_role_side"]
    table["own_minus_role"] = table["observed"] - table["same_role"]

    # naive version: all touches of every match, to show the confound
    full = ms.features
    naive = pd.Series({p: mean_pairwise(full[all_items["player_id"].to_numpy() == p]) for p in table.index})
    table["naive"] = naive
    table["naive_touches"] = all_items[all_items["player_id"].isin(table.index)].groupby("player_id")["touches"].mean()

    out = table[table["role"] != "GK"].sort_values("excess", ascending=False)

    # does the ranking survive another N, or another half of the matches?
    stability = {}
    for other in (int(n_touches * 0.6), int(n_touches * 1.4)):
        big = (items["touches"] >= other).to_numpy() & np.isin(players, out.index)
        again, _ = consistency(counts[big], players[big], other, max(1, draws // 2), seed=3)
        both = out.index.intersection(again[again["matches"] >= min_matches].index)
        stability[f"rank_correlation_at_{other}_touches"] = correlation(out.loc[both, "excess"],
                                                                        again.loc[both, "excess"])
    halves = []
    for half in (0, 1):
        rows = np.concatenate([part_rows[p][half::2] for p in out.index])
        halves.append(consistency(counts[use][rows], part["player_id"].to_numpy()[rows],
                                  n_touches, max(1, draws // 2), seed=4 + half)[0])
    stability["odd_even_matches"] = correlation(halves[0].loc[out.index, "excess"],
                                                halves[1].loc[out.index, "excess"])

    # is it only the side? swap left and right in every match that leans right, and score again
    mirrored_counts = mirror_to_left(counts[use][:, None])[0][:, 0]
    mirrored = consistency(mirrored_counts, part["player_id"].to_numpy(), n_touches, draws)[0]["excess"]
    out = out.assign(excess_mirrored=mirrored.reindex(out.index))
    table["excess_mirrored"] = mirrored.reindex(table.index)

    # retrieval at equal touches (averaged over draws), and as the app sees it
    draws_r = [equal_touch_features(counts, n_touches, np.random.default_rng(10 + d)) for d in range(min(3, draws))]
    outfield = role != "GK"
    retrieval = {}
    for label, pool in (("all_candidates", None), ("same_role_candidates", role),
                        ("same_role_side_candidates", role_side)):
        results = [retrieve(f, players, match_ids, pool) for f in draws_r]
        hit, hit10, chance = (np.mean([r[i] for r in results], axis=0) for i in range(3))
        retrieval[label] = retrieval_summary(hit[outfield], hit10[outfield], chance[outfield], players[outfield])
        if pool is None:
            best = results[0][3]
            found = best >= 0
            retrieval["nearest_is_same_role"] = float((role[best[found]] == role[found])[outfield[found]].mean())
            retrieval["goalkeepers"] = retrieval_summary(hit[~outfield], hit10[~outfield], chance[~outfield],
                                                         players[~outfield]) if (~outfield).any() else None
    every = all_items["role"].to_numpy() != "GK"
    hit, hit10, chance, _ = retrieve(full, all_items["player_id"].to_numpy(), all_items["match_id"].to_numpy())
    retrieval["all_items_all_touches"] = retrieval_summary(hit[every], hit10[every], chance[every],
                                                           all_items["player_id"].to_numpy()[every])
    bands = pd.cut(all_items["touches"], [0, 30, 60, 100, np.inf], labels=["10-30", "31-60", "61-100", "101+"])
    retrieval["all_touches_top1_by_touches"] = {
        str(k): float(v) for k, v in pd.Series(hit[every]).groupby(bands[every].to_numpy()).mean().items()}

    factors = {k: correlation(out[k], out["excess"])
               for k in ("main_group_share", "other_side_share", "lean_spread", "mean_touches")}
    by_role = out.groupby("role").agg(players=("excess", "size"), observed=("observed", "mean"),
                                      null=("null", "mean"), excess=("excess", "mean"),
                                      same_role=("same_role", "mean"), same_role_side=("same_role_side", "mean"))
    columns = ["name", "team", "role", "matches", "observed", "null", "excess", "low", "high",
               "main_group_share", "other_side_share", "lean_spread", "excess_mirrored", "positions"]
    summary = {
        "settings": {"n_touches": n_touches, "min_matches": min_matches, "draws": draws,
                     "sigma": matches.SIGMA_MATCH},
        "players_ranked": len(out),
        "items_compared": int(len(items)),
        "own_minus_same_role_side": mean_interval(out["own_minus_role_side"]),
        "share_more_like_self_than_role_side": float((out["own_minus_role_side"] > 0).mean()),
        "own_minus_same_role": mean_interval(out["own_minus_role"]),
        "share_more_like_self_than_role": float((out["own_minus_role"] > 0).mean()),
        "sigma_sweep_top1": sigma_sweep(counts, players, match_ids, n_touches),
        "thumbnail_peak_percentiles": peak_percentiles(ms.counts) | {"vmax_used": matches.MATCH_VMAX},
        "excess": mean_interval(out["excess"]),
        "by_role": by_role.to_dict("index"),
        "mirrored": {"excess": mean_interval(out["excess_mirrored"]),
                     "least_consistent_before": float(out["excess"].tail(8).mean()),
                     "least_consistent_after": float(out["excess_mirrored"].tail(8).mean())},
        "confound": {"naive_vs_touches": correlation(out["naive_touches"], out["naive"]),
                     "equal_observed_vs_touches": correlation(out["mean_touches"], out["observed"]),
                     "excess_vs_touches": factors["mean_touches"]},
        "stability": stability,
        "factors": factors,
        "pair_gap_same_group": pair_gap(pairs, part, part_rows, "group"),
        "pair_gap_same_side": pair_gap(pairs, part, part_rows, "side"),
        "most_consistent": out.head(8)[columns].to_dict("records"),
        "least_consistent": out.tail(8).iloc[::-1][columns].to_dict("records"),
        "retrieval": retrieval,
    }
    return summary, table


# ---------- figures and captions ----------

def _save(fig, path, title):
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.text(0.99, 0.005, "Data: StatsBomb", ha="right", va="bottom", fontsize=9, color=config.THEME["muted"])
    fig.savefig(path, dpi=160)


def _figure(width, height):
    fig = Figure(figsize=(width, height), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.03, 1, 0.97))
    return fig


def _short_positions(text):
    """"Left Back 7, Right Back 6, ..." cut to the two most common, abbreviated."""
    text = ", ".join(text.split(", ")[:2])
    for long, short in (("Left ", "L "), ("Right ", "R "), ("Center ", "C "), ("Midfield", "Mid")):
        text = text.replace(long, short)
    return text


def figure_ranking(summary, path):
    """The most and least consistent outfield players, with intervals."""
    fig = _figure(12, 6.4)
    axes = fig.subplots(1, 2, sharex=True)
    for ax, key, title in zip(axes, ("most_consistent", "least_consistent"),
                              ("Most alike from match to match", "Least alike from match to match")):
        rows = summary[key]
        for y, r in enumerate(rows):
            colour = config.GROUP_COLOURS[r["role"]]
            ax.plot([r["low"], r["high"]], [y, y], color=colour, linewidth=2.5, alpha=0.6)
            ax.plot(r["excess"], y, "o", color=colour, markersize=8)
        ax.set_yticks(range(len(rows)), [f"{r['name']}\n{_short_positions(r['positions'])}" for r in rows])
        ax.invert_yaxis()
        ax.axvline(0, color=config.THEME["muted"], linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.grid(axis="x")
    fig.supxlabel("Similarity between a player's matches minus the random-deal baseline "
                  "(compare players, not the distance from 0)", fontsize=11)
    s = summary["settings"]
    _save(fig, path, f"Match-to-match consistency, {s['n_touches']} touches per match "
                     f"({summary['players_ranked']} outfield players, {s['min_matches']}+ matches)")


def figure_confound(summary, table, path):
    """Why the touch count has to be fixed, and what one match reveals about who it was."""
    table = table[table["role"] != "GK"]
    fig = _figure(13, 4.6)
    axes = fig.subplots(1, 3)
    panels = (("naive_touches", "naive", "All touches: busier looks steadier", "naive_vs_touches"),
              ("mean_touches", "excess", "Equal touches, minus baseline", "excess_vs_touches"))
    for ax, (x, y, title, key) in zip(axes, panels):
        for role, part in table.groupby("role"):
            ax.scatter(part[x], part[y], s=14, color=config.GROUP_COLOURS[role], label=role)
        ax.set_title(f"{title}\nrank correlation {summary['confound'][key]['rho']:+.2f}", fontsize=11)
        ax.set_xlabel("Mean touches per match")
        ax.grid()
    axes[0].set_ylabel("Similarity between a player's matches")
    axes[0].legend(fontsize=8, ncols=2)
    ax = axes[2]
    r = summary["retrieval"]
    bars = [r["all_candidates"], r["same_role_side_candidates"]]
    x = np.arange(2)
    ax.bar(x - 0.2, [100 * b["top1"] for b in bars], 0.4, color="#56B4E9", label="nearest map",
           yerr=[[100 * (b["top1"] - b["top1_low"]) for b in bars], [100 * (b["top1_high"] - b["top1"]) for b in bars]],
           ecolor=config.THEME["text"], capsize=4)
    ax.bar(x + 0.2, [100 * b["chance_top1"] for b in bars], 0.4, color=config.THEME["muted"], label="chance")
    for i, b in enumerate(bars):
        ax.text(i - 0.2, 100 * b["top1_high"], f"{b['top1']:.1%}", ha="center", va="bottom", fontsize=10)
        ax.text(i + 0.2, 100 * b["chance_top1"], f"{b['chance_top1']:.1%}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x, ["among all players", "same role and side"])
    ax.set_ylabel("Same player found first (%)")
    ax.set_ylim(0, 130 * max(b["top1_high"] for b in bars))
    ax.set_title("Nearest other match: same player?", fontsize=11)
    ax.legend(fontsize=9)
    _save(fig, path, "One match is a noisy picture of a player")


def captions(s):
    """Short captions for the apps; the detail stays in the other JSON fields."""
    gap, a = s["pair_gap_same_side"], s["retrieval"]["all_candidates"]
    # None when nobody played on both sides (small data sets)
    consistency_text = (
        f"{s['least_consistent'][0]['name']}'s matches look least alike of {s['players_ranked']} players." if gap is None
        else f"A player's matches on the same side are more alike than matches on opposite sides "
             f"(similarity gap {gap['mean']:.2f}).")
    return [
        {"figure": "fig8_consistency.png", "title": "Who plays the same pattern every match?",
         "caption": consistency_text},
        {"figure": "fig8b_match_noise.png", "title": "One match is a noisy picture",
         "caption": (f"The most similar map from another match is the same player only {a['top1']:.1%} of the time, "
                     f"though chance is {a['chance_top1']:.1%}.")},
    ]


def filter_counts(appearances, items_events):
    """How many appearances pass each touch threshold, with and without goalkeepers."""
    keys = ["match_id", "player_id"]
    touches = items_events[items_events["type"].isin(config.TOUCH_TYPES)].groupby(keys).size().rename("touches")
    table = appearances.join(touches, on=keys).fillna({"touches": 0})
    position_minutes = pd.read_parquet(config.POSITION_MINUTES_PATH)
    keeper = position_minutes[position_minutes["group"] == "GK"][keys].drop_duplicates().assign(gk=True)
    table = table.merge(keeper, on=keys, how="left")
    outfield = table["gk"].isna()
    return [{"min_touches": k, "appearances": int((table["touches"] >= k).sum()),
             "outfield": int(((table["touches"] >= k) & outfield).sum())} for k in FILTER_STEPS]


def experiment(ms, n_touches=N_TOUCHES, min_matches=MIN_MATCHES, draws=DRAWS):
    """Run the analysis, write the per-player table, figures and JSON."""
    position_minutes = pd.read_parquet(config.POSITION_MINUTES_PATH)
    summary, table = analyse(ms, position_minutes, n_touches, min_matches, draws)
    summary["items"] = len(ms.items)
    summary["goalkeeper_items"] = int((ms.items["group"] == "GK").sum())
    summary["min_touches"] = matches.MIN_TOUCHES
    summary["filter_counts"] = filter_counts(pd.read_parquet(config.APPEARANCES_PATH),
                                             pd.read_parquet(config.EVENTS_PATH))
    summary["captions"] = captions(summary)

    table.to_csv(matches.cache_dir() / "consistency.csv", index_label="player_id")  # per player: stays local
    figures = assets_dir() / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    render.apply_theme()
    figure_ranking(summary, figures / "fig8_consistency.png")
    figure_confound(summary, table, figures / "fig8b_match_noise.png")
    path = assets_dir() / "results_matches.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--build", action="store_true", help="build the cache only")
    parser.add_argument("--n-touches", type=int, default=N_TOUCHES)
    parser.add_argument("--min-matches", type=int, default=MIN_MATCHES)
    args = parser.parse_args()
    if not config.EVENTS_PATH.is_file():
        raise SystemExit("Error: run python prepare_dataset.py first.")
    start = time.perf_counter()
    items = matches.build()
    print(f"{len(items):,} items cached in {matches.cache_dir()} ({time.perf_counter() - start:.0f} s)")
    if args.build:
        return
    start = time.perf_counter()
    summary = experiment(matches.load_matches(), args.n_touches, args.min_matches)
    print(json.dumps({k: v for k, v in summary.items() if k != "captions"}, indent=1, ensure_ascii=False))
    print(f"experiment {time.perf_counter() - start:.0f} s -> {assets_dir() / 'results_matches.json'}")


if __name__ == "__main__":
    main()
