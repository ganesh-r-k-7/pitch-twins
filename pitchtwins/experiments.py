"""The calculations behind the seven experiments; visual_analysis.py draws them.

Split-half always means: build features from half A, search all of half B.
"""
import numpy as np
from scipy.stats import spearmanr

from .evaluate import neighbours
from .features import image_features, l2_normalise
from .similarity import cosine_sim

METRICS = ("position_agreement", "top1", "top10")


# ---------- per-player versions of the two tests ----------

def hit_share(sim, groups, k=10):
    """Per player: share of the k neighbours in the same group (evaluate only gives the mean)."""
    groups = np.asarray(groups)
    return (groups[neighbours(sim, k)] == groups[:, None]).mean(axis=1)


def own_rank(sim_ab):
    """Rank of each player's own other half; ties count against him, as in evaluate."""
    return (sim_ab >= np.diag(sim_ab)[:, None]).sum(axis=1)


def outcomes(sim, sim_ab, groups):
    """(3, n) per-player outcomes in the order of METRICS."""
    rank = own_rank(sim_ab)
    return np.array([hit_share(sim, groups), rank <= 1, rank <= 10], dtype=float)


def summarise(out):
    return {m: float(v) for m, v in zip(METRICS, out.mean(axis=1))}


def bootstrap_diff(a, b, n_boot=10000, seed=0):
    """Mean of a - b and its 95% interval, resampling players (paired, gallery fixed).

    Matrices are not rebuilt: a player drawn twice would be their own twin.
    """
    diff = np.asarray(a, float) - np.asarray(b, float)
    picks = np.random.default_rng(seed).integers(0, len(diff), (n_boot, len(diff)))
    low, high = np.percentile(diff[picks].mean(axis=1), [2.5, 97.5])
    return {"diff": float(diff.mean()), "low": float(low), "high": float(high)}


# ---------- team effect ----------

def same_team_share(sim, teams, groups, k=10, within_group=False):
    """Per player (observed, chance) share of neighbours who are team mates.

    within_group only searches the player's position group, so that a
    method's skill at finding positions cannot hide or create a team effect.
    """
    teams, groups = np.asarray(teams), np.asarray(groups)
    seen, expected = [], []
    for i in range(len(teams)):
        pool = np.flatnonzero((groups == groups[i]) | (not within_group))
        pool = pool[pool != i]
        best = pool[np.argsort(-sim[i, pool], kind="stable")[:k]]
        seen.append((teams[best] == teams[i]).mean())
        expected.append((teams[pool] == teams[i]).mean())
    return np.array(seen), np.array(expected)


# ---------- shot sparsity ----------

def subsample(counts, sizes, rng):
    """Keep sizes[i] random events of grid i, without replacement.

    Makes a touches map as sparse as a shot map, to separate "few events"
    from "events that say little about the player".
    """
    flat = counts.reshape(len(counts), -1)
    out = [rng.multivariate_hypergeometric(row, min(size, row.sum()))
           for row, size in zip(flat, sizes)]
    return np.array(out).reshape(counts.shape)


# ---------- mirroring ----------

def lean(counts):
    """Mean touch y in pitch units (below 40 = attacker's left), from the grid."""
    rows = counts[:, 0].sum(axis=2).astype(float)
    centres = (np.arange(rows.shape[1]) + 0.5) * 80 / rows.shape[1]
    return rows @ centres / np.maximum(rows.sum(axis=1), 1)


def mirror(counts, flip):
    """Swap left and right (the y axis) for the players marked in `flip`."""
    out = counts.copy()
    out[flip] = out[flip][:, :, ::-1, :]
    return out


def mirror_to_left(counts):
    """(mirrored counts, who was flipped): everyone ends up leaning left.

    Decided from the counts given, so each split half decides for itself.
    """
    flip = lean(counts) > 40
    return mirror(counts, flip), flip


def side_of(position):
    """L or R from the position name; central positions have no side."""
    return "L" if position.startswith("Left") else "R" if position.startswith("Right") else ""


def same_side_share(sim, sides, k=10):
    """Among pairs where player and neighbour both have a side: share on the same one."""
    sides = np.asarray(sides)
    near = sides[neighbours(sim, k)]
    both = (near != "") & (sides[:, None] != "")
    return float((near == sides[:, None])[both].mean())


# ---------- within-role twins ----------

def remove_group_mean(features, groups):
    """Subtract each position group's mean vector: what is left is how a player differs."""
    groups = np.asarray(groups)
    out = np.asarray(features, float).copy()
    for group in np.unique(groups):
        out[groups == group] -= out[groups == group].mean(axis=0)
    return out


def within_group_sim(a, b, groups):
    """Cosine a x b, with other position groups made unreachable."""
    groups = np.asarray(groups)
    return np.where(groups[:, None] == groups[None, :], cosine_sim(a, b), -np.inf)


# ---------- disagreements and outliers ----------

LANES = {"left": slice(0, 5), "centre": slice(5, 11), "right": slice(11, 16)}
THIRDS = {"defensive": slice(0, 8), "middle": slice(8, 16), "attacking": slice(16, 24)}


def zone_shares(counts):
    """(n, 9) share of each player's touches per lane x third (24x16 grid)."""
    touches = counts[:, 0].astype(float)
    total = np.maximum(touches.sum(axis=(1, 2)), 1)
    zones = [touches[:, rows, cols].sum(axis=(1, 2)) / total
             for rows in LANES.values() for cols in THIRDS.values()]
    return np.array(zones).T


ZONE_NAMES = [f"{lane} {third}" for lane in LANES for third in THIRDS]


def stat_gaps(stats_z, i, image_twins, stats_twins):
    """Per statistic: how much more the image twins differ from i than the stats twins.

    Mean squared z gaps add up to the mean squared distance, so this is exact.
    """
    far = ((stats_z[image_twins] - stats_z[i]) ** 2).mean(axis=0)
    near = ((stats_z[stats_twins] - stats_z[i]) ** 2).mean(axis=0)
    return far - near


def knn_distance(dist, k=10):
    """Mean distance to the k nearest others: large = nobody is like this player."""
    d = np.array(dist, float)
    np.fill_diagonal(d, np.inf)
    return np.sort(d, axis=1)[:, :k].mean(axis=1)


def rank_corr(x, y):
    result = spearmanr(x, y)
    return {"rho": float(result.statistic), "p": float(result.pvalue)}


def touch_vectors(counts):
    return l2_normalise(image_features(counts, channels=(0,)))
