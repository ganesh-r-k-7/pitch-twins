"""The two tests of the project and the overlap between methods."""
import numpy as np

from .similarity import top_k


def neighbours(sim, k):
    return np.array([top_k(row, k, exclude=i) for i, row in enumerate(sim)])


def position_agreement(sim, groups, k=10):
    """Mean share of the k nearest neighbours that have the player's position group."""
    groups = np.asarray(groups)
    return float((groups[neighbours(sim, k)] == groups[:, None]).mean())


def split_half(sim_ab):
    """(top1, top10) for finding player i of half B with player i of half A.

    Ties count against the player, so a constant feature cannot score well.
    """
    own = np.diag(sim_ab)[:, None]
    rank = (sim_ab >= own).sum(axis=1)  # includes the player, so best rank is 1
    return float((rank <= 1).mean()), float((rank <= 10).mean())


def overlap_at_k(sim1, sim2, k=10):
    """Per player: share of the k neighbours that both methods agree on."""
    return np.array([len(set(a) & set(b)) / k
                     for a, b in zip(neighbours(sim1, k), neighbours(sim2, k))])


def chance_position(groups):
    """Expected agreement of random neighbours."""
    _, size = np.unique(np.asarray(groups), return_counts=True)
    n = size.sum()
    return float((size * (size - 1)).sum() / (n * (n - 1)))


def chance_split_half(n):
    return min(1, 1 / n), min(1, 10 / n)
