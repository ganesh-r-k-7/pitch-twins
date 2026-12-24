"""Similarity matrices. Higher always means more alike."""
import numpy as np
from scipy.spatial.distance import cdist

from .features import l2_normalise


def cosine_sim(a, b):
    return l2_normalise(np.asarray(a, float)) @ l2_normalise(np.asarray(b, float)).T


def neg_euclidean(a, b):
    return -cdist(a, b)


def _standardise(sim, exclude_self):
    """Z-score each query row. The self score is left out of mean and std
    (it is an extreme value) but is still transformed, so nothing is NaN."""
    keep = np.ones(sim.shape, bool)
    if exclude_self:
        np.fill_diagonal(keep, False)
    others = np.where(keep, sim, np.nan)
    mean = np.nanmean(others, axis=1, keepdims=True)
    std = np.nanstd(others, axis=1, keepdims=True)
    return (sim - mean) / np.where(std > 0, std, 1)


def hybrid(sim_img, sim_stats, w=0.5, exclude_self=True):
    """w * image + (1 - w) * stats after row-wise standardising.

    Use exclude_self=False for split-half matrices: there the diagonal is the
    target to be found, and treating it specially would leak the answer.
    """
    return w * _standardise(sim_img, exclude_self) + (1 - w) * _standardise(sim_stats, exclude_self)


def top_k(row, k, exclude=None):
    """Indices of the k highest scores, without `exclude`."""
    order = np.argsort(-np.asarray(row), kind="stable")
    return order[order != exclude][:k]
