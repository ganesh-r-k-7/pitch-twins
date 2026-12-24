"""Where each player's tile goes in the grid.

A layout is a 2D int array of item indices, -1 marking an empty cell.
"""
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from .similarity import top_k


def _shape(n):
    """(rows, cols) for n tiles, a bit wider than tall: 20 columns for 320."""
    cols = math.ceil(math.sqrt(n * 1.25))
    return (math.ceil(n / cols), cols) if n else (0, 0)


def _map_cells(xy, rows, cols):
    """One grid cell per point, keeping points as close to their map position as possible."""
    span = np.ptp(xy, axis=0)
    if span[1] > span[0]:  # the grid is wide, so lay the cloud's long side across it
        xy, span = xy[:, ::-1], span[::-1]
    # stretch each axis to the grid, so that cost is measured in cells
    points = (xy - xy.min(axis=0)) / np.where(span > 0, span, 1) * (cols - 1, rows - 1)
    cells = np.array([(c, r) for r in range(rows) for c in range(cols)])
    cost = ((points[:, None, :] - cells[None, :, :]) ** 2).sum(axis=2)
    _, chosen = linear_sum_assignment(cost)  # chosen[i] is the cell of point i
    return chosen


def layout(store, kind="original", method="image", selected=None, seed=0, w=0.5, subset=None):
    """Arrange the items of `subset` (default: everyone), each exactly once.

    original    metadata order (team, then name)
    random      shuffled with `seed`
    similarity  `selected` first, then by `method` similarity to it, in a zigzag
                (left to right, next row right to left), so that neighbours in
                rank stay neighbours on screen. Without `selected`, the first
                item of the subset is used.
    map         a 2D projection of the IMAGE features (store.map_xy) snapped to
                cells. It does not depend on `method`, `selected` or `w`.
    """
    items = np.arange(len(store.meta)) if subset is None else np.unique(np.asarray(subset, int))
    rows, cols = _shape(len(items))
    flat = np.full(rows * cols, -1)
    if not len(items):
        return flat.reshape(rows, cols)

    if kind == "original":
        flat[:len(items)] = items
    elif kind == "random":
        flat[:len(items)] = np.random.default_rng(seed).permutation(items)
    elif kind == "similarity":
        first = int(items[0] if selected is None else selected)
        order = top_k(store.sim(method, w)[first], len(store.meta), exclude=first)
        order = np.concatenate([[first], order])
        flat[:len(items)] = order[np.isin(order, items)]
        grid = flat.reshape(rows, cols)
        grid[1::2] = grid[1::2, ::-1].copy()
        return grid
    elif kind == "map":
        flat[_map_cells(np.asarray(store.map_xy, float)[items], rows, cols)] = items
    else:
        raise ValueError(f"Unknown arrangement: {kind!r}")
    return flat.reshape(rows, cols)


def adjacency_score(layout, sim):
    """Mean similarity of tiles that touch horizontally or vertically."""
    grid, sim = np.asarray(layout), np.asarray(sim)
    pairs = [(grid[:, :-1], grid[:, 1:]), (grid[:-1], grid[1:])]
    values = [sim[a[(a >= 0) & (b >= 0)], b[(a >= 0) & (b >= 0)]] for a, b in pairs]
    values = np.concatenate(values)
    return float(values.mean()) if len(values) else float("nan")
